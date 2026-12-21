"""End-to-end plate nutrition error on the 36 WED test plates (cached detections).

True values are measured grams x the project nutrition table, and predictions use the
same table, so nutrition-table (recipe) error is NOT included in these figures.
"""
import json
from pathlib import Path

import numpy as np

from thali.estimation import LearnedWeightEstimator
from thali.matching import LinearEmbeddingClassifier
from thali.nutrition import DishTable
from thali.postprocessing import fragment_groups
from thali.segmentation import Segment
from thali.thali_data import WED

NUTRIENTS = ('kcal', 'protein_g', 'carbs_g', 'fat_g')


def main():
    cache = Path('outputs/rejection_test_cache/test/config')
    wed = WED('../datasets/WED')
    samples = {s.stamp: s for s in wed.samples('test')}
    table = DishTable(Path('data/dish_table.csv'))
    weigh = LearnedWeightEstimator(Path('checkpoints/weight_resnet18/best.pt'), 'cuda')
    rows = json.loads((cache / 'predictions.json').read_text())
    heads = {'image pipeline, no threshold': 0.0, 'image pipeline, threshold 0.5': 0.5}
    pred = {k: [] for k in [*heads, 'true regions and names, predicted weight']}
    true = []

    def add(total, dish, grams):
        for n, v in table.nutrition(dish, grams).items():
            total[n] = total.get(n, 0) + (v or 0)

    for row in rows:
        s = samples[row['stamp']]
        image, gt = s.image(), s.mask()
        t, oracle = {}, {}
        for cid, grams in s.weights.items():
            region = gt == cid
            assert table.get(wed.index_map[cid]) is not None, wed.index_map[cid]
            add(t, wed.index_map[cid], grams)
            if region.any():
                add(oracle, wed.index_map[cid], weigh(image, Segment(np.zeros(4), region, 1, ''), '', None))
        true.append(t)
        pred['true regions and names, predicted weight'].append(oracle)
        with np.load(cache / f"{s.stamp}_masks.npz") as z:
            masks, emb = z['masks'], z['embeddings']
        for name, thr in heads.items():
            labels = [l for l, _ in LinearEmbeddingClassifier.load(
                Path('data/recognition_head_round2.npz'), thr).predict(emb)]
            total = {}
            for g in fragment_groups(list(masks), labels):
                if labels[g[0]] != 'unknown':
                    merged = np.logical_or.reduce([masks[i] for i in g])
                    add(total, labels[g[0]], weigh(image, Segment(np.zeros(4), merged, 1, ''), '', None))
            pred[name].append(total)
    report = {'plates': len(rows), 'mean true': {n: round(float(np.mean([t[n] for t in true])), 1) for n in NUTRIENTS}}
    for name, p in pred.items():
        report[name] = {}
        for n in NUTRIENTS:
            e = np.array([a.get(n, 0) - b[n] for a, b in zip(p, true)])
            b = np.array([t[n] for t in true])
            report[name][n] = {'mae': round(float(abs(e).mean()), 1), 'mae % of mean': round(float(abs(e).mean() / b.mean() * 100), 1),
                               'bias': round(float(e.mean()), 1), 'within 20%': round(float((abs(e) / b <= .2).mean() * 100), 1)}
    Path('outputs/plate_nutrition.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
