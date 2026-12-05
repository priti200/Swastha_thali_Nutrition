"""Select prototype kNN and duplicate-mask settings on cached DEVELOPMENT plates.

Never pass test caches here. Neural detection/encoding is reused unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from evaluate_pipeline import match_count, metrics
from thali.matching import PrototypeKNN
from thali.postprocessing import mask_nms_indices
from thali.thali_data import WED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='outputs/round2_cache/dev/config')
    ap.add_argument('--banks', nargs='+', default=['data/prototypes.npz', 'data/prototypes_round2.npz'])
    ap.add_argument('--wed', default='data/datasets/WED')
    ap.add_argument('--out', default='outputs/round2/development_search.json')
    args = ap.parse_args()
    cache = Path(args.cache)
    if cache.parent.name != 'dev':
        raise ValueError('Only a development cache may be used to select parameters')
    ds = WED(args.wed)
    samples = {s.stamp: s for s in ds.samples('test')}
    rows = json.loads((cache / 'predictions.json').read_text())
    manifest = json.loads((cache.parent / 'manifest.json').read_text())
    if {r['plate_id'] for r in rows} != set(manifest['dev']):
        raise ValueError('Development cache is incomplete or contains non-development plates')
    data = []
    for row in rows:
        sample = samples[row['stamp']]
        with np.load(cache / f'{sample.stamp}_masks.npz') as saved:
            masks, scores = saved['masks'], saved['scores']
            embeddings = saved['embeddings']
        gt = sample.mask()
        ids = sample.class_ids(800)
        ious = np.zeros((len(masks), len(ids)))
        for j, cid in enumerate(ids):
            region = gt == cid
            for i, mask in enumerate(masks):
                ious[i, j] = np.count_nonzero(mask & region)/max(np.count_nonzero(mask | region), 1)
        data.append({'embeddings': embeddings, 'ious': ious,
                     'names': np.array([ds.index_map[c].casefold() for c in ids]),
                     'keep': {str(t): mask_nms_indices(masks, scores, t) for t in [None, .5, .7]}})
    results = []
    for bank in args.banks:
        for k in [1, 3, 5, 9]:
            knn = PrototypeKNN.load(Path(bank), k=k, min_similarity=.35)
            predictions = [np.array([label.casefold() for label, _ in knn.predict(d['embeddings'])]) for d in data]
            for threshold in [None, .5, .7]:
                total = dict(predicted=0, actual=0, correct=0, localized=0)
                for d, predictions_i in zip(data, predictions):
                    keep = d['keep'][str(threshold)]
                    ious = d['ious'][keep]
                    same = predictions_i[keep, None] == d['names'][None, :]
                    total['predicted'] += len(keep)
                    total['actual'] += len(d['names'])
                    total['correct'] += match_count(ious, same, .5)
                    total['localized'] += match_count(ious, np.ones_like(same), .5)
                results.append({'bank': bank, 'k': k, 'mask_nms_iou': threshold, **metrics(total)})
    results.sort(key=lambda r: (r['f1'], r['recall'], r['precision']), reverse=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'selection_metric': 'development micro-F1', 'candidates': results}, indent=2))
    cfg = yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8-sig'))
    best = results[0]
    cfg['classifier']['mode'] = 'knn'
    cfg['classifier'].pop('head', None)
    cfg['classifier']['prototypes'] = best['bank']
    cfg['classifier']['k'] = best['k']
    cfg['segmentation']['mask_nms_iou'] = best['mask_nms_iou']
    Path('config.round2.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    for result in results[:6]:
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
