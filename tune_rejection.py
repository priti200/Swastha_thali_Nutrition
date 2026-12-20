"""Select the linear head's "unknown" confidence threshold on cached DEVELOPMENT plates.

Predictions below the threshold are reported as "unknown" and receive no calories.
An unknown region is an abstention: it is not counted as a prediction, so it cannot
be a false positive, but a correct dish rejected by mistake becomes a miss.
WED contains only the 41 trained classes, so this measures the cost of rejection;
the benefit (out-of-class mess dishes) is measured separately on Amrita photos.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_pipeline import match_count, metrics
from thali.matching import LinearEmbeddingClassifier
from thali.thali_data import WED

THRESHOLDS = [0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8]


def load_cache(cache: Path, ds: WED, split: str):
    samples = {s.stamp: s for s in ds.samples(split)}
    rows = json.loads((cache / 'predictions.json').read_text())
    data = []
    for row in rows:
        sample = samples[row['stamp']]
        with np.load(cache / f'{sample.stamp}_masks.npz') as saved:
            masks, embeddings = saved['masks'], saved['embeddings']
        gt = sample.mask()
        ids = sample.class_ids(800)
        ious = np.zeros((len(masks), len(ids)))
        for j, cid in enumerate(ids):
            region = gt == cid
            for i, mask in enumerate(masks):
                ious[i, j] = np.count_nonzero(mask & region) / max(np.count_nonzero(mask | region), 1)
        data.append({'plate_id': row['plate_id'], 'embeddings': embeddings, 'ious': ious,
                     'names': np.array([ds.index_map[c].casefold() for c in ids])})
    return data


def sweep(data, head, thresholds=THRESHOLDS):
    preds = [head.predict(d['embeddings']) if len(d['embeddings']) else [] for d in data]
    results = []
    for threshold in thresholds:
        total = dict(predicted=0, actual=0, correct=0, localized=0)
        rejected = regions = 0
        for d, p in zip(data, preds):
            keep = np.array([conf >= threshold for _, conf in p], dtype=bool)
            labels = np.array([label.casefold() for label, _ in p])
            regions += len(p)
            rejected += int((~keep).sum())
            ious = d['ious'][keep] if len(p) else d['ious']
            same = (labels[keep][:, None] == d['names'][None, :]) if len(p) else np.zeros_like(ious, dtype=bool)
            total['predicted'] += int(keep.sum())
            total['actual'] += len(d['names'])
            total['correct'] += match_count(ious, same, .5)
            total['localized'] += match_count(d['ious'], np.ones_like(d['ious'], dtype=bool), .5)
        results.append({'threshold': threshold, **metrics(total),
                        'regions': regions, 'rejected': rejected})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='outputs/recognition_dev_cache_2026-11-28/dev/config')
    ap.add_argument('--head', default='data/recognition_head_round2.npz')
    ap.add_argument('--wed', default='../datasets/WED')
    ap.add_argument('--split', default='test', help='WED directory holding the cached plates')
    ap.add_argument('--out', default='outputs/rejection/dev_sweep.json')
    ap.add_argument('--allow-test', action='store_true', help='report (never select) on a test cache')
    args = ap.parse_args()
    cache = Path(args.cache)
    if cache.parent.name != 'dev' and not args.allow_test:
        raise ValueError('Only a development cache may be used to select the threshold')
    data = load_cache(cache, WED(args.wed), args.split)
    results = sweep(data, LinearEmbeddingClassifier.load(Path(args.head)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'cache': cache.as_posix(), 'head': args.head,
                               'plates': [d['plate_id'] for d in data], 'results': results}, indent=2))
    print(f"{'thr':>5} {'pred':>5} {'corr':>5} {'P':>6} {'R':>6} {'F1':>6} {'rejected':>9}")
    for r in results:
        print(f"{r['threshold']:>5.2f} {r['predicted']:>5} {r['correct']:>5} {r['precision']:>6.1%} "
              f"{r['recall']:>6.1%} {r['f1']:>6.1%} {r['rejected']:>4}/{r['regions']}")


if __name__ == '__main__':
    main()
