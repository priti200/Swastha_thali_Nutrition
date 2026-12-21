"""Feasibility test: restrict recognition to the dishes served that day (WED).

The daily menu is every dish seen on that date's TRAINING plates, so no evaluation
plate contributes to it. Detection, embeddings and the trained head are unchanged:
only softmax scores of off-menu dishes are removed.
"""
import json
import random
from pathlib import Path

import numpy as np

from evaluate_pipeline import match_count, metrics
from thali.matching import LinearEmbeddingClassifier
from thali.thali_data import WED
from tune_rejection import load_cache

CACHES = {'dev': 'outputs/recognition_dev_cache_2026-11-28/dev/config',
          'test': 'outputs/rejection_test_cache/test/config'}


def score(data, head, menu_for, threshold, penalty=np.inf):
    names = np.array([n.casefold() for n in head.labels])
    total = dict(predicted=0, actual=0, correct=0, localized=0)
    for d in data:
        if not len(d['embeddings']):
            total['actual'] += len(d['names'])
            continue
        logits = d['embeddings'] @ head.weights.T + head.bias
        menu = menu_for(d)
        if menu is not None:
            logits = np.where(np.isin(names, sorted(menu)), logits, logits - penalty)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        keep = p.max(1) >= threshold
        same = names[p.argmax(1)][keep][:, None] == d['names'][None, :]
        total['predicted'] += int(keep.sum())
        total['actual'] += len(d['names'])
        total['correct'] += match_count(d['ious'][keep], same, .5)
        total['localized'] += match_count(d['ious'], np.ones_like(d['ious'], dtype=bool), .5)
    return metrics(total)


def main():
    wed = WED('../datasets/WED')
    head = LinearEmbeddingClassifier.load(Path('data/recognition_head_round2.npz'))
    menus = {}
    for s in wed.samples('train'):
        menus.setdefault(s.plate_id.split('/')[0], set()).update(
            wed.index_map[c].casefold() for c in s.class_ids(800))
    day = lambda d: d['plate_id'].split('/')[0]
    days = sorted(menus)
    other = {x: days[(i + len(days) // 2) % len(days)] for i, x in enumerate(days)}

    def incomplete(seed, drop):
        rng = random.Random(seed)
        cut = {x: menus[x] - set(rng.sample(sorted(menus[x]), drop)) for x in days}
        return lambda d: cut[day(d)]

    report = {'menu_size': {x: len(menus[x]) for x in days}, 'results': {}}
    print(report['menu_size'])
    for part, cache in CACHES.items():
        data = load_cache(Path(cache), wed, 'test')
        served = sum(len(d['names']) for d in data)
        covered = sum(n in menus[day(d)] for d in data for n in d['names'])
        print(f'\n{part}: menu covers {covered}/{served} true dishes')
        rows = {'menu_covers': [covered, served]}
        for thr in (0.0, 0.5):
            runs = {'image only': score(data, head, lambda d: None, thr),
                    'daily menu': score(data, head, lambda d: menus[day(d)], thr),
                    'wrong day menu': score(data, head, lambda d: menus[other[day(d)]], thr)}
            for drop in (2, 4):
                many = [score(data, head, incomplete(s, drop), thr) for s in range(20)]
                runs[f'menu missing {drop} dishes (mean of 20)'] = {
                    k: float(np.mean([m[k] for m in many])) for k in many[0]}
            rows[f'threshold {thr}'] = runs
            for name, r in runs.items():
                print(f"  thr {thr} {name:38} correct {r['correct']:.0f}/{r['predicted']:.0f} "
                      f"P {r['precision']:.1%} R {r['recall']:.1%} F1 {r['f1']:.1%}")
        # Soft menu: off-menu dishes are made less likely (log penalty) but stay possible.
        soft = {}
        for penalty in (0.5, 1.0, 2.0, 3.0, 5.0):
            many = [score(data, head, incomplete(s, 2), 0.5, penalty) for s in range(20)]
            soft[penalty] = {'complete': score(data, head, lambda d: menus[day(d)], 0.5, penalty)['f1'],
                             'missing 2': float(np.mean([m['f1'] for m in many])),
                             'wrong day': score(data, head, lambda d: menus[other[day(d)]], 0.5, penalty)['f1']}
            print(f'  soft penalty {penalty}: ' + '  '.join(f'{k} {v:.1%}' for k, v in soft[penalty].items()))
        rows['soft menu, threshold 0.5, F1'] = soft
        report['results'][part] = rows
    out = Path('outputs/menu_prior/summary.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
