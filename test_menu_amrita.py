"""Feasibility test on Amrita photos with DRAFT labels: does a meal menu help?

Best case: the menu of a session is the set of dishes labelled in that session. That is
shorter than a real mess menu, so "menu of 12" pads it with random other Amrita dishes
(20 draws); "missing 1" also removes one served dish. The soft penalty (2.0) was selected
on WED development plates. Heads are trained leave-one-session-out.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from train_amrita_head import fit, load_amrita


def main():
    rows, x = load_amrita(Path('data/amrita/labels.csv'), Path('data/amrita'))
    y = np.array([r['label'].casefold() for r in rows])
    session = np.array([r['session_id'] for r in rows])
    tray = np.array([r['tray_id'] for r in rows])
    wed = np.load('data/prototypes_round2.npz')
    wx, wy = wed['embeddings'].astype(np.float32), [str(l).casefold() for l in wed['labels']]
    classes = sorted(set(wy) | set(y))
    names = np.array(classes)
    menus = {s: set(y[session == s]) for s in set(session)}
    base = np.load('data/recognition_head_round2.npz')
    bn = np.array([str(c).casefold() for c in base['labels']])
    out = defaultdict(lambda: np.empty(len(y), dtype=object))
    for s in sorted(menus):
        held = session == s
        w, b = fit(np.concatenate([wx, x[~held]]), wy + list(y[~held]),
                   np.concatenate([np.ones(len(wy)), np.full((~held).sum(), 10.0)]), classes, 100, .03, .001)
        for key, logits, n in (('WED head', x[held] @ base['weights'].T + base['bias'], bn),
                               ('Amrita-tuned head', x[held] @ w.T + b, names)):
            out[key][held] = n[logits.argmax(1)]
            on = np.isin(n, sorted(menus[s]))
            out[key + ' + menu'][held] = n[np.where(on, logits, -np.inf).argmax(1)]
    seen = defaultdict(set)
    for l, s in zip(y, session):
        seen[l].add(s)
    repeat = np.array([len(seen[l]) >= 2 for l in y])
    groups = {'repeated dishes': repeat, 'repeated dishes without salad': repeat & (y != 'salad'),
              'all regions': np.ones(len(y), bool), 'all regions without salad': y != 'salad'}
    report = {'menu sizes': {s: len(m) for s, m in sorted(menus.items())}}
    for g, keep in groups.items():
        report[g] = {'n': int(keep.sum()), 'trays': len(set(tray[keep])),
                     **{k: round(float((p[keep] == y[keep]).mean()), 4) for k, p in out.items()}}
    # Realistic menus, soft penalty; averaged over draws and also over trays.
    dishes = sorted(set(y))
    logits_of = {}
    for s in sorted(menus):
        held = session == s
        w, b = fit(np.concatenate([wx, x[~held]]), wy + list(y[~held]),
                   np.concatenate([np.ones(len(wy)), np.full((~held).sum(), 10.0)]), classes, 100, .03, .001)
        logits_of[s] = (held, x[held] @ w.T + b)
    keep = groups['repeated dishes without salad']
    def tray_mean(p):
        return {t: float((p[(tray == t) & keep] == y[(tray == t) & keep]).mean()) for t in sorted(set(tray[keep]))}
    base_t = tray_mean(out['Amrita-tuned head'])
    realistic = {'image only': {'regions': float((out['Amrita-tuned head'][keep] == y[keep]).mean()),
                                'tray mean': float(np.mean(list(base_t.values())))}}
    for title, penalty, drop in (('soft menu of 12', 2.0, 0), ('soft menu of 12, missing 1', 2.0, 1),
                                 ('strict menu of 12', np.inf, 0), ('strict menu of 12, missing 1', np.inf, 1)):
        acc, trays = [], []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            p = np.empty(len(y), dtype=object)
            for s, (held, logits) in logits_of.items():
                served = sorted(menus[s])
                extra = [d for d in dishes if d not in menus[s]]
                menu = served + list(rng.choice(extra, max(12 - len(served), 0), replace=False))
                for d in rng.choice(served, min(drop, len(served) - 1), replace=False):
                    menu.remove(d)
                on = np.isin(names, menu)
                p[held] = names[np.where(on, logits, logits - penalty).argmax(1)]
            acc.append((p[keep] == y[keep]).mean()); trays.append(tray_mean(p))
        avg = {t: np.mean([q[t] for q in trays]) for t in base_t}
        realistic[title] = {'regions': float(np.mean(acc)), 'min': float(min(acc)), 'max': float(max(acc)),
                            'tray mean': float(np.mean(list(avg.values()))),
                            'trays better/same/worse': [int(n) for n in (sum(avg[t] > base_t[t] + 1e-9 for t in avg),
                                                        sum(abs(avg[t] - base_t[t]) <= 1e-9 for t in avg),
                                                        sum(avg[t] < base_t[t] - 1e-9 for t in avg))]}
    report['realistic menus (repeated dishes without salad)'] = realistic
    ds = sorted(set(y[repeat]))
    report['per dish'] = {l: {k: round(float((p[y == l] == l).mean()), 2) for k, p in out.items()} for l in ds}
    Path('outputs/menu_prior/amrita_draft.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(realistic, indent=1))


if __name__ == '__main__':
    main()
