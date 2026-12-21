"""How often is the right dish in the model's top 3? (Value of asking the user to tap.)"""
import csv
from pathlib import Path

import numpy as np

from test_menu_prior import CACHES
from thali.matching import LinearEmbeddingClassifier
from thali.nutrition import DishTable
from thali.thali_data import WED
from train_amrita_head import fit, load_amrita
from tune_rejection import load_cache

head = LinearEmbeddingClassifier.load(Path('data/recognition_head_round2.npz'))
names = np.array([n.casefold() for n in head.labels])
hit = {1: 0, 3: 0}; n = 0
for d in load_cache(Path(CACHES['test']), WED('../datasets/WED'), 'test'):
    order = np.argsort(-(d['embeddings'] @ head.weights.T + head.bias), axis=1)
    for j, name in enumerate(d['names']):
        i = d['ious'][:, j].argmax()
        if d['ious'][i, j] >= .5:
            n += 1
            for k in hit:
                hit[k] += name in names[order[i, :k]]
print('WED test, located dishes', n, {k: round(v / n, 3) for k, v in hit.items()})

rows, x = load_amrita(Path('data/amrita/labels.csv'), Path('data/amrita'))
y = np.array([r['label'].casefold() for r in rows]); s = np.array([r['session_id'] for r in rows])
wed = np.load('data/prototypes_round2.npz')
wx, wy = wed['embeddings'].astype(np.float32), [str(l).casefold() for l in wed['labels']]
classes = sorted(set(wy) | set(y)); cn = np.array(classes)
top = np.empty((len(y), 3), dtype=object)
for q in sorted(set(s)):
    h = s == q
    w, b = fit(np.concatenate([wx, x[~h]]), wy + list(y[~h]),
               np.concatenate([np.ones(len(wy)), np.full((~h).sum(), 10.)]), classes, 100, .03, .001)
    top[h] = cn[np.argsort(-(x[h] @ w.T + b), axis=1)[:, :3]]
keep = np.array([len(set(s[y == l])) > 1 and l != 'salad' for l in y])
print('Amrita draft, repeated dishes without salad', keep.sum(), 'top1', (top[keep, 0] == y[keep]).mean().round(3),
      'top3', (top[keep] == y[keep][:, None]).any(1).mean().round(3))
t = DishTable(Path('data/dish_table.csv'))
labels = sorted({r['label'] for r in csv.DictReader(open('data/amrita/reference_labels.csv', encoding='utf-8'))} - {'skip'})
print(len(labels), 'Amrita labels; not in nutrition table:', [l for l in labels if t.get(l) is None])
