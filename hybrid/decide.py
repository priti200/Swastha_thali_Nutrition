"""Choosing dish names in the hybrid system: menu hint, top choices, and when to ask the user.

Pure functions on classifier scores, so they are tested without images or a GPU.

* Menu hint (soft): dishes not on the day's menu lose ``penalty`` from their score (logit), so
  they become less likely but stay possible. 2.0 was selected on WED development plates
  (test_menu_prior.py, 21 Dec 2026). A strict filter was rejected: with one served dish missing
  from the menu it lost more than it gained.
* Ask, never drop: a dish below ``ask_below`` keeps the model's best guess (so plate totals do not
  silently lose it) and is marked "ask" with its top choices for a one-tap check.
"""
import numpy as np

from thali.nutrition import dish_key

MENU_PENALTY = 2.0
ASK_BELOW = 0.5
CHOICES = 3


def same_dish(table=None):
    """Function mapping a dish name to a key, so that aliases (phulka/roti) compare equal."""
    def key(name):
        row = table.get(name) if table is not None else None
        return dish_key(row["dish"]) if row is not None else dish_key(name)
    return key


def match_menu(menu, labels, key):
    """Split menu names into the model labels they cover and the names the model cannot predict."""
    label_keys = {}
    for label in labels:
        label_keys.setdefault(key(label), []).append(label)
    covered, unknown = set(), []
    for name in menu:
        hits = label_keys.get(key(name))
        if hits:
            covered.update(hits)
        else:
            unknown.append(name)
    return covered, unknown


def probabilities(logits, labels, menu_labels=None, penalty=MENU_PENALTY):
    """Softmax over classes, after lowering the scores of dishes not on the menu (if a menu is given)."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != len(labels):
        raise ValueError("logits must be (regions, classes) matching the labels")
    if menu_labels:
        on_menu = np.array([label in menu_labels for label in labels])
        logits = np.where(on_menu, logits, logits - penalty)
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def decide(probs, labels, ask_below=ASK_BELOW, k=CHOICES):
    """One decision per region: best guess, its probability, top-k choices, and whether to ask."""
    decisions = []
    for row in np.asarray(probs):
        order = np.argsort(-row, kind="stable")[:k]
        choices = [{"dish": labels[i], "p": round(float(row[i]), 3)} for i in order]
        best = choices[0]
        decisions.append({"dish": best["dish"], "confidence": best["p"],
                          "status": "ask" if best["p"] < ask_below else "auto", "choices": choices})
    return decisions
