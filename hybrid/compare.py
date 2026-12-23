"""Measure what each hybrid part adds, on the same plates and trays (plan step 4).

WED test (36 plates, cached detections and embeddings; true names and weighed grams):
  current pipeline   - names below 0.5 reported "unknown" and left out of the totals
  hybrid             - best guess always kept; below ASK_BELOW the user is asked
  hybrid + menu      - plus the day's menu as a soft hint (menu = dishes on that day's TRAINING plates)
  hybrid + menu missing 2 - the same menu with two served dishes removed (mean of 5 draws)
Each hybrid row is scored before and after simulated taps. A simulated user, shown three choices,
picks the right dish if it is there ("tap"), otherwise types it ("typed"), and marks a region that is
mostly not on any dish as not food. This assumes the user always answers correctly.
Plate nutrition uses the old table on both sides for kcal/protein/carbs/fat (recipe error excluded, as
before) and the new table on both sides for fibre.

Amrita (DRAFT labels, not yet reviewed): leave-one-session-out heads as in test_menu_amrita.py.

    python -m hybrid.compare [wed] [amrita]   # about 2 minutes on the GPU; writes outputs/hybrid/compare.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_pipeline import match_count, metrics
from nutrition_plus import NutritionTable
from thali.estimation import LearnedWeightEstimator
from thali.matching import LinearEmbeddingClassifier
from thali.nutrition import DishTable
from thali.postprocessing import fragment_groups
from thali.segmentation import Segment
from thali.thali_data import WED

from .decide import ASK_BELOW, MENU_PENALTY, decide, probabilities

CACHE = Path("outputs/rejection_test_cache/test/config")
HEAD = Path("data/recognition_head_round2.npz")
OLD_NUTRIENTS = ("kcal", "protein_g", "carbs_g", "fat_g")
REMOVED = None


def load_plates(wed):
    samples = {s.stamp: s for s in wed.samples("test")}
    plates = []
    for row in json.loads((CACHE / "predictions.json").read_text()):
        s = samples[row["stamp"]]
        with np.load(CACHE / f"{s.stamp}_masks.npz") as z:
            masks, emb = z["masks"], z["embeddings"]
        gt, ids = s.mask(), s.class_ids(800)
        ious = np.zeros((len(masks), len(ids)))
        cover = np.zeros((len(masks), len(ids)))     # share of the region lying on each true dish
        for j, cid in enumerate(ids):
            region = gt == cid
            for i, m in enumerate(masks):
                inter = np.count_nonzero(m & region)
                ious[i, j] = inter / max(np.count_nonzero(m | region), 1)
                cover[i, j] = inter / max(np.count_nonzero(m), 1)
        names = [wed.index_map[c].casefold() for c in ids]
        plates.append({"sample": s, "masks": masks, "emb": emb, "ious": ious, "cover": cover,
                       "names": np.array(names), "day": row["plate_id"].split("/")[0],
                       "weights": {wed.index_map[c].casefold(): g for c, g in s.weights.items()}})
    return plates


def user_answer(plate, i):
    """The dish a correct user would give for region i, or REMOVED if it is mostly not food."""
    if not plate["names"].size:
        return REMOVED
    j = plate["cover"][i].argmax()
    return plate["names"][j] if plate["cover"][i, j] >= 0.5 else REMOVED


def label_plate(plate, head, labels, mode, menu=None, ask_below=ASK_BELOW, tap=False):
    """Return (labels per region or REMOVED, asks, taps, typed)."""
    logits = plate["emb"] @ head.weights.T + head.bias
    if mode == "current":
        probs = probabilities(logits, labels)
        return [labels[p.argmax()] if p.max() >= 0.5 else REMOVED for p in probs], 0, 0, 0
    probs = probabilities(logits, labels, menu, MENU_PENALTY)
    out, asks, taps, typed = [], 0, 0, 0
    for i, d in enumerate(decide(probs, labels, ask_below)):
        if d["status"] == "ask":
            asks += 1
            if tap:
                answer = user_answer(plate, i)
                if answer is not REMOVED:
                    picked = answer in [c["dish"] for c in d["choices"]]
                    taps += picked
                    typed += not picked
                out.append(answer)
                continue
        out.append(d["dish"])
    return out, asks, taps, typed


def score_names(plates, labelled):
    total = dict(predicted=0, actual=0, correct=0, localized=0)
    for plate, names in zip(plates, labelled):
        keep = np.array([n is not REMOVED for n in names], dtype=bool)
        predicted = np.array([n for n in names if n is not REMOVED])
        same = (predicted[:, None] == plate["names"][None, :]) if keep.any() else np.zeros((0, len(plate["names"])), bool)
        total["predicted"] += int(keep.sum())
        total["actual"] += len(plate["names"])
        total["correct"] += match_count(plate["ious"][keep], same, 0.5)
        total["localized"] += match_count(plate["ious"], np.ones_like(plate["ious"], bool), 0.5)
    return metrics(total)


class Grams:
    """Learned weight per group of regions, cached because groups repeat across settings."""
    def __init__(self):
        self.model = LearnedWeightEstimator(Path("checkpoints/weight_resnet18/best.pt"), "cuda")
        self.cache = {}

    def plate(self, plate, names):
        image = None
        grams = {}
        kept = [i for i, n in enumerate(names) if n is not REMOVED]
        masks = [plate["masks"][i] for i in kept]
        for group in fragment_groups(masks, [names[i] for i in kept]):
            ids = tuple(kept[g] for g in group)
            key = (plate["sample"].stamp, ids)
            if key not in self.cache:
                if image is None:
                    image = plate["sample"].image()
                merged = np.logical_or.reduce([plate["masks"][i] for i in ids])
                self.cache[key] = self.model(image, Segment(np.zeros(4), merged, 1, ""), "", None)
            area = sum(plate["masks"][i].sum() for i in ids)
            for i in ids:
                grams[i] = self.cache[key] * plate["masks"][i].sum() / max(area, 1)
        return grams


def plate_error(plates, labelled, grams, old, new):
    errors = defaultdict(list)
    truth = defaultdict(list)
    for plate, names in zip(plates, labelled):
        g = grams.plate(plate, names)
        for nutrient, table, key in [(n, old, n) for n in OLD_NUTRIENTS] + [("fibre_g", new, "fibre_g")]:
            portion = (lambda d, w: table.nutrition(d, w)[key]) if table is old else (lambda d, w: table.portion(d, w)[key])
            true = sum(portion(d, w) or 0 for d, w in plate["weights"].items())
            pred = sum(portion(names[i], w) or 0 for i, w in g.items())
            errors[nutrient].append(pred - true)
            truth[nutrient].append(true)
    out = {}
    for n in errors:
        e, t = np.array(errors[n]), np.array(truth[n])
        out[n] = {"error % of mean": round(float(abs(e).mean() / t.mean() * 100), 1),
                  "within 20%": round(float((abs(e) <= 0.2 * t).mean() * 100), 1),
                  "bias % of mean": round(float(e.mean() / t.mean() * 100), 1)}
    return out


def wed_part():
    wed = WED("../datasets/WED")
    head = LinearEmbeddingClassifier.load(HEAD)
    labels = [l.casefold() for l in head.labels]
    plates = load_plates(wed)
    menus = defaultdict(set)
    for s in wed.samples("train"):
        menus[s.plate_id.split("/")[0]].update(wed.index_map[c].casefold() for c in s.class_ids(800))
    old, new, grams = DishTable(Path("data/dish_table.csv")), NutritionTable(), Grams()

    def missing(seed):
        rng = random.Random(seed)
        return {d: m - set(rng.sample(sorted(m), 2)) for d, m in menus.items()}

    settings = {"current pipeline (unknown below 0.5)": ("current", lambda p, s: None),
                "hybrid, no menu": ("hybrid", lambda p, s: None),
                "hybrid + menu": ("hybrid", lambda p, s: menus[p["day"]]),
                "hybrid + menu missing 2": ("hybrid", None)}
    report = {}
    for name, (mode, menu_of) in settings.items():
        for tap in ((False,) if mode == "current" else (False, True)):
            seeds = range(5) if menu_of is None else [0]
            runs = []
            for seed in seeds:
                cut = missing(seed) if menu_of is None else None
                get = (lambda p, s, cut=cut: cut[p["day"]]) if menu_of is None else menu_of
                rows = [label_plate(p, head, labels, mode, get(p, seed), tap=tap) for p in plates]
                runs.append(rows)
            title = name + (", after taps" if tap else ", before taps" if mode != "current" else "")
            names_scores = [score_names(plates, [r[0] for r in rows]) for rows in runs]
            nutrition = [plate_error(plates, [r[0] for r in rows], grams, old, new) for rows in runs]
            asks = np.mean([[r[1] for r in rows] for rows in runs], axis=0)
            report[title] = {
                "F1": round(float(np.mean([m["f1"] for m in names_scores])) * 100, 1),
                "precision": round(float(np.mean([m["precision"] for m in names_scores])) * 100, 1),
                "recall": round(float(np.mean([m["recall"] for m in names_scores])) * 100, 1),
                "asks per plate": round(float(asks.mean()), 2),
                "plates with more than 2 asks": int((asks > 2).sum()),
                "tapped / typed": [int(np.mean([sum(r[2] for r in rows) for rows in runs])),
                                   int(np.mean([sum(r[3] for r in rows) for rows in runs]))],
                "nutrition": {n: round(float(np.mean([x[n]["error % of mean"] for x in nutrition])), 1) for n in nutrition[0]},
                "kcal within 20% of plates": round(float(np.mean([x["kcal"]["within 20%"] for x in nutrition])), 1),
            }
    sweep = {}
    for ask_below in (0.3, 0.5, 0.7):
        rows = [label_plate(p, head, labels, "hybrid", menus[p["day"]], ask_below, tap=True) for p in plates]
        sweep[ask_below] = {"F1 after taps": round(score_names(plates, [r[0] for r in rows])["f1"] * 100, 1),
                            "asks per plate": round(float(np.mean([r[1] for r in rows])), 2)}
    return {"plates": len(plates), "settings": report, "ask threshold (hybrid + menu)": sweep}


def amrita_part():
    from train_amrita_head import fit, load_amrita
    rows, x = load_amrita(Path("data/amrita/labels.csv"), Path("data/amrita"))
    y = np.array([r["label"].casefold() for r in rows])
    session = np.array([r["session_id"] for r in rows])
    image = np.array([r["image"] for r in rows])
    wed = np.load("data/prototypes_round2.npz")
    wx, wy = wed["embeddings"].astype(np.float32), [str(l).casefold() for l in wed["labels"]]
    classes = sorted(set(wy) | set(y))
    menus = {s: set(y[session == s]) for s in set(session)}
    seen = defaultdict(set)
    for label, s in zip(y, session):
        seen[label].add(s)
    repeated = np.array([len(seen[l]) >= 2 and l != "salad" for l in y])
    logits = np.zeros((len(y), len(classes)))
    for s in sorted(menus):
        held = session == s
        w, b = fit(np.concatenate([wx, x[~held]]), wy + list(y[~held]),
                   np.concatenate([np.ones(len(wy)), np.full((~held).sum(), 10.0)]), classes, 100, .03, .001)
        logits[held] = x[held] @ w.T + b
    dishes = sorted(set(y))

    def run(menu_of, seed, ask_below=ASK_BELOW):
        rng = np.random.default_rng(seed)
        menus_now = {s: menu_of(s, rng) for s in sorted(menus)}
        best = np.empty(len(y), dtype=object)
        ask = np.zeros(len(y), bool)
        in_top3 = np.zeros(len(y), bool)
        for s, menu in menus_now.items():
            held = np.where(session == s)[0]
            probs = probabilities(logits[held], classes, menu, MENU_PENALTY)
            for i, d in zip(held, decide(probs, classes, ask_below)):
                best[i], ask[i] = d["dish"], d["status"] == "ask"
                in_top3[i] = y[i] in [c["dish"] for c in d["choices"]]
        after = np.where(ask, y, best)
        per_photo = [ask[image == p].sum() for p in sorted(set(image))]
        return {"correct before taps": (best == y)[repeated].mean(), "correct after taps": (after == y)[repeated].mean(),
                "asked": ask[repeated].mean(), "typed (asked, not in top 3)": (ask & ~in_top3)[repeated].mean(),
                "asks per photo": np.mean(per_photo), "photos with more than 2 asks": np.mean(np.array(per_photo) > 2)}

    def padded(drop):
        def menu_of(s, rng):
            served = sorted(menus[s])
            extra = [d for d in dishes if d not in menus[s]]
            menu = served + list(rng.choice(extra, max(12 - len(served), 0), replace=False))
            for d in rng.choice(served, min(drop, len(served) - 1), replace=False):
                menu.remove(d)
            return set(menu)
        return menu_of

    def summary(runs):
        return {k: round(float(np.mean([r[k] for r in runs])), 2) if k == "asks per photo"
                else round(float(np.mean([r[k] for r in runs])) * 100, 1) for k in runs[0]}

    report = {"regions (repeated dishes, no salad)": int(repeated.sum()), "photos": len(set(image)),
              "note": "DRAFT labels; leave-one-session-out heads; menus padded to 12 dishes; "
                      "asks per photo count every labelled region, scores only repeated dishes without salad"}
    settings = (("hybrid, no menu", lambda s, rng: None, [0]),
                ("hybrid + menu of 12", padded(0), range(20)),
                ("hybrid + menu of 12, missing 1", padded(1), range(20)))
    for title, menu_of, seeds in settings:
        report[title] = summary([run(menu_of, seed) for seed in seeds])
    report["ask threshold"] = {f"{title}, ask below {a}": summary([run(menu_of, seed, a) for seed in list(seeds)[:5]])
                               for title, menu_of, seeds in settings[:2] for a in (0.5, 0.7, 0.8, 0.9)}
    return report


def main():
    import sys
    parts = {"WED test": wed_part, "Amrita drafts": amrita_part}
    wanted = [a for a in sys.argv[1:] if a in ("wed", "amrita")] or ["wed", "amrita"]
    out = Path("outputs/hybrid/compare.json")
    report = json.loads(out.read_text()) if out.is_file() else {}
    for name, part in parts.items():
        if name.split()[0].lower() in wanted:
            report[name] = part()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
