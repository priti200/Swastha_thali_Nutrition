"""Does adding colour and texture features to DINOv2 name dishes better?

Same linear head and training settings as train_amrita_head.py; only the input changes:
  dino            - the 384 DINOv2 numbers (the current model)
  dino+ct (x a)   - DINOv2 plus the 81 colour/texture numbers. The colour/texture block is
                    standardised on the training rows and scaled so one of its numbers has
                    a times the typical spread of one DINOv2 number. a = 1 is fixed in advance;
                    0.5 and 2 are shown to see how sensitive the result is.
  ct only         - the colour/texture numbers alone (for diagnosis)

Tests
  Amrita (DRAFT labels): leave one meal session out, as train_amrita_head.py; only the 9 dishes
         seen at two or more sessions can be scored. Reported with and without salad.
  WED:   heads trained on WED training crops only, scored on the 36 cached test plates
         (best guess for every region, correct = right name and IoU >= 0.5, as compare.py).

    python -m colour_texture.experiment        # about 2 minutes; writes outputs/colour_texture/
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare_amrita import load_photo
from train_amrita_head import fit, load_amrita

from .features import SIZE, crop_features, region_features

OUT = Path("outputs/colour_texture")
CROPS = Path("data/ds_crops_round2")
PROTOTYPES = Path("data/prototypes_round2.npz")
LABELS = Path("data/amrita/labels.csv")
AMRITA_WEIGHT, EPOCHS, LR, WEIGHT_DECAY = 10.0, 100, 0.03, 0.001
ALPHAS = (0.5, 1.0, 2.0)
HEADLINE_ALPHA = 1.0
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def wed_crop_features():
    """Colour/texture for each WED prototype, in the order build_prototypes.py used."""
    paths, labels = [], []
    for dish_dir in sorted(p for p in CROPS.iterdir() if p.is_dir()):
        files = [f for f in sorted(dish_dir.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
        paths += files
        labels += [dish_dir.name.casefold()] * len(files)
    return np.stack([crop_features(p) for p in paths]), labels


def amrita_features(rows):
    out = np.zeros((len(rows), SIZE), np.float32)
    by_image = defaultdict(list)
    for i, r in enumerate(rows):
        by_image[r["image"]].append(i)
    for image, idx in by_image.items():
        rgb = np.asarray(load_photo(LABELS.parent / "images" / f"{image}.jpg"))
        masks = np.load(LABELS.parent / "masks" / f"{image}.npz")["masks"]
        for i in idx:
            out[i] = region_features(rgb, masks[int(rows[i]["region"])])
    return out


def cached(name, make):
    path = OUT / f"{name}.npy"
    if path.exists():
        return np.load(path)
    value = make()
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, value)
    return value


class Combiner:
    """Joins DINOv2 and colour/texture blocks with statistics from the training rows only."""
    def __init__(self, dino, ct, alpha):
        self.alpha = alpha
        self.mean, self.std = ct.mean(axis=0), ct.std(axis=0) + 1e-6
        self.dino_spread = float(dino.std(axis=0).mean())

    def __call__(self, dino, ct):
        z = (ct - self.mean) / self.std * self.dino_spread * self.alpha
        if dino is None:
            return z.astype(np.float32)
        return np.concatenate([dino, z], axis=1).astype(np.float32)


def train_and_predict(variant, train_dino, train_ct, y, w, classes, test_dino, test_ct):
    if variant == "dino":
        xtr, xte = train_dino, test_dino
    else:
        alpha = HEADLINE_ALPHA if variant == "ct only" else float(variant.split("x ")[1].rstrip(")"))
        join = Combiner(train_dino, train_ct, alpha)
        keep = variant != "ct only"
        xtr = join(train_dino if keep else None, train_ct)
        xte = join(test_dino if keep else None, test_ct)
    weights, bias = fit(xtr, y, w, classes, EPOCHS, LR, WEIGHT_DECAY)
    return xte @ weights.T + bias


VARIANTS = ["dino"] + [f"dino+ct (x {a:g})" for a in ALPHAS] + ["ct only"]


def amrita_test(wed_dino, wed_ct, wed_y):
    rows, dino = load_amrita(LABELS, LABELS.parent)
    ct = cached("amrita_ct", lambda: amrita_features(rows))
    y = [r["label"].casefold() for r in rows]
    session = np.array([r["session_id"] for r in rows])
    classes = sorted(set(wed_y) | set(y))
    seen = defaultdict(set)
    for label, s in zip(y, session):
        seen[label].add(s)
    testable = np.array([len(seen[l]) >= 2 for l in y])
    salad = np.array([l == "salad" for l in y])
    y = np.array(y)

    results = {}
    for variant in VARIANTS:
        pred = np.empty(len(rows), dtype=object)
        for s in sorted(set(session)):
            held = session == s
            logits = train_and_predict(
                variant, np.concatenate([wed_dino, dino[~held]]), np.concatenate([wed_ct, ct[~held]]),
                wed_y + list(y[~held]),
                np.concatenate([np.ones(len(wed_y)), np.full(int((~held).sum()), AMRITA_WEIGHT)]),
                classes, dino[held], ct[held])
            pred[held] = [classes[i] for i in logits.argmax(axis=1)]
        right = pred == y

        def acc(keep):
            return round(100 * float(right[keep].mean()), 1)
        per_dish = {d: acc(testable & (y == d)) for d in sorted(set(y[testable]))}
        confusions = Counter(f"{t} -> {p}" for t, p, k in zip(y, pred, testable) if k and t != p)
        results[variant] = {
            "all_9_dishes": acc(testable), "without_salad": acc(testable & ~salad),
            "regions": int(testable.sum()), "regions_without_salad": int((testable & ~salad).sum()),
            "per_dish": per_dish, "top_confusions": dict(confusions.most_common(8))}
        print(f"amrita  {variant:18s} all {results[variant]['all_9_dishes']:5.1f}  "
              f"no salad {results[variant]['without_salad']:5.1f}")
    return results


def wed_test(wed_dino, wed_ct, wed_y):
    from thali.thali_data import WED
    from hybrid.compare import CACHE, load_plates, score_names

    wed = WED("../datasets/WED")
    plates = load_plates(wed)

    def plate_ct():
        out = []
        for p in plates:
            rgb = np.asarray(p["sample"].image().convert("RGB"))
            out.append(np.stack([region_features(rgb, m) for m in p["masks"]]) if len(p["masks"])
                       else np.zeros((0, SIZE), np.float32))
        return np.concatenate(out)
    ct = cached("wed_test_ct", plate_ct)
    dino = np.concatenate([p["emb"] for p in plates]).astype(np.float32)
    sizes = np.cumsum([0] + [len(p["masks"]) for p in plates])
    classes = sorted(set(wed_y))

    results = {}
    for variant in VARIANTS:
        logits = train_and_predict(variant, wed_dino, wed_ct, wed_y, np.ones(len(wed_y)),
                                   classes, dino, ct)
        names = [classes[i] for i in logits.argmax(axis=1)]
        labelled = [names[sizes[k]:sizes[k + 1]] for k in range(len(plates))]
        m = score_names(plates, labelled)
        results[variant] = {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in m.items()}
        print(f"wed     {variant:18s} " + "  ".join(f"{k} {results[variant][k]}" for k in ("precision", "recall", "f1")))
    return results


def main():
    proto = np.load(PROTOTYPES)
    wed_dino = proto["embeddings"].astype(np.float32)
    wed_ct, crop_labels = None, None

    def make():
        nonlocal crop_labels
        feats, crop_labels = wed_crop_features()
        return feats
    wed_ct = cached("wed_crop_ct", make)
    wed_y = [str(l).casefold() for l in proto["labels"]]
    if crop_labels is not None:
        assert crop_labels == wed_y, "crop order does not match the prototype bank"
    assert len(wed_ct) == len(wed_y)

    report = {"note": "Amrita uses DRAFT labels. alpha = 1 was fixed before the test; 0.5 and 2 are "
                      "shown for sensitivity, so picking the best of them would be tuning on the test.",
              "amrita_leave_one_session_out": amrita_test(wed_dino, wed_ct, wed_y),
              "wed_test_36_plates": wed_test(wed_dino, wed_ct, wed_y)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    print(f"written {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
