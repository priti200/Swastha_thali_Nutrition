"""Few-shot fine-tune the DINOv2 linear recognition head on Amrita mess dishes.

Training data = WED training prototypes (so the 41 WED dishes are kept) plus the
labelled Amrita regions from data/amrita/labels.csv. Amrita examples are up-weighted
because there are far fewer of them.

Evaluation is leave-one-session-out: each Amrita meal session is held out in turn,
and the head is trained on WED plus the other sessions. Photos of one tray are
near-duplicates, so a per-photo split would overstate accuracy. Dishes that appear in
only one session cannot be tested this way and are reported separately.

Example:
    python train_amrita_head.py --labels data/amrita/labels.csv --out data/recognition_head_amrita.npz
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

SKIP = "skip"


def load_amrita(labels_path: Path, data: Path):
    with open(labels_path, newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["label"] and r["label"] != SKIP]
    cache, features = {}, []
    for r in rows:
        if r["image"] not in cache:
            cache[r["image"]] = np.load(data / "masks" / f"{r['image']}.npz")["embeddings"]
        features.append(cache[r["image"]][int(r["region"])])
    return rows, np.stack(features).astype(np.float32)


def fit(features, labels, sample_weight, classes, epochs, lr, weight_decay):
    index = {c: i for i, c in enumerate(classes)}
    x = torch.from_numpy(features)
    y = torch.tensor([index[l] for l in labels])
    w = torch.from_numpy(sample_weight.astype(np.float32))
    torch.manual_seed(42)
    model = torch.nn.Linear(x.shape[1], len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (torch.nn.functional.cross_entropy(model(x), y, reduction="none") * w).sum() / w.sum()
        loss.backward()
        optimizer.step()
    return model.weight.detach().numpy(), model.bias.detach().numpy()


def predict(weights, bias, classes, features):
    return [classes[i] for i in (features @ weights.T + bias).argmax(axis=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/amrita/labels.csv")
    ap.add_argument("--prototypes", default="data/prototypes_round2.npz")
    ap.add_argument("--baseline-head", default="data/recognition_head_round2.npz")
    ap.add_argument("--amrita-weight", type=float, default=10.0,
                    help="loss weight of one Amrita region relative to one WED prototype")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.001)
    ap.add_argument("--out", default="data/recognition_head_amrita.npz")
    ap.add_argument("--report", default="outputs/amrita_head_evaluation.json")
    args = ap.parse_args()

    labels_path = Path(args.labels)
    rows, amrita_x = load_amrita(labels_path, labels_path.parent)
    amrita_y = [r["label"] for r in rows]
    sessions = [r["session_id"] for r in rows]
    wed = np.load(args.prototypes)
    wed_x = wed["embeddings"].astype(np.float32)
    wed_y = [str(l).casefold() for l in wed["labels"]]
    # Amrita labels that match a WED dish name (case-insensitive) share its class.
    amrita_y = [l.casefold() for l in amrita_y]
    classes = sorted(set(wed_y) | set(amrita_y))

    def train(mask):
        x = np.concatenate([wed_x, amrita_x[mask]])
        y = wed_y + [l for l, keep in zip(amrita_y, mask) if keep]
        w = np.concatenate([np.ones(len(wed_y)), np.full(int(mask.sum()), args.amrita_weight)])
        return fit(x, y, w, classes, args.epochs, args.lr, args.weight_decay)

    base = np.load(args.baseline_head)
    base_classes = [str(c).casefold() for c in base["labels"]]
    base_pred = predict(base["weights"], base["bias"], base_classes, amrita_x)

    sessions_of = defaultdict(set)
    for label, session in zip(amrita_y, sessions):
        sessions_of[label].add(session)
    testable = {l for l, s in sessions_of.items() if len(s) >= 2}

    loso_pred = [None] * len(rows)
    for session in sorted(set(sessions)):
        held = np.array([s == session for s in sessions])
        weights, bias = train(~held)
        for i, label in zip(np.where(held)[0], predict(weights, bias, classes, amrita_x[held])):
            loso_pred[i] = label

    def accuracy(pred, keep):
        pairs = [(p, t) for p, t, k in zip(pred, amrita_y, keep) if k]
        return {"n": len(pairs), "accuracy": sum(p == t for p, t in pairs) / max(len(pairs), 1)}

    in_testable = [l in testable for l in amrita_y]
    report = {
        "amrita_regions": len(rows), "dishes": dict(Counter(amrita_y)),
        "sessions": dict(Counter(sessions)),
        "testable_dishes (in >= 2 sessions)": sorted(testable),
        "untestable_dishes (in 1 session)": sorted(set(amrita_y) - testable),
        "wed_only_head_on_testable": accuracy(base_pred, in_testable),
        "fine_tuned_head_leave_one_session_out_on_testable": accuracy(loso_pred, in_testable),
        "per_dish_loso_accuracy": {
            l: accuracy(loso_pred, [y == l for y in amrita_y])["accuracy"] for l in sorted(testable)},
        "confusions": dict(Counter(f"{t} -> {p}" for t, p, k in zip(amrita_y, loso_pred, in_testable)
                                   if k and p != t).most_common(15)),
        "amrita_weight": args.amrita_weight,
    }

    weights, bias = train(np.ones(len(rows), dtype=bool))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, weights=weights, bias=bias, labels=np.array(classes),
             epochs=np.array(args.epochs), learning_rate=np.array(args.lr),
             weight_decay=np.array(args.weight_decay))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_dish_loso_accuracy",)}, indent=2))
    print(f"Saved head with {len(classes)} classes to {args.out}")


if __name__ == "__main__":
    main()
