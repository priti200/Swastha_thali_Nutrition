"""Fit a linear classifier on WED training-plate DINOv2 prototype embeddings.

Example:
    python train_recognition_head.py --prototypes data/prototypes_round2.npz --exclude-plates docs/results/round2-fresh-plates.json --out data/recognition_head_round2.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototypes", default="data/prototypes_round2.npz")
    ap.add_argument("--exclude-plates", help="JSON list of evaluation plates that must not appear in prototype provenance")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.001)
    ap.add_argument("--out", default="data/recognition_head_round2.npz")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")

    prototype_path = Path(args.prototypes)
    provenance_path = prototype_path.with_suffix(".manifest.json")
    if not provenance_path.is_file():
        raise ValueError(f"Prototype provenance is required: {provenance_path}")

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    crops = provenance.get("crops")
    if not isinstance(crops, list):
        raise ValueError("Prototype provenance must contain a crops list.")
    if args.exclude_plates:
        excluded = set(json.loads(Path(args.exclude_plates).read_text(encoding="utf-8")))
        overlap = excluded.intersection(provenance.get("plate_ids", []))
        if overlap:
            raise ValueError(f"Prototype provenance overlaps excluded plates: {sorted(overlap)[:5]}")

    archive = np.load(prototype_path)
    embeddings = archive["embeddings"].astype(np.float32)
    source_labels = archive["labels"].tolist()
    if len(crops) != len(source_labels):
        raise ValueError("Prototype provenance count does not match the prototype archive.")
    if any(row.get("dish", "").casefold() != str(label).casefold()
           for row, label in zip(crops, source_labels)):
        raise ValueError("Prototype labels do not match their provenance manifest.")

    label_by_key = {}
    for label in source_labels:
        label_by_key.setdefault(str(label).casefold(), str(label))
    labels = sorted(label_by_key, key=str.casefold)
    label_to_id = {label.casefold(): i for i, label in enumerate(labels)}
    targets = torch.tensor([label_to_id[str(label).casefold()] for label in source_labels], dtype=torch.long)
    features = torch.from_numpy(embeddings)

    torch.manual_seed(42)
    model = torch.nn.Linear(features.shape[1], len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(features), targets)
        loss.backward()
        optimizer.step()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        weights=model.weight.detach().cpu().numpy(),
        bias=model.bias.detach().cpu().numpy(),
        labels=np.array(labels),
        epochs=np.array(args.epochs),
        learning_rate=np.array(args.lr),
        weight_decay=np.array(args.weight_decay),
    )
    print(f"Trained {len(labels)} classes on {len(source_labels)} prototypes for {args.epochs} epochs.")
    print(f"Saved linear recognition head to {out}")


if __name__ == "__main__":
    main()
