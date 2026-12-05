"""Train colour/texture recognition using plate-disjoint labelled crops."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from thali.ct_dataset import CropDataset, split_crops
from thali.ct_vit import ColourTextureViT


def contrastive_loss(embeddings, labels, temperature=0.1):
    """Supervised contrastive loss; two views ensure a positive for every anchor."""
    similarity = embeddings.float() @ embeddings.float().T / temperature
    identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    log_probability = similarity - similarity.masked_fill(identity, -torch.inf).logsumexp(1, keepdim=True)
    counts = positives.sum(1)
    valid = counts > 0
    if not valid.any():
        return embeddings.sum() * 0
    losses = -log_probability.masked_fill(~positives, 0).sum(1) / counts.clamp_min(1)
    return losses[valid].mean()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        _, logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    return {"loss": loss_sum / total, "accuracy": correct / total, "crops": total}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/ds_crops_round2")
    ap.add_argument("--exclude-plates", default="docs/results/round2-fresh-plates.json")
    ap.add_argument("--out", default="checkpoints/ct_vit")
    ap.add_argument("--backbone", default="vit_small_patch16_224")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8, help="original crops; two views per crop are used")
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--embedding-weight", type=float, default=0.1)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="random initialisation (for smoke checks)")
    args = ap.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0 or args.lr <= 0 or args.embedding_weight < 0:
        ap.error("epochs/batch/lr must be positive; workers/embedding-weight must be nonnegative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    excluded = json.loads(Path(args.exclude_plates).read_text()) if args.exclude_plates else []
    train, val, labels = split_crops(args.src, args.val_fraction, args.seed, excluded)
    out = Path(args.out)
    if (out / "best.pt").exists():
        raise ValueError("Output already contains best.pt; choose a new --out directory")
    out.mkdir(parents=True, exist_ok=True)
    provenance = {"train_plate_ids": sorted({row["plate_id"] for row in train}),
                  "val_plate_ids": sorted({row["plate_id"] for row in val}),
                  "excluded_plate_ids": sorted(excluded), "train_crops": len(train),
                  "val_crops": len(val), "labels": labels, "arguments": vars(args)}
    (out / "split.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    loaders = [DataLoader(CropDataset(args.src, rows, labels, training=training),
                          batch_size=args.batch, shuffle=training, num_workers=args.workers,
                          pin_memory=device == "cuda") for rows, training in [(train, True), (val, False)]]
    model_config = {"backbone": args.backbone, "embed_dim": 256, "n_orient": 4, "wavelengths": [4.0, 8.0]}
    model = ColourTextureViT(num_classes=len(labels), pretrained=not args.no_pretrained,
                             **model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best, history = -1.0, []
    print(f"{device}: {len(train)} train / {len(val)} validation crops, {len(labels)} classes", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, total = 0.0, 0
        for first, second, target in loaders[0]:
            images = torch.cat([first, second]).to(device)
            targets = target.repeat(2).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                embeddings, logits = model(images)
                loss = F.cross_entropy(logits, targets) + args.embedding_weight * contrastive_loss(embeddings, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(target)
            total += len(target)
        validation = evaluate(model, loaders[1], device)
        if not math.isfinite(validation["loss"]):
            raise RuntimeError("Non-finite validation loss")
        record = {"epoch": epoch, "train_loss": running / total, "validation": validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation["accuracy"] > best:
            best = validation["accuracy"]
            payload = {"format_version": 1, "model_config": model_config, "labels": labels,
                       "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                       "epoch": epoch, "validation": validation, "provenance": provenance}
            temporary = out / "best.tmp"
            torch.save(payload, temporary)
            temporary.replace(out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        scheduler.step()
    print(f"Best validation accuracy: {best:.3%}; checkpoint: {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
