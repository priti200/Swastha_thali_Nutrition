"""Train a learned dish-weight estimator on plate-disjoint WED splits.

Example:
    python train_weight_estimator.py --wed data/datasets/WED --epochs 20 --out checkpoints/weight_resnet18
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from thali.estimation import WeightEstimationNetwork
from thali.thali_data import WED
from thali.weight_dataset import WEDWeightDataset


def plate_split(wed_root: str, val_fraction: float = 0.2):
    wed = WED(wed_root)
    plates = sorted({sample.plate_id for sample in wed.samples("train")})
    if len(plates) < 5:
        raise ValueError("At least five WED training plates are required for plate-disjoint training.")
    rng = random.Random(42)
    rng.shuffle(plates)
    n_val = max(1, round(len(plates) * val_fraction))
    return plates[n_val:], plates[:n_val]


def evaluate(model, loader, max_grams, device):
    model.eval()
    abs_errors = []
    squared_errors = []
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device)
            area = batch["mask_area_ratio"].to(device)
            target = batch["grams"].to(device) * max_grams
            prediction = model(image, area)
            error = prediction - target
            abs_errors.append(error.abs())
            squared_errors.append(error.square())
    mae = torch.cat(abs_errors).mean().item()
    rmse = torch.cat(squared_errors).mean().sqrt().item()
    return mae, rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wed", required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--max-grams", type=float, default=500.0)
    ap.add_argument("--out", default="checkpoints/weight_resnet18")
    args = ap.parse_args()

    train_plates, val_plates = plate_split(args.wed, args.val_fraction)
    train_ds = WEDWeightDataset(args.wed, train_plates, max_grams=args.max_grams)
    val_ds = WEDWeightDataset(args.wed, val_plates, max_grams=args.max_grams)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WeightEstimationNetwork(args.backbone, pretrained=True, max_grams=args.max_grams).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = torch.nn.L1Loss()

    best_mae = float("inf")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            image = batch["image"].to(device)
            area = batch["mask_area_ratio"].to(device)
            target = batch["grams"].to(device) * args.max_grams
            optimizer.zero_grad(set_to_none=True)
            prediction = model(image, area)
            loss = loss_fn(prediction, target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        mae, rmse = evaluate(model, val_loader, args.max_grams, device)
        print(f"epoch {epoch}: train_MAE {sum(losses)/len(losses):.2f}g | val_MAE {mae:.2f}g | val_RMSE {rmse:.2f}g")
        if mae < best_mae:
            best_mae = mae
            torch.save({
                "state_dict": model.state_dict(),
                "backbone": args.backbone,
                "max_grams": args.max_grams,
                "train_plates": train_plates,
                "val_plates": val_plates,
                "val_mae_g": mae,
                "val_rmse_g": rmse,
            }, out / "best.pt")
            (out / "training_metadata.json").write_text(json.dumps({
                "train_plates": train_plates,
                "val_plates": val_plates,
                "val_mae_g": mae,
                "val_rmse_g": rmse,
            }, indent=2))

    print(f"done. best val MAE {best_mae:.2f}g -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
