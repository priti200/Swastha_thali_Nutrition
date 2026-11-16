"""Train SegFormer semantic segmentation on the ITD thali dataset.

Fits a 6 GB GPU with SegFormer-B0 at 512 px, batch 2, grad-accum 4 (effective batch 8).

    # quick smoke test (16 images, 1 epoch)
    python train_segmentation.py --itd ../datasets/ITD --max-train 16 --val-frac 0.1 --epochs 1

    # real run
    python train_segmentation.py --itd ../datasets/ITD --epochs 30 --batch 2 --accum 4

Saves the best-mIoU checkpoint + processor to checkpoints/segformer_itd/.
"""
import argparse
import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from thali.seg_dataset import ITDSegDataset, itd_id2label, split_stamps


@torch.inference_mode()
def evaluate(model, loader, num_labels, device):
    """Accumulate a confusion matrix, return mIoU over all classes, mIoU over dishes (1..), pixel acc."""
    model.eval()
    conf = torch.zeros(num_labels, num_labels, dtype=torch.int64)
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        labels = batch["labels"]
        logits = model(pixel_values=pv).logits
        logits = torch.nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        pred = logits.argmax(1).cpu()
        k = (labels >= 0) & (labels < num_labels)
        conf += torch.bincount(num_labels * labels[k].long() + pred[k], minlength=num_labels**2).reshape(num_labels, num_labels)

    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    present = conf.sum(1) > 0            # classes that appear in the ground truth
    iou = tp / union.clamp(min=1)
    miou_all = iou[present].mean().item()
    dishes = present.clone(); dishes[0] = False
    miou_dish = iou[dishes].mean().item() if dishes.any() else 0.0
    pix_acc = (tp.sum() / conf.sum().clamp(min=1)).item()
    return miou_all, miou_dish, pix_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--itd", required=True)
    ap.add_argument("--backbone", default="nvidia/mit-b0")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-train", type=int, default=0, help="cap training images (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/segformer_itd")
    args = ap.parse_args()
    if args.accum < 1 or args.batch < 1 or args.epochs < 1:
        ap.error("--accum, --batch and --epochs must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    id2label = itd_id2label(args.itd)
    num_labels = len(id2label)

    processor = SegformerImageProcessor(do_reduce_labels=False,
                                        size={"height": args.img_size, "width": args.img_size})
    train_stamps, val_stamps = split_stamps(args.itd, "train", args.val_frac)
    if args.max_train:
        train_stamps = train_stamps[:args.max_train]
    print(f"train {len(train_stamps)} | val {len(val_stamps)} | classes {num_labels} | device {device}")

    train_ds = ITDSegDataset(args.itd, train_stamps, processor, augment=True)
    val_ds = ITDSegDataset(args.itd, val_stamps, processor, augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=False)
    val_ld = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    if not len(train_ld) or not len(val_ld):
        raise ValueError("Training and validation splits must both contain images")

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.backbone, num_labels=num_labels,
        id2label={i: id2label[i] for i in range(num_labels)},
        label2id={id2label[i]: i for i in range(num_labels)},
        ignore_mismatched_sizes=True,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_ld) / args.accum) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total_steps, 1), pct_start=0.1)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        opt.zero_grad()
        for step, batch in enumerate(train_ld, 1):
            pv = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                group_start = ((step - 1) // args.accum) * args.accum
                group_size = min(args.accum, len(train_ld) - group_start)
                loss = model(pixel_values=pv, labels=labels).loss / group_size
            loss.backward()
            running += loss.item() * group_size
            if step % args.accum == 0 or step == len(train_ld):
                opt.step(); sched.step(); opt.zero_grad()
            if step % (args.accum * 25) == 0:
                print(f"  epoch {epoch} step {step}/{len(train_ld)} loss {running/step:.3f}")

        miou_all, miou_dish, pix_acc = evaluate(model, val_ld, num_labels, device)
        print(f"epoch {epoch}: train_loss {running/len(train_ld):.3f} | "
              f"val mIoU(all) {miou_all:.3f} | mIoU(dishes) {miou_dish:.3f} | pixAcc {pix_acc:.3f}")
        if miou_dish > best:
            best = miou_dish
            model.save_pretrained(args.out); processor.save_pretrained(args.out)
            print(f"  saved best (mIoU dishes {best:.3f}) -> {args.out}")

    print(f"done. best val mIoU(dishes) {best:.3f}")


if __name__ == "__main__":
    main()
