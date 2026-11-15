"""Visual sanity-check for the ITD and WED datasets before any training.

Saves, for a few random plates:
  - the image with each dish mask tinted and labelled (name, and grams for WED)
and prints a per-dish table so you can confirm images, masks and weights line up.

    python inspect_datasets.py --itd ../datasets/ITD --wed ../datasets/WED --n 4

Outputs go to outputs/dataset_check/.
"""
import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from thali.thali_data import ITD, WED


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def overlay(sample, index_map, out_path):
    image = sample.image()
    mask = sample.mask()
    canvas = np.array(image).astype(np.float32)
    rng = np.random.default_rng(0)
    rows = []
    for cid in sample.class_ids():
        colour = rng.integers(60, 255, 3)
        region = mask == cid
        canvas[region] = 0.5 * canvas[region] + 0.5 * colour
        ys, xs = np.where(region)
        name = index_map.get(cid, f"id{cid}")
        grams = sample.weights.get(cid)
        rows.append((name, grams, int(xs.mean()), int(ys.mean()), colour))

    out = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    font = _font(max(16, out.width // 45))
    for name, grams, cx, cy, colour in rows:
        label = f"{name}" + (f" {grams:.0f}g" if grams is not None else "")
        draw.text((cx, cy), label, fill=(255, 255, 255), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0), anchor="mm")
    out.save(out_path)
    return rows


def check(ds, index_map, split, n, out_dir, tag):
    samples = ds.samples(split)
    print(f"\n=== {tag}: {len(samples)} samples in split '{split}' ===")
    if not samples:
        return
    for s in random.sample(samples, min(n, len(samples))):
        rows = overlay(s, index_map, os.path.join(out_dir, f"{tag}_{s.stamp}.png"))
        head = f"{tag}  {s.stamp}" + (f"  plate {s.plate_id}" if s.plate_id else "")
        print(f"\n{head}")
        for name, grams, *_ in rows:
            print(f"    {name:<22}{'' if grams is None else f'{grams:6.0f} g'}")
        if s.weights:
            print(f"    {'TOTAL':<22}{sum(s.weights.values()):6.0f} g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--itd", help="path to ITD root")
    ap.add_argument("--wed", help="path to WED root")
    ap.add_argument("--n", type=int, default=4, help="plates to visualise per dataset")
    ap.add_argument("--out", default="outputs/dataset_check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    if args.itd:
        ds = ITD(args.itd)
        check(ds, ds.index_map, "train", args.n, args.out, "ITD")
    if args.wed:
        ds = WED(args.wed)
        check(ds, ds.index_map, "test", args.n, args.out, "WED")
    print(f"\nOverlays saved to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
