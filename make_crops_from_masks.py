"""Cut per-dish crops from ground-truth masks, to build kNN prototypes.

For each plate, each dish region (by its mask) is cropped (background blacked out) and
saved under <out>/<dish-name>/<stamp>_<id>.png, capped at --per-class per dish.

    python make_crops_from_masks.py --wed ../datasets/WED --split train --out data/ds_crops --per-class 25
"""
import argparse
import os
from collections import defaultdict

import numpy as np
from PIL import Image

from thali.thali_data import WED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wed", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/ds_crops")
    ap.add_argument("--per-class", type=int, default=25)
    ap.add_argument("--min-pixels", type=int, default=800)
    ap.add_argument("--pad", type=int, default=6)
    args = ap.parse_args()

    ds = WED(args.wed)
    counts = defaultdict(int)
    samples = ds.samples(args.split)
    for s in samples:
        image = np.array(s.image())
        mask = s.mask()
        for cid in s.class_ids(min_pixels=args.min_pixels):
            name = ds.index_map.get(cid, f"id{cid}")
            if counts[name] >= args.per_class:
                continue
            region = mask == cid
            ys, xs = np.where(region)
            y0, y1 = max(ys.min() - args.pad, 0), min(ys.max() + args.pad + 1, image.shape[0])
            x0, x1 = max(xs.min() - args.pad, 0), min(xs.max() + args.pad + 1, image.shape[1])
            crop = image[y0:y1, x0:x1].copy()
            crop[~region[y0:y1, x0:x1]] = 0
            d = os.path.join(args.out, name)
            os.makedirs(d, exist_ok=True)
            Image.fromarray(crop).save(os.path.join(d, f"{s.stamp}_{cid}.png"))
            counts[name] += 1

    total = sum(counts.values())
    print(f"{total} crops across {len(counts)} dishes -> {args.out}")
    for name in sorted(counts):
        print(f"  {name:<24}{counts[name]}")


if __name__ == "__main__":
    main()
