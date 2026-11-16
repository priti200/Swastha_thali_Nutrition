"""Cut per-dish crops from ground-truth masks, to build kNN prototypes.

For each plate, each dish region (by its mask) is cropped (background blacked out) and
saved under <out>/<dish-name>/<stamp>_<id>.png, capped at --per-class per dish.

    python make_crops_from_masks.py --wed ../datasets/WED --split train --out data/ds_crops --per-class 25
"""
import argparse
import json
import os
import random
from collections import defaultdict
from itertools import zip_longest

import numpy as np
from PIL import Image

from thali.thali_data import WED


def diverse_order(samples, seed=42):
    """Visit each plate before using a second view of any plate."""
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.plate_id].append(sample)
    rng = random.Random(seed)
    plates = sorted(groups)
    rng.shuffle(plates)
    for views in groups.values():
        rng.shuffle(views)
    return [sample for row in zip_longest(*(groups[p] for p in plates))
            for sample in row if sample is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wed", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/ds_crops")
    ap.add_argument("--per-class", type=int, default=25)
    ap.add_argument("--min-pixels", type=int, default=800)
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--diverse", action="store_true", help="spread crops across plates before adding repeated views")
    ap.add_argument("--exclude-plates", help="JSON list of plate IDs reserved for evaluation")
    args = ap.parse_args()

    ds = WED(args.wed)
    counts = defaultdict(int)
    samples = ds.samples(args.split)
    if args.exclude_plates:
        with open(args.exclude_plates, encoding='utf-8') as handle:
            excluded = set(json.load(handle))
        samples = [s for s in samples if s.plate_id not in excluded]
    if args.diverse:
        samples = diverse_order(samples)
    manifest = []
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
            filename = f"{s.stamp}_{cid}.png"
            Image.fromarray(crop).save(os.path.join(d, filename))
            manifest.append({'file': f'{name}/{filename}', 'plate_id': s.plate_id,
                             'stamp': s.stamp, 'dish': name})
            counts[name] += 1

    total = sum(counts.values())
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'manifest.json'), 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
    print(f"{total} crops across {len(counts)} dishes -> {args.out}")
    for name in sorted(counts):
        print(f"  {name:<24}{counts[name]}")


if __name__ == "__main__":
    main()
