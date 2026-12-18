"""Prepare the Amrita mess photos for labelling.

Steps:
  1. Read phone photos (hidden files such as Android ".trashed-*" copies are skipped),
     apply the EXIF rotation, and resize to WED's resolution (long side 1365 px).
  2. Group photos into trays (capture gap <= --tray-gap s) and meal sessions
     (gap <= --session-gap s). Sessions are the unit for train/test splits, because
     trays from one meal look alike.
  3. Run the current pipeline to pre-draw food regions and suggest a dish name.
  4. Write data/amrita/regions.csv (one row per region per photo) and a numbered
     overlay per photo. Label the reference view of each tray; propagate_amrita_labels.py
     then copies those labels to the tray's other views.

Example:
    python prepare_amrita.py --src ../Amrita_Dataset --out data/amrita
"""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from thali.pipeline import ThaliPipeline, load_config

LONG_SIDE = 1365  # WED image resolution
EXIF_IFD, DATETIME_ORIGINAL, DATETIME = 0x8769, 36867, 306


def capture_time(path: Path) -> dt.datetime:
    exif = Image.open(path).getexif()
    stamp = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    if not stamp:
        raise ValueError(f"No capture time in EXIF: {path.name}")
    return dt.datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S")


def group(photos, gap_seconds):
    ids, current, previous = [], -1, None
    for when, _ in photos:
        if previous is None or (when - previous).total_seconds() > gap_seconds:
            current += 1
        ids.append(current)
        previous = when
    return ids


def load_photo(path: Path) -> Image.Image:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = LONG_SIDE / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image


def draw_regions(image, segments, items):
    rng = np.random.default_rng(0)
    canvas = np.array(image).astype(np.float32)
    for seg in segments:
        canvas[seg.mask] = 0.55 * canvas[seg.mask] + 0.45 * rng.integers(60, 255, 3)
    out = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=max(18, out.width // 40))
    except TypeError:
        font = ImageFont.load_default()
    for index, (seg, item) in enumerate(zip(segments, items)):
        ys, xs = np.where(seg.mask)
        x, y = float(xs.mean()), float(ys.mean())
        draw.text((x, y), f"{index}: {item['dish']}", fill=(255, 255, 0), font=font,
                  anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../Amrita_Dataset")
    ap.add_argument("--out", default="data/amrita")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tray-gap", type=float, default=20)
    ap.add_argument("--session-gap", type=float, default=300)
    args = ap.parse_args()

    files = [p for p in sorted(Path(args.src).iterdir())
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith(".")]
    photos = sorted((capture_time(p), p) for p in files)
    trays, sessions = group(photos, args.tray_gap), group(photos, args.session_gap)

    out = Path(args.out)
    for folder in ("images", "masks", "overlays"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    pipe = ThaliPipeline(*load_config(args.config))

    manifest, rows = [], []
    for index, ((when, path), tray, session) in enumerate(zip(photos, trays, sessions), 1):
        stem = path.stem
        image = load_photo(path)
        image.save(out / "images" / f"{stem}.jpg", quality=95)
        result = pipe.run(image)
        segments, items = result["segments"], result["items"]
        masks = (np.stack([s.mask for s in segments]) if segments
                 else np.zeros((0, image.height, image.width), dtype=bool))
        np.savez_compressed(out / "masks" / f"{stem}.npz", masks=masks,
                            embeddings=result["embeddings"])
        draw_regions(image, segments, items).save(out / "overlays" / f"{stem}.jpg", quality=85)
        manifest.append({"image": stem, "source": path.name, "captured": when.isoformat(),
                         "tray_id": f"T{tray:02d}", "session_id": f"S{session:02d}",
                         "regions": len(segments), "plate_found": result["plate_box"] is not None})
        for region, (seg, item) in enumerate(zip(segments, items)):
            rows.append({"image": stem, "tray_id": f"T{tray:02d}", "session_id": f"S{session:02d}",
                         "region": region, "area_px": seg.area,
                         "suggested_dish": item["dish"], "confidence": item["confidence"],
                         "label": ""})
        print(f"{index}/{len(photos)} {stem}: {len(segments)} regions", flush=True)

    # Reference view per tray: the photo with the most regions (ties: earliest).
    by_tray = {}
    for record in manifest:
        best = by_tray.get(record["tray_id"])
        if best is None or record["regions"] > best["regions"]:
            by_tray[record["tray_id"]] = record
    for record in manifest:
        record["reference"] = by_tray[record["tray_id"]]["image"] == record["image"]
        record["likely_not_food"] = record["regions"] == 0 or not record["plate_found"]
    references = {r["image"] for r in manifest if r["reference"]}
    for row in rows:
        row["reference_view"] = "yes" if row["image"] in references else ""

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    fields = ["image", "tray_id", "session_id", "reference_view", "region", "area_px",
              "suggested_dish", "confidence", "label"]
    with open(out / "regions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(photos)} photos, {len(by_tray)} trays, {len(set(sessions))} sessions, "
          f"{len(rows)} regions; {sum(r['likely_not_food'] for r in manifest)} photos flagged as likely not food")


if __name__ == "__main__":
    main()
