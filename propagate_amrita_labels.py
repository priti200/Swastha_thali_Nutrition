"""Copy reference-view labels to the other photos of the same tray.

Read data/amrita/regions.csv after filling the "label" column for the reference view
of each tray (use "skip" for a region that is not food or is badly drawn). Every
other unlabelled region in the tray receives the label of its most similar labelled
region (cosine similarity of DINOv2 embeddings), when that similarity reaches
--min-similarity. Labels you typed yourself are always kept.

Writes data/amrita/labels.csv and review overlays under data/amrita/review/.

Example:
    python propagate_amrita_labels.py --data data/amrita
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SKIP = "skip"


def normalise(label: str) -> str:
    return "-".join(label.strip().casefold().split())


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def propagate(rows, embeddings, min_similarity):
    """rows: dicts with image, tray_id, region, label. embeddings: image -> (n, d) array."""
    out = []
    for tray in sorted({r["tray_id"] for r in rows}):
        tray_rows = [r for r in rows if r["tray_id"] == tray]
        labelled = [r for r in tray_rows if normalise(r["label"])]
        if labelled:
            reference = unit(np.stack([embeddings[r["image"]][int(r["region"])] for r in labelled]))
        for r in tray_rows:
            manual = normalise(r["label"])
            if manual:
                out.append({**r, "label": manual, "label_source": "manual", "similarity": ""})
                continue
            if not labelled:
                out.append({**r, "label": "", "label_source": "unlabelled tray", "similarity": ""})
                continue
            similarity = reference @ unit(embeddings[r["image"]][int(r["region"])][None])[0]
            best = int(similarity.argmax())
            accepted = similarity[best] >= min_similarity
            out.append({**r, "label": normalise(labelled[best]["label"]) if accepted else "",
                        "label_source": "propagated" if accepted else "needs review",
                        "similarity": round(float(similarity[best]), 3)})
    return out


def draw_review(image_path, masks, rows, target):
    image = Image.open(image_path).convert("RGB")
    canvas = np.array(image).astype(np.float32)
    colours = {"manual": (60, 220, 60), "propagated": (60, 160, 255), "needs review": (255, 60, 60)}
    for row in rows:
        mask = masks[int(row["region"])]
        colour = np.array(colours.get(row["label_source"], (128, 128, 128)))
        canvas[mask] = 0.6 * canvas[mask] + 0.4 * colour
    out = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=max(18, out.width // 40))
    except TypeError:
        font = ImageFont.load_default()
    for row in rows:
        ys, xs = np.where(masks[int(row["region"])])
        text = f"{row['region']}: {row['label'] or '?'}"
        draw.text((float(xs.mean()), float(ys.mean())), text, fill=(255, 255, 0), font=font,
                  anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    out.save(target, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/amrita")
    ap.add_argument("--min-similarity", type=float, default=0.75)
    args = ap.parse_args()
    data = Path(args.data)

    with open(data / "regions.csv", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    # Labels typed in the short reference sheet take precedence over regions.csv.
    sheet = data / "reference_labels.csv"
    if sheet.is_file():
        with open(sheet, newline="", encoding="utf-8-sig") as handle:
            typed = {(r["image"], r["region"]): r["label"] for r in csv.DictReader(handle) if r["label"].strip()}
        for r in rows:
            r["label"] = typed.get((r["image"], r["region"]), r["label"])
    images = sorted({r["image"] for r in rows})
    archives = {i: np.load(data / "masks" / f"{i}.npz") for i in images}
    embeddings = {i: archives[i]["embeddings"] for i in images}

    result = propagate(rows, embeddings, args.min_similarity)
    fields = list(rows[0].keys()) + ["label_source", "similarity"]
    with open(data / "labels.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)

    (data / "review").mkdir(exist_ok=True)
    for image in images:
        draw_review(data / "images" / f"{image}.jpg", archives[image]["masks"],
                    [r for r in result if r["image"] == image], data / "review" / f"{image}.jpg")

    counts = {}
    for r in result:
        counts[r["label_source"]] = counts.get(r["label_source"], 0) + 1
    food = [r for r in result if r["label"] and r["label"] != SKIP]
    print(f"{len(result)} regions: {counts}")
    print(f"{len(food)} food regions across {len({r['label'] for r in food})} dishes; "
          f"review overlays in {data / 'review'} (green manual, blue propagated, red needs review)")


if __name__ == "__main__":
    main()
