"""Build kNN prototypes from labelled dish crops.

Folder layout (one folder per dish; names must match data/dish_table.csv):
    data/prototypes/roti/*.png
    data/prototypes/dal/*.png
    ...
Tip: run `run_pipeline.py --save-crops`, then sort outputs/crops/ into these folders, so the
prototypes look exactly like what the pipeline feeds the encoder.
"""
import argparse
import json
from pathlib import Path

from PIL import Image
import numpy as np

from thali.matching import FeatureEncoder, PrototypeKNN
from thali.pipeline import load_config, resolve_device

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--src", default="data/prototypes")
    ap.add_argument("--out", help="override the configured prototype output path")
    args = ap.parse_args()

    cfg, root = load_config(args.config)
    paths, labels = [], []
    for dish_dir in sorted(p for p in Path(args.src).iterdir() if p.is_dir()):
        files = [f for f in sorted(dish_dir.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
        paths += files
        labels += [dish_dir.name] * len(files)
        print(f"{dish_dir.name:<12}{len(files):>4} images")
    if not paths:
        raise SystemExit(f"No images found under {args.src}/<dish>/ - see the docstring for the layout.")

    manifest_path = Path(args.src) / 'manifest.json'
    provenance = None
    if manifest_path.is_file():
        rows = json.loads(manifest_path.read_text(encoding='utf-8'))
        mapping = {r['file']: r for r in rows}
        keys = [p.relative_to(args.src).as_posix() for p in paths]
        if any(key not in mapping for key in keys):
            raise ValueError('Crop folder contains files missing from its provenance manifest; use a fresh output folder')
        provenance = {
            'encoder': cfg['classifier']['encoder'],
            'plate_ids': sorted({mapping[key]['plate_id'] for key in keys}),
            'crops': [mapping[key] for key in keys],
        }
    out = Path(args.out) if args.out else root / cfg["classifier"]["prototypes"]
    if provenance is None and out.with_suffix('.manifest.json').exists():
        raise ValueError('Cannot overwrite a documented prototype bank with undocumented crops; choose a new --out path')

    encoder = FeatureEncoder(cfg["classifier"]["encoder"], resolve_device(cfg["device"]))
    features = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start:start + 16]:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        features.append(encoder(images))
    out.parent.mkdir(parents=True, exist_ok=True)
    PrototypeKNN(np.concatenate(features), labels).save(out)
    if provenance is not None:
        out.with_suffix('.manifest.json').write_text(json.dumps(provenance, indent=2))
    print(f"Saved {len(paths)} prototypes to {out}")


if __name__ == "__main__":
    main()
