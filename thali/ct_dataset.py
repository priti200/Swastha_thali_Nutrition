"""Manifest-validated crops and plate-disjoint recognition splits."""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .ct_recognition import crop_transform


def split_crops(source, val_fraction=0.2, seed=42, excluded=()):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    source = Path(source).resolve()
    rows = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("Crop manifest is empty")
    seen = set()
    for row in rows:
        path = (source / row["file"]).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError(f"Invalid or missing crop: {row['file']}")
        if row["file"] in seen or path.parent.name != row["dish"] or not row["plate_id"]:
            raise ValueError("Duplicate crop, incorrect dish folder, or missing plate ID")
        seen.add(row["file"])
    if set(excluded).intersection(row["plate_id"] for row in rows):
        raise ValueError("Crop manifest includes reserved evaluation plates; regenerate crops with exclusions")
    plates = sorted({row["plate_id"] for row in rows})
    if len(plates) < 2:
        raise ValueError("At least two distinct plates are required")
    random.Random(seed).shuffle(plates)
    n_val = min(len(plates) - 1, max(1, round(len(plates) * val_fraction)))
    val_plates = set(plates[:n_val])
    train = [row for row in rows if row["plate_id"] not in val_plates]
    val = [row for row in rows if row["plate_id"] in val_plates]
    labels = sorted({row["dish"] for row in train})
    unseen = {row["dish"] for row in val} - set(labels)
    if unseen:
        raise ValueError(f"Validation classes absent from training: {sorted(unseen)}. Add training plates or change split seed.")
    return train, val, labels


class CropDataset(Dataset):
    def __init__(self, source, rows, labels, training=False):
        self.source, self.rows = Path(source), rows
        self.label_ids = {label: index for index, label in enumerate(labels)}
        self.transform = crop_transform(training)
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.source / row["file"]) as image:
            image = image.convert("RGB")
            first = self.transform(image)
            target = self.label_ids[row["dish"]]
            if self.training:
                return first, self.transform(image), target
            return first, target
