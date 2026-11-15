"""Loaders for the IIIT Hyderabad Indian Thali datasets (ITD + WED).

ITD (segmentation): flat image/mask pairs, 50 dishes + background.
    <root>/train/images/<stamp>_leftImg8bit.jpg
    <root>/train/masks/<stamp>_gtFine_labelIds.png   (pixel value = class id)
    <root>/index_map.json                            {"0":"background","1":...}

WED (weight): Cityscapes-style tree, 41 dishes + background, plus per-dish grams.
    <root>/<split>/<DD-mon>/gtFine/default/<setN>/<stamp>_gtFine_labelIds.png
    <root>/<split>/<DD-mon>/imgsFine/leftImg8bit/default/<setN>/<stamp>_leftImg8bit.jpg
    <root>/all_food_data.json   {"YYYYMMDD": {"SetN": [{"food_item","weight"}, ...]}}
    <root>/index_map.json       class-id -> dish name

Every sample links by the filename stamp (date+time); WED weights link by date + SetN.
These loaders use only PIL + numpy so you can inspect the data before installing torch.
"""
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


def load_index_map(path) -> dict[int, str]:
    return {int(k): v for k, v in json.load(open(path, encoding="utf-8")).items()}


@dataclass
class ThaliSample:
    image_path: str
    mask_path: str
    stamp: str
    # weights[class_id] = grams, only for WED (empty for ITD)
    weights: dict[int, float] = field(default_factory=dict)
    plate_id: str = ""  # e.g. "20250512/Set25" for WED

    def image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    def mask(self) -> np.ndarray:
        return np.array(Image.open(self.mask_path))

    def class_ids(self, min_pixels: int = 50) -> list[int]:
        """Dish class ids present in the mask (excluding background 0), by area."""
        ids, counts = np.unique(self.mask(), return_counts=True)
        return [int(i) for i, c in sorted(zip(ids, counts), key=lambda t: -t[1])
                if i != 0 and c >= min_pixels]


class ITD:
    """Indian Thali Dataset - segmentation (image + mask)."""

    def __init__(self, root: str):
        self.root = root
        self.index_map = load_index_map(os.path.join(root, "index_map.json"))

    def samples(self, split: str = "train") -> list[ThaliSample]:
        out = []
        for img in sorted(glob.glob(os.path.join(self.root, split, "images", "*.jpg"))):
            stamp = os.path.basename(img).replace("_leftImg8bit.jpg", "")
            mask = os.path.join(self.root, split, "masks", f"{stamp}_gtFine_labelIds.png")
            if os.path.exists(mask):
                out.append(ThaliSample(img, mask, stamp))
        return out


class WED:
    """Weight Estimation Dataset - image + mask + per-dish grams."""

    def __init__(self, root: str):
        self.root = root
        self.index_map = load_index_map(os.path.join(root, "index_map.json"))
        self.name_to_id = {v: k for k, v in self.index_map.items()}
        self.weights = json.load(open(os.path.join(root, "all_food_data.json"), encoding="utf-8"))

    def _weights_for(self, date: str, setn: str) -> dict[int, float]:
        key = "Set" + setn[3:]  # "set25" -> "Set25"
        out = {}
        for item in self.weights.get(date, {}).get(key, []):
            cid = self.name_to_id.get(item["food_item"])
            if cid is not None:
                out[int(cid)] = out.get(int(cid), 0.0) + float(item["weight"])
        return out

    def samples(self, split: str = "test") -> list[ThaliSample]:
        out = []
        pattern = os.path.join(self.root, split, "**", "*_gtFine_labelIds.png")
        for mask in sorted(glob.glob(pattern, recursive=True)):
            mask = mask.replace("\\", "/")
            stamp = os.path.basename(mask).split("_gtFine")[0]
            date = stamp[:8]
            setn = mask.split("/default/")[1].split("/")[0]
            img = (mask.replace("/gtFine/default/", "/imgsFine/leftImg8bit/default/")
                       .replace("_gtFine_labelIds.png", "_leftImg8bit.jpg"))
            if os.path.exists(img):
                out.append(ThaliSample(img, mask, stamp,
                                       weights=self._weights_for(date, setn),
                                       plate_id=f"{date}/Set{setn[3:]}"))
        return out
