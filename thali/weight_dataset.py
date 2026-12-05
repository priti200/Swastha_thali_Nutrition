"""PyTorch crop dataset for training dish weight estimation on WED."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .thali_data import WED


class WEDWeightDataset(Dataset):
    def __init__(self, wed_root: str, plates: list[str] | None = None,
                 img_size: int = 224, max_grams: float = 500.0):
        wed = WED(wed_root)
        plate_set = set(plates) if plates is not None else None
        self.max_grams = max_grams
        self.items = []

        for sample in wed.samples("train"):
            if plate_set is not None and sample.plate_id not in plate_set:
                continue
            mask = sample.mask()
            image = sample.image()
            image_area = max(mask.shape[0] * mask.shape[1], 1)
            for class_id, grams in sample.weights.items():
                region = mask == class_id
                if not region.any():
                    continue
                ys, xs = np.where(region)
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                # Resize now: thousands of full-resolution crops would not fit in memory.
                crop = image.crop((int(x0), int(y0), int(x1), int(y1))).resize((img_size, img_size))
                self.items.append((crop, float(region.sum()) / image_area, float(grams)))

        if not self.items:
            raise ValueError("No labelled weight crops found. Verify the WED train split and weight JSON.")

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        crop, area_ratio, grams = self.items[index]
        return {
            "image": self.transform(crop),
            "mask_area_ratio": torch.tensor(area_ratio, dtype=torch.float32),
            "grams": torch.tensor(grams / self.max_grams, dtype=torch.float32),
        }
