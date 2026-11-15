"""PyTorch dataset for training semantic segmentation on ITD (image + dense mask).

Masks store class ids 0..50 (0 = background/plate/table, 1..50 = dishes). The HuggingFace
SegformerImageProcessor resizes + normalises the image and resizes the mask with nearest
neighbour, returning pixel_values (3,H,W) and labels (H,W) ready for the model.
"""
import glob
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def itd_id2label(root: str) -> dict[int, str]:
    m = json.load(open(os.path.join(root, "index_map.json"), encoding="utf-8"))
    return {int(k): v for k, v in m.items()}


def split_stamps(root: str, split_dir: str, val_frac: float, seed: int = 0):
    stamps = sorted(os.path.basename(p).replace("_leftImg8bit.jpg", "")
                    for p in glob.glob(os.path.join(root, split_dir, "images", "*.jpg")))
    rng = random.Random(seed)
    rng.shuffle(stamps)
    n_val = int(len(stamps) * val_frac)
    return stamps[n_val:], stamps[:n_val]  # train, val


class ITDSegDataset(Dataset):
    def __init__(self, root, stamps, processor, split_dir="train", augment=False):
        self.root = root
        self.stamps = stamps
        self.processor = processor
        self.split_dir = split_dir
        self.augment = augment

    def __len__(self):
        return len(self.stamps)

    def __getitem__(self, i):
        stamp = self.stamps[i]
        img = Image.open(os.path.join(self.root, self.split_dir, "images", f"{stamp}_leftImg8bit.jpg")).convert("RGB")
        mask = Image.open(os.path.join(self.root, self.split_dir, "masks", f"{stamp}_gtFine_labelIds.png"))

        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        enc = self.processor(img, segmentation_maps=mask, return_tensors="pt")
        return {"pixel_values": enc["pixel_values"][0], "labels": enc["labels"][0].long()}
