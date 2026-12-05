"""Shared preprocessing and checkpoint-backed colour/texture recognition."""
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from .ct_vit import ColourTextureViT


def crop_transform(training=False):
    # Keep [0, 1] RGB: ColourTextureViT computes HSV/Gabor before normalisation.
    operations = [transforms.Resize((224, 224))]
    if training:
        operations += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    return transforms.Compose([*operations, transforms.ToTensor()])


class ColourTextureEncoder:
    def __init__(self, checkpoint, device):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise ValueError(f"Colour/texture checkpoint not found: {checkpoint}. Run train_ct_vit.py first.")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported colour/texture checkpoint format")
        self.labels = payload["labels"]
        if not self.labels or len(set(self.labels)) != len(self.labels):
            raise ValueError("Checkpoint must contain unique dish labels")
        self.device = device
        self.model = ColourTextureViT(num_classes=len(self.labels), pretrained=False,
                                      **payload["model_config"])
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(device).eval()
        self.transform = crop_transform()

    @torch.inference_mode()
    def encode_and_predict(self, images, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        features, predictions = [], []
        for start in range(0, len(images), batch_size):
            batch = torch.stack([self.transform(image.convert("RGB"))
                                 for image in images[start:start + batch_size]]).to(self.device)
            embedding, logits = self.model(batch)
            scores, indices = logits.softmax(-1).max(-1)
            features.append(embedding.float().cpu().numpy())
            predictions.extend((self.labels[i], score) for i, score in
                               zip(indices.cpu().tolist(), scores.cpu().tolist()))
        empty = np.empty((0, self.model.proj.out_features), dtype=np.float32)
        return (np.concatenate(features) if features else empty), predictions

    def __call__(self, images, batch_size=16):
        return self.encode_and_predict(images, batch_size)[0]
