"""Stages 3 and 4 - weight estimation and calorie lookup."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import timm

from .segmentation import Segment

from .nutrition import DishTable, NUTRIENTS


class GeometricWeightEstimator:
    name = "geometric_estimate"

    """Placeholder until the learned Weight Estimation Network is trained.

    grams = mask area (cm^2) x typical depth (cm) x density (g/cm^3), using the detected
    plate as the pixel-to-cm reference. The learned network will keep this call signature.
    """

    def __init__(self, dishes: DishTable, plate_diameter_cm: float, fallback_px_per_cm: float):
        self.dishes = dishes
        self.plate_diameter_cm = plate_diameter_cm
        self.fallback_px_per_cm = fallback_px_per_cm

    def px_per_cm(self, plate_box) -> float:
        if plate_box is None:
            return self.fallback_px_per_cm
        x0, y0, x1, y1 = plate_box
        return ((x1 - x0) + (y1 - y0)) / 2 / self.plate_diameter_cm

    def __call__(self, image: Image.Image, segment: Segment, label: str, plate_box) -> float:
        # A nutrition-category alias must not silently replace a dish's geometry.
        row = self.dishes.get(label, resolve_aliases=False) or {"depth_cm": 1.0, "density_g_cm3": 1.0}
        area_cm2 = segment.area / self.px_per_cm(plate_box) ** 2
        return round(float(area_cm2 * (row.get("depth_cm") or 1.0) * (row.get("density_g_cm3") or 1.0)), 1)


class LearnedWeightEstimator:
    """Pipeline wrapper for a trained WeightEstimationNetwork checkpoint.

    Inputs match training (thali/weight_dataset.py): the unmasked crop around the
    mask's bounding box, resized to 224 px, plus the mask's share of the image area.
    The plate box and dish label are not used. Trained on WED (one camera set-up);
    on other cameras the area ratio changes with camera distance.
    """

    name = "learned_resnet18"

    def __init__(self, checkpoint: Path, device: str):
        from torchvision import transforms

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = WeightEstimationNetwork(payload["backbone"], pretrained=False, max_grams=payload["max_grams"])
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.train_plates = payload.get("train_plates", [])
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    @torch.inference_mode()
    def __call__(self, image: Image.Image, segment: Segment, label: str, plate_box) -> float:
        ys, xs = np.nonzero(segment.mask)
        if not len(xs):
            return 0.0
        crop = image.convert("RGB").crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        area = torch.tensor([segment.area / segment.mask.size], dtype=torch.float32, device=self.device)
        return round(float(self.model(tensor, area)[0]), 1)


def build_weight_estimator(dishes: DishTable, cfg: dict, root: Path, device: str):
    """Learned estimator when weight.learned_checkpoint exists, otherwise geometric."""
    cfg = dict(cfg)
    checkpoint = cfg.pop("learned_checkpoint", None)
    if checkpoint and (root / checkpoint).is_file():
        return LearnedWeightEstimator(root / checkpoint, device)
    if checkpoint:
        print(f"Weight checkpoint {checkpoint} not found; using geometric weight estimates.")
    return GeometricWeightEstimator(dishes, **cfg)


class WeightEstimationNetwork(nn.Module):
    """Image-and-mask-area model. It predicts normalized grams and is fitted with MAE loss."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True, max_grams: float = 500.0):
        super().__init__()
        self.max_grams = max_grams
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features + 1, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Softplus(),
        )

    def forward(self, image: torch.Tensor, mask_area_ratio: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        combined = torch.cat([features, mask_area_ratio.unsqueeze(-1)], dim=-1)
        normalized = self.head(combined).squeeze(-1)
        return normalized * self.max_grams
