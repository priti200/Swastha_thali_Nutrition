import pytest
import torch

from thali.estimation import WeightEstimationNetwork
from thali.weight_dataset import WEDWeightDataset


def test_missing_wed_root_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        WEDWeightDataset(str(tmp_path / "WED"))


def test_weight_network_returns_positive_gram_predictions():
    model = WeightEstimationNetwork(pretrained=False)
    image = torch.rand(2, 3, 224, 224)
    area = torch.tensor([0.05, 0.15])
    grams = model(image, area)
    assert grams.shape == (2,)
    assert torch.isfinite(grams).all()
    assert (grams >= 0).all()


def _segment():
    import numpy as np
    from thali.segmentation import Segment
    mask = np.zeros((64, 96), dtype=bool)
    mask[10:40, 20:70] = True
    return Segment(np.array([20, 10, 70, 40]), mask, 0.9, "food")


def test_learned_estimator_loads_checkpoint_and_returns_grams(tmp_path):
    from PIL import Image
    from thali.estimation import LearnedWeightEstimator, build_weight_estimator

    model = WeightEstimationNetwork(pretrained=False)
    torch.save({"state_dict": model.state_dict(), "backbone": "resnet18", "max_grams": 500.0,
                "train_plates": ["p1"]}, tmp_path / "best.pt")
    estimator = build_weight_estimator(None, {"plate_diameter_cm": 28.0, "fallback_px_per_cm": 20.0,
                                              "learned_checkpoint": "best.pt"}, tmp_path, "cpu")
    assert isinstance(estimator, LearnedWeightEstimator) and estimator.name == "learned_resnet18"
    grams = estimator(Image.new("RGB", (96, 64), "orange"), _segment(), "rice", None)
    assert isinstance(grams, float) and grams >= 0


def test_missing_weight_checkpoint_falls_back_to_geometric(tmp_path):
    from thali.estimation import GeometricWeightEstimator, build_weight_estimator

    estimator = build_weight_estimator(None, {"plate_diameter_cm": 28.0, "fallback_px_per_cm": 20.0,
                                              "learned_checkpoint": "missing.pt"}, tmp_path, "cpu")
    assert isinstance(estimator, GeometricWeightEstimator) and estimator.name == "geometric_estimate"
