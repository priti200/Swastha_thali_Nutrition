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
