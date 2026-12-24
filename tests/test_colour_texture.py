import numpy as np
from PIL import Image

from colour_texture import NAMES, SIZE, region_features
from colour_texture.experiment import Combiner
from colour_texture.features import crop_features, lbp_histogram

IDX = {n: i for i, n in enumerate(NAMES)}


def patch(colour, size=80, noise=0.0, seed=0):
    rgb = np.full((size, size, 3), colour, dtype=np.float32)
    if noise:
        rgb += np.random.default_rng(seed).normal(0, noise, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def full(size=80):
    return np.ones((size, size), dtype=bool)


def test_vector_length_matches_names():
    assert len(region_features(patch((200, 120, 40)), full())) == SIZE == len(NAMES)


def test_colour_separates_red_from_yellow_and_white():
    red = region_features(patch((170, 40, 30)), full())
    yellow = region_features(patch((220, 190, 60)), full())
    white = region_features(patch((245, 245, 240)), full())
    assert red[IDX["lab_mean_a"]] > yellow[IDX["lab_mean_a"]] + 20
    assert yellow[IDX["lab_mean_b"]] > red[IDX["lab_mean_b"]]
    assert white[IDX["white_share"]] == 1.0 and red[IDX["white_share"]] == 0.0


def test_texture_separates_smooth_from_grainy():
    smooth = region_features(patch((150, 100, 50)), full())
    grainy = region_features(patch((150, 100, 50), noise=40), full())
    assert grainy[IDX["grad_mean"]] > smooth[IDX["grad_mean"]] + 5
    assert grainy[IDX["local_std_mean"]] > smooth[IDX["local_std_mean"]]


def test_only_masked_pixels_count():
    rgb = patch((240, 240, 240))
    rgb[:, :40] = (170, 40, 30)
    mask = np.zeros((80, 80), bool)
    mask[:, :40] = True
    assert np.allclose(region_features(rgb, mask), region_features(patch((170, 40, 30), 80)[:, :40], full()[:, :40]), atol=0.5)


def test_tiny_region_gives_zeros():
    mask = np.zeros((80, 80), bool)
    mask[0, :5] = True
    assert not region_features(patch((150, 100, 50)), mask).any()


def test_lbp_histogram_sums_to_one():
    gray = np.random.default_rng(1).random((40, 40)).astype(np.float32)
    hist = lbp_histogram(gray, np.ones((40, 40), bool), 1)
    assert np.isclose(hist.sum(), 1.0) and len(hist) == 10


def test_crop_with_black_background(tmp_path):
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[10:50, 10:50] = (200, 120, 40)
    Image.fromarray(rgb).save(tmp_path / "crop.png")
    mask = rgb.max(axis=2) > 0
    assert np.allclose(crop_features(tmp_path / "crop.png"), region_features(rgb, mask))


def test_combiner_uses_training_statistics_only():
    rng = np.random.default_rng(2)
    dino, ct = rng.normal(0, 0.1, (50, 4)), rng.normal(10, 3, (50, 2))
    join = Combiner(dino, ct, alpha=1.0)
    out = join(dino, ct)
    assert out.shape == (50, 6)
    assert np.allclose(out[:, 4:].std(axis=0), dino.std(axis=0).mean(), rtol=1e-3)
    assert np.allclose(join(None, ct), out[:, 4:])
