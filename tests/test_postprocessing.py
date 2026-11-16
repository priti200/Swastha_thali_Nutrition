import numpy as np
import pytest

from thali.postprocessing import mask_nms_indices


def test_duplicate_masks_keep_highest_detector_score():
    masks = np.zeros((3, 10, 20), dtype=bool)
    masks[0, :, :10] = True
    masks[1] = masks[0]
    masks[2, :, 10:] = True
    assert mask_nms_indices(masks, [.4, .9, .7], .5).tolist() == [1, 2]


def test_different_food_regions_are_kept_and_empty_mask_is_removed():
    masks = np.zeros((3, 10, 20), dtype=bool)
    masks[0, :, :10] = True
    masks[1, :, 10:] = True
    assert mask_nms_indices(masks, [.9, .8, 1.], .5).tolist() == [0, 1]


def test_disabled_mask_nms_preserves_original_order():
    masks = np.ones((2, 4, 4), dtype=bool)
    assert mask_nms_indices(masks, [.1, .9]).tolist() == [0, 1]


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        mask_nms_indices(np.ones((1, 2, 2), dtype=bool), [.9], 0)
