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


def test_touching_regions_with_same_label_are_grouped():
    from thali.postprocessing import fragment_groups
    masks = np.zeros((4, 20, 60), dtype=bool)
    masks[0, :, 0:10] = True      # salad piece
    masks[1, :, 12:20] = True     # salad piece 2 px away -> same dish
    masks[2, :, 21:30] = True     # touching, but a different dish
    masks[3, :, 50:60] = True     # salad far away -> separate bowl
    assert fragment_groups(masks, ["salad", "salad", "dal", "salad"], gap_px=5) == [[0, 1], [2], [3]]


def test_unknown_regions_are_never_grouped():
    from thali.postprocessing import fragment_groups
    masks = np.zeros((2, 10, 20), dtype=bool)
    masks[0, :, :10] = True
    masks[1, :, 10:] = True
    assert fragment_groups(masks, ["unknown", "unknown"]) == [[0], [1]]
