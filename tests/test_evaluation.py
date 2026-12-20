import numpy as np
import pytest

from evaluate_pipeline import match_count, score_image
from thali.segmentation import Segment


def test_assignment_maximizes_number_of_valid_matches():
    # Greedily taking the .9 match would incorrectly leave only one match.
    ious = np.array([[.9, .6], [.6, .1]])
    assert match_count(ious, np.ones_like(ious, dtype=bool), .5) == 2


def test_duplicate_predictions_and_wrong_labels_cannot_inflate_recall():
    mask = np.ones((32, 64), dtype=np.uint8)
    mask[:, 32:] = 2
    rice, dal = mask == 1, mask == 2
    result = {
        'segments': [Segment(np.array([0, 0, 32, 32]), rice, .9, 'food'),
                     Segment(np.array([0, 0, 32, 32]), rice, .8, 'food'),
                     Segment(np.array([32, 0, 64, 32]), dal, .9, 'food')],
        'items': [{'dish': 'rice'}, {'dish': 'rice'}, {'dish': 'wrong'}],
    }
    assert score_image(result, mask, {1: 'rice', 2: 'dal'}) == {
        'predicted': 3, 'actual': 2, 'correct': 1, 'localized': 2,
    }


def test_no_predictions_still_counts_missed_dishes():
    mask = np.ones((32, 32), dtype=np.uint8)
    assert score_image({'segments': [], 'items': []}, mask, {1: 'rice'}) == {
        'predicted': 0, 'actual': 1, 'correct': 0, 'localized': 0,
    }


def test_localization_requires_threshold_even_with_correct_name():
    assert match_count(np.array([[.49]]), np.array([[True]]), .5) == 0
    assert match_count(np.array([[.5]]), np.array([[True]]), .5) == 1


def test_background_and_tiny_annotations_are_excluded():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:2, :2] = 1
    assert score_image({'segments': [], 'items': []}, mask, {1: 'rice'})['actual'] == 0


def test_unknown_regions_are_abstentions_not_predictions():
    mask = np.ones((32, 64), dtype=np.uint8)
    mask[:, 32:] = 2
    rice, dal = mask == 1, mask == 2
    result = {
        'segments': [Segment(np.array([0, 0, 32, 32]), rice, .9, 'food'),
                     Segment(np.array([32, 0, 64, 32]), dal, .9, 'food')],
        'items': [{'dish': 'rice'}, {'dish': 'unknown'}],
    }
    # The rejected dal is missed but not a false positive; it is still localized.
    assert score_image(result, mask, {1: 'rice', 2: 'dal'}) == {
        'predicted': 1, 'actual': 2, 'correct': 1, 'localized': 2,
    }
