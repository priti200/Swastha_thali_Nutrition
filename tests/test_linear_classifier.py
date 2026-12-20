import numpy as np
import pytest

from thali.matching import LinearEmbeddingClassifier


def test_linear_classifier_returns_label_and_softmax_confidence():
    classifier = LinearEmbeddingClassifier(
        np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        ["rice", "dal"],
    )
    assert classifier.predict(np.array([[1.0, 0.0]], dtype=np.float32))[0][0] == "rice"
    assert classifier.predict(np.array([[1.0, 0.0]], dtype=np.float32))[0][1] > 0.8


def test_linear_classifier_rejects_mismatched_feature_width():
    classifier = LinearEmbeddingClassifier(
        np.ones((2, 3), dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        ["rice", "dal"],
    )
    with pytest.raises(ValueError, match="Feature dimensions"):
        classifier.predict(np.ones((1, 4), dtype=np.float32))


def test_low_confidence_predictions_become_unknown_with_probability_kept():
    weights = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    classifier = LinearEmbeddingClassifier(weights, np.zeros(2, dtype=np.float32), ["rice", "dal"], min_confidence=0.6)
    confident, unsure = classifier.predict(np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32))
    assert confident[0] == "rice"
    assert unsure == ("unknown", pytest.approx(0.5))


def test_min_confidence_must_be_a_probability():
    with pytest.raises(ValueError, match="min_confidence"):
        LinearEmbeddingClassifier(np.ones((2, 3), dtype=np.float32), np.zeros(2, dtype=np.float32),
                                  ["rice", "dal"], min_confidence=1.0)
