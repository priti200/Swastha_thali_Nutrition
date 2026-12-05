import pytest

from evaluate_weights import summarize


def test_summarize_reports_error_bias_and_relative_accuracy():
    rows = [{"true": 100.0, "pred": 110.0}, {"true": 50.0, "pred": 25.0}]
    result = summarize(rows)
    assert result["n"] == 2
    assert result["mae_g"] == pytest.approx(17.5)
    assert result["bias_g"] == pytest.approx(-7.5)
    assert result["median_ape"] == pytest.approx(0.3)
    assert result["within_20pct"] == pytest.approx(0.5)


def test_summarize_labels_calorie_units():
    result = summarize([{"true": 500.0, "pred": 450.0}], "kcal")
    assert result["mae_kcal"] == pytest.approx(50.0)
    assert "mae_g" not in result
