import pytest

from prunequest.reporting.metrics import wilson_score_interval


def test_wilson_interval_uses_requested_confidence():
    lower, upper = wilson_score_interval(50, 100, confidence=0.80)
    assert (lower, upper) == pytest.approx((0.436442, 0.563558), abs=1e-6)
    lower_95, upper_95 = wilson_score_interval(50, 100)
    assert lower_95 < lower < upper < upper_95


@pytest.mark.parametrize("confidence", [-0.5, 0.0, 1.0, 1.5, float("nan"), float("inf")])
def test_wilson_interval_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        wilson_score_interval(50, 100, confidence=confidence)


def test_wilson_interval_accepts_confidence_immediately_below_one():
    lower, upper = wilson_score_interval(50, 100, confidence=0.9999999999999999)
    assert 0 < lower < 0.5 < upper < 1
