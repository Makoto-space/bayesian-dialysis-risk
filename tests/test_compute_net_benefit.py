# tests/test_compute_net_benefit.py

import numpy as np
import pytest

from bayesian_dialysis_risk.ppc import compute_net_benefit


def test_compute_net_benefit_basic_case():
    """compute_net_benefit should match the manual net benefit calculation."""
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.8, 0.4, 0.1])
    threshold = 0.5

    # Predicted positive: index 0 and 1
    # TP = 1, FP = 1, n = 4
    # odds = 0.5 / (1 - 0.5) = 1
    # net benefit = 1/4 - (1/4) * 1 = 0
    result = compute_net_benefit(y_true, y_prob, threshold)

    assert result == pytest.approx(0.0)


def test_compute_net_benefit_with_nonzero_positive_value():
    """compute_net_benefit should return positive net benefit.
    This applies when TP outweighs FP penalty."""
    y_true = np.array([1, 0, 1, 0, 1])
    y_prob = np.array([0.9, 0.2, 0.8, 0.1, 0.7])
    threshold = 0.5

    # Predicted positive: indices 0, 2, 4
    # TP = 3, FP = 0, n = 5
    # net benefit = 3/5 = 0.6
    result = compute_net_benefit(y_true, y_prob, threshold)

    assert result == pytest.approx(0.6)


def test_compute_net_benefit_threshold_inclusive_for_predictions():
    """Predicted positive should include probabilities equal to the threshold."""
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.5, 0.5, 0.4, 0.1])
    threshold = 0.5

    # Predicted positive: indices 0 and 1 because prob >= threshold
    # TP = 1, FP = 1, n = 4, odds = 1
    # net benefit = 1/4 - 1/4 = 0
    result = compute_net_benefit(y_true, y_prob, threshold)

    assert result == pytest.approx(0.0)


def test_compute_net_benefit_with_high_threshold():
    """compute_net_benefit should use threshold odds correctly."""
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.1])
    threshold = 0.75

    # Predicted positive: indices 0 and 1
    # TP = 1, FP = 1, n = 4
    # odds = 0.75 / 0.25 = 3
    # net benefit = 1/4 - (1/4) * 3 = -0.5
    result = compute_net_benefit(y_true, y_prob, threshold)

    assert result == pytest.approx(-0.5)


def test_compute_net_benefit_returns_zero_when_no_positive_predictions():
    """Net benefit should be zero when there are no predicted positives."""
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4])
    threshold = 0.8

    result = compute_net_benefit(y_true, y_prob, threshold)

    assert result == pytest.approx(0.0)


def test_compute_net_benefit_raises_for_length_mismatch():
    """y_true and y_prob must have the same length."""
    y_true = np.array([1, 0, 1])
    y_prob = np.array([0.9, 0.1])

    with pytest.raises(ValueError, match="same length"):
        compute_net_benefit(y_true, y_prob, threshold=0.5)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.1])
def test_compute_net_benefit_raises_for_invalid_threshold(threshold):
    """threshold must be strictly between 0 and 1."""
    y_true = np.array([1, 0, 1])
    y_prob = np.array([0.9, 0.1, 0.8])

    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        compute_net_benefit(y_true, y_prob, threshold=threshold)


def test_compute_net_benefit_raises_for_non_binary_labels():
    """y_true must contain binary labels only."""
    y_true = np.array([0, 1, 2])
    y_prob = np.array([0.1, 0.8, 0.9])

    with pytest.raises(ValueError):
        compute_net_benefit(y_true, y_prob, threshold=0.5)
