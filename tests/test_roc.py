import numpy as np
import pytest

from bayesian_dialysis_risk.ppc import compute_roc_pr_auc


def test_compute_roc_pr_auc_basic():
    """compute_roc_pr_auc should return valid ROC-AUC, PR-AUC, and curve arrays."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.35, 0.8])

    roc_auc, pr_auc, fpr, tpr, precision, recall = compute_roc_pr_auc(
        y_true, y_prob
    )

    assert isinstance(roc_auc, float)
    assert isinstance(pr_auc, float)

    assert 0.0 <= roc_auc <= 1.0
    assert 0.0 <= pr_auc <= 1.0

    assert isinstance(fpr, np.ndarray)
    assert isinstance(tpr, np.ndarray)
    assert isinstance(precision, np.ndarray)
    assert isinstance(recall, np.ndarray)

    assert len(fpr) == len(tpr)
    assert len(precision) == len(recall)


def test_compute_roc_pr_auc_expected_values():
    """compute_roc_pr_auc should match known values for a simple example."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.35, 0.8])

    roc_auc, pr_auc, *_ = compute_roc_pr_auc(y_true, y_prob)

    assert roc_auc == pytest.approx(0.75)
    assert pr_auc == pytest.approx(0.8333333333)


def test_compute_roc_pr_auc_perfect_prediction():
    """Perfect predictions should produce ROC-AUC and PR-AUC of 1.0."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.01, 0.2, 0.8, 0.99])

    roc_auc, pr_auc, *_ = compute_roc_pr_auc(y_true, y_prob)

    assert roc_auc == pytest.approx(1.0)
    assert pr_auc == pytest.approx(1.0)


def test_compute_roc_pr_auc_raises_for_length_mismatch():
    """Function should raise ValueError when y_true and y_prob lengths differ."""
    y_true = np.array([0, 1, 1])
    y_prob = np.array([0.1, 0.8])

    with pytest.raises(ValueError, match="same length"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_nan_probability():
    """Function should raise ValueError when y_prob contains NaN."""
    y_true = np.array([0, 1, 1])
    y_prob = np.array([0.1, np.nan, 0.8])

    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_infinite_probability():
    """Function should raise ValueError when y_prob contains infinite values."""
    y_true = np.array([0, 1, 1])
    y_prob = np.array([0.1, np.inf, 0.8])

    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_probability_below_zero():
    """Function should raise ValueError when y_prob contains values below 0."""
    y_true = np.array([0, 1, 1])
    y_prob = np.array([0.1, -0.2, 0.8])

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_probability_above_one():
    """Function should raise ValueError when y_prob contains values above 1."""
    y_true = np.array([0, 1, 1])
    y_prob = np.array([0.1, 1.2, 0.8])

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_single_class_labels():
    """ROC-AUC and PR-AUC require both positive and negative labels."""
    y_true = np.array([1, 1, 1])
    y_prob = np.array([0.7, 0.8, 0.9])

    with pytest.raises(ValueError, match="both positive and negative labels"):
        compute_roc_pr_auc(y_true, y_prob)


def test_compute_roc_pr_auc_raises_for_non_binary_labels():
    """Function should raise ValueError when y_true contains labels other than 0/1."""
    y_true = np.array([0, 1, 2])
    y_prob = np.array([0.1, 0.8, 0.9])

    with pytest.raises(ValueError, match="0/1 labels"):
        compute_roc_pr_auc(y_true, y_prob)