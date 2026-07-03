# tests/test_plot_calibration.py

import numpy as np
import pytest
import matplotlib.pyplot as plt

from bayesian_dialysis_risk.ppc import plot_calibration


def test_plot_calibration_returns_figure_for_point_predictions():
    """plot_calibration should return a matplotlib Figure for point predictions."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.9])

    fig = plot_calibration(y_true, y_prob, n_bins=3)

    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 1

    ax = fig.axes[0]
    assert ax.get_xlabel() == "Mean predicted probability"
    assert ax.get_ylabel() == "Observed event fraction"
    assert ax.get_title() == "Calibration plot"

    plt.close(fig)


def test_plot_calibration_uses_custom_title():
    """plot_calibration should apply the provided title."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.6, 0.9])

    fig = plot_calibration(y_true, y_prob, n_bins=2, title="Custom calibration")

    assert fig.axes[0].get_title() == "Custom calibration"

    plt.close(fig)


def test_plot_calibration_raises_for_length_mismatch():
    """plot_calibration should raise ValueError when lengths differ.
    y_true and y_prob must have the same length."""
    y_true = np.array([0, 1, 0])
    y_prob = np.array([0.2, 0.8])

    with pytest.raises(ValueError, match="same length"):
        plot_calibration(y_true, y_prob)


def test_plot_calibration_raises_for_too_few_bins():
    """plot_calibration should raise ValueError when n_bins is less than 2."""
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])

    with pytest.raises(ValueError, match="n_bins must be at least 2"):
        plot_calibration(y_true, y_prob, n_bins=1)


def test_plot_calibration_raises_for_non_binary_labels():
    """plot_calibration should raise ValueError for labels other than 0 and 1."""
    y_true = np.array([0, 1, 2, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])

    with pytest.raises(ValueError):
        plot_calibration(y_true, y_prob)


def test_plot_calibration_with_p_delegates_to_bayesian_plot(monkeypatch):
    """When p is provided, plot_calibration should delegate to the Bayesian helper."""
    import bayesian_dialysis_risk.ppc as ppc

    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])
    p = np.array(
        [
            [0.1, 0.7, 0.2, 0.8],
            [0.2, 0.9, 0.1, 0.7],
        ]
    )

    expected_fig, _ = plt.subplots()

    called = {}

    def fake_plot_calibration_bayesian(
        y_true,
        p,
        p_mean,
        n_bins,
        hdi_prob,
        n_curve_samples,
        title,
    ):
        called["y_true"] = y_true
        called["p"] = p
        called["p_mean"] = p_mean
        called["n_bins"] = n_bins
        called["hdi_prob"] = hdi_prob
        called["n_curve_samples"] = n_curve_samples
        called["title"] = title
        return expected_fig

    monkeypatch.setattr(
        ppc,
        "_plot_calibration_bayesian",
        fake_plot_calibration_bayesian,
    )

    fig = ppc.plot_calibration(
        y_true,
        y_prob,
        p=p,
        n_bins=4,
        hdi_prob=0.9,
        n_curve_samples=100,
        title="Bayesian calibration",
    )

    assert fig is expected_fig
    np.testing.assert_array_equal(called["y_true"], y_true)
    np.testing.assert_array_equal(called["p"], p)
    np.testing.assert_array_equal(called["p_mean"], y_prob)
    assert called["n_bins"] == 4
    assert called["hdi_prob"] == 0.9
    assert called["n_curve_samples"] == 100
    assert called["title"] == "Bayesian calibration"

    plt.close(expected_fig)
