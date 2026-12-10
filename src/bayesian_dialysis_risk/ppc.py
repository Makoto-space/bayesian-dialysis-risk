"""
ppc.py
- Compute predictive probabilities p and p_mean from posterior samples
- Run posterior predictive checks (PPC) and attach to InferenceData
- Run prior predictive checks
- For Bernoulli outcomes: histogram PPC using the number of y=1 events as
the test statistic
- Posterior predictive evaluation: GFR curves, calibration, ROC-AUC / PR-AUC
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import scipy.special as sp

from .preprocess import standardize_train_test
from .utils import format_repo_path

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_binary_labels(y_true: np.ndarray) -> np.ndarray:
    """Return a flattened integer 0/1 label array with basic validation."""
    y = np.asarray(y_true).astype(int).ravel()
    unique = set(np.unique(y).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(
            f"y_true must contain only 0/1 labels. Found: {sorted(unique)}"
        )
    return y


def _get_predictive_values(idata: Any, *, group: str, var_name: str) -> np.ndarray:
    """Extract predictive draws from an ArviZ InferenceData object."""
    if not hasattr(idata, group):
        raise ValueError(f"InferenceData does not contain the '{group}' group.")
    group_data = getattr(idata, group)
    if var_name not in group_data:
        raise KeyError(f"'{var_name}' was not found in idata.{group}.")
    return np.asarray(group_data[var_name].values)


# ---------------------------------------------------------------------------
# Core posterior prediction
# ---------------------------------------------------------------------------


def posterior_predict_proba(idata, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Equivalent to notebook Cells 15–16: compute p from ``idata.posterior["alpha"]``
    and ``["beta"]``.

    Returns
    -------
    p : ndarray, shape (S, N)
    p_mean : ndarray, shape (N,)
    """
    posterior = idata.posterior
    X = np.asarray(X, dtype=float)
    n_features = X.shape[1]

    alpha = posterior["alpha"].values.reshape(-1, 1)  # (S, 1)
    beta = posterior["beta"].values.reshape(-1, n_features)  # (S, D)

    logit_p = alpha + np.dot(beta, X.T)  # (S, N)
    p = sp.expit(logit_p)  # (S, N)
    p_mean = p.mean(axis=0)  # (N,)
    return p, p_mean


def attach_ppc(idata, ppc) -> Any:
    """
    Attach ``posterior_predictive`` to a copy of ``idata``.

    Kept for compatibility with ``az.plot_ppc``; newer PPC helpers do not use this.
    """
    idata2 = idata.copy()
    idata2.posterior_predictive = ppc.posterior_predictive
    return idata2


# ---------------------------------------------------------------------------
# Predictive sampling helpers
# ---------------------------------------------------------------------------


def run_ppc(
    model: pm.Model,
    idata: Any,
    *,
    random_seed: int = 42,
    var_names: Optional[List[str]] = None,
    var_name: Optional[str] = "y_obs",
    extend_inferencedata: bool = False,
) -> Any:
    """Run posterior predictive sampling for a PyMC model.

    This version is generic enough for toolkit use while keeping backward
    compatibility with the previous ``var_name='y_obs'`` call style.
    """
    if var_names is None:
        var_names = [var_name] if var_name is not None else None

    with model:
        ppc = pm.sample_posterior_predictive(
            idata,
            var_names=var_names,
            random_seed=random_seed,
            extend_inferencedata=extend_inferencedata,
        )

    if not hasattr(ppc, "posterior_predictive"):
        raise ValueError("posterior_predictive was not created.")
    if var_names is not None:
        missing = [name for name in var_names if name not in ppc.posterior_predictive]
        if missing:
            raise KeyError(f"Missing posterior_predictive variables: {missing}")

    return ppc


def run_prior_predictive(
    model: pm.Model,
    *,
    draws: int = 500,
    random_seed: int = 42,
    var_names: Optional[List[str]] = None,
    var_name: Optional[str] = "y_obs",
) -> Any:
    """Run prior predictive sampling for a PyMC model."""
    if draws < 1:
        raise ValueError("draws must be at least 1.")
    if var_names is None:
        var_names = [var_name] if var_name is not None else None
    # sample_prior_predictive raises a bare KeyError for unknown var_names, so validate
    # up front to match the clearer error message used for the posterior path.
    if var_names is not None:
        missing_names = [n for n in var_names if n not in model.named_vars]
        if missing_names:
            raise KeyError(f"Missing prior_predictive variables: {missing_names}")

    with model:
        idata_prior = pm.sample_prior_predictive(
            draws=draws,
            random_seed=random_seed,
            var_names=var_names,
        )

    if not hasattr(idata_prior, "prior_predictive"):
        raise ValueError("prior_predictive was not created.")
    if var_names is not None:
        missing = [
            name for name in var_names if name not in idata_prior.prior_predictive
        ]
        if missing:
            raise KeyError(f"Missing prior_predictive variables: {missing}")

    return idata_prior


# ---------------------------------------------------------------------------
# Predictive-check plots
# ---------------------------------------------------------------------------


def plot_predictive_positive_count_histogram(
    idata: Any,
    y_observed: np.ndarray,
    *,
    group: str = "posterior_predictive",
    var_name: str = "y_obs",
    title: Optional[str] = None,
    xlabel: str = "Number of positives (y=1) in replicated datasets",
    ylabel: str = "Frequency",
    bins: Any = "auto",
    figsize: Tuple[float, float] = (8, 5),
    observed_label: str = "Observed",
) -> plt.Figure:
    """Plot replicated positive-count distribution for Bernoulli predictive checks.

    Use ``group='prior_predictive'`` for prior predictive checks and
    ``group='posterior_predictive'`` for posterior predictive checks.
    """
    y_obs = _validate_binary_labels(y_observed)
    y_rep = _get_predictive_values(idata, group=group, var_name=var_name)
    if y_rep.ndim < 2:
        raise ValueError(
            "Predictive draws must have at least draw and observation dimensions."
        )

    n_positives_observed = int(np.sum(y_obs))
    n_positives_replicated = np.sum(y_rep, axis=-1).ravel()

    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(n_positives_replicated, bins=bins, edgecolor="black", alpha=0.7)
    ax.axvline(
        n_positives_observed,
        linestyle="--",
        linewidth=2,
        label=f"{observed_label} (n={n_positives_observed})",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{group.replace('_', ' ').title()} Check")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_ppc_histogram(
    ppc: Any,
    y_observed: np.ndarray,
    *,
    var_name: str = "y_obs",
    title: Optional[str] = "Posterior Predictive Check",
    **kwargs: Any,
) -> plt.Figure:
    """Backward-compatible wrapper for posterior predictive histograms."""
    return plot_predictive_positive_count_histogram(
        ppc,
        y_observed,
        group="posterior_predictive",
        var_name=var_name,
        title=title,
        **kwargs,
    )


def plot_prior_predictive_histogram(
    idata_prior: Any,
    y_observed: np.ndarray,
    *,
    var_name: str = "y_obs",
    title: Optional[str] = "Prior Predictive Check",
    **kwargs: Any,
) -> plt.Figure:
    """Backward-compatible wrapper for prior predictive histograms."""
    return plot_predictive_positive_count_histogram(
        idata_prior,
        y_observed,
        group="prior_predictive",
        var_name=var_name,
        title=title,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# ROC / PR evaluation
# ---------------------------------------------------------------------------


def compute_roc_pr_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC-AUC, PR-AUC, and curve coordinates for binary classification."""
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    y = _validate_binary_labels(y_true)
    prob = np.asarray(y_prob, dtype=float).ravel()

    if y.shape[0] != prob.shape[0]:
        raise ValueError("y_true and y_prob must have the same length.")
    if np.any(~np.isfinite(prob)):
        raise ValueError("y_prob contains NaN or infinite values.")
    if not np.all((0 <= prob) & (prob <= 1)):
        raise ValueError("y_prob must contain probabilities in [0, 1].")
    if len(np.unique(y)) < 2:
        raise ValueError(
            "ROC-AUC and PR-AUC require both positive and negative labels."
        )

    roc_auc = float(roc_auc_score(y, prob))
    pr_auc = float(average_precision_score(y, prob))
    fpr, tpr, _ = roc_curve(y, prob)
    precision, recall, _ = precision_recall_curve(y, prob)

    return roc_auc, pr_auc, fpr, tpr, precision, recall


def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    *,
    roc_auc: Optional[float] = None,
    pr_auc: Optional[float] = None,
    fpr: Optional[np.ndarray] = None,
    tpr: Optional[np.ndarray] = None,
    precision: Optional[np.ndarray] = None,
    recall: Optional[np.ndarray] = None,
    roc_hdi: Optional[Tuple[float, float]] = None,
    pr_hdi: Optional[Tuple[float, float]] = None,
    roc_hdi_lo: Optional[float] = None,
    roc_hdi_hi: Optional[float] = None,
    pr_hdi_lo: Optional[float] = None,
    pr_hdi_hi: Optional[float] = None,
    title_prefix: str = "",
    figsize: Tuple[float, float] = (12, 5),
) -> plt.Figure:
    """Plot ROC and PR curves, optionally with AUC HDI values in the legend."""
    y = _validate_binary_labels(y_true)

    if y_prob is not None and any(
        v is None for v in [roc_auc, pr_auc, fpr, tpr, precision, recall]
    ):
        roc_auc, pr_auc, fpr, tpr, precision, recall = compute_roc_pr_auc(y, y_prob)

    required = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Missing curve inputs: {missing}")

    if roc_hdi is None and roc_hdi_lo is not None and roc_hdi_hi is not None:
        roc_hdi = (roc_hdi_lo, roc_hdi_hi)
    if pr_hdi is None and pr_hdi_lo is not None and pr_hdi_hi is not None:
        pr_hdi = (pr_hdi_lo, pr_hdi_hi)

    roc_label = f"ROC (AUC = {roc_auc:.3f})"
    if roc_hdi is not None:
        roc_label = (
            f"ROC (AUC = {roc_auc:.3f}, 95% HDI [{roc_hdi[0]:.3f}, {roc_hdi[1]:.3f}])"
        )

    pr_label = f"PR (AP = {pr_auc:.3f})"
    if pr_hdi is not None:
        pr_label = f"PR (AP = {pr_auc:.3f}, 95% HDI [{pr_hdi[0]:.3f}, {pr_hdi[1]:.3f}])"

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].plot(fpr, tpr, linewidth=2, label=roc_label)
    axes[0].plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"{title_prefix} ROC Curve".strip())
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)

    baseline = float(np.mean(y)) if y.size else 0.0
    axes[1].step(recall, precision, where="post", linewidth=2, label=pr_label)
    axes[1].axhline(
        y=baseline, linestyle="--", linewidth=1, label=f"Baseline ({baseline:.3f})"
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{title_prefix} Precision-Recall Curve".strip())
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.02)

    plt.tight_layout()
    return fig


def plot_roc_pr_curves_with_hdi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    roc_auc: float,
    roc_hdi_lo: float,
    roc_hdi_hi: float,
    pr_auc: float,
    pr_hdi_lo: float,
    pr_hdi_hi: float,
    fpr: np.ndarray,
    tpr: np.ndarray,
    precision: np.ndarray,
    recall: np.ndarray,
    title_prefix: str = "",
) -> plt.Figure:
    """Backward-compatible wrapper around ``plot_roc_pr_curves``."""
    return plot_roc_pr_curves(
        y_true,
        y_prob,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        fpr=fpr,
        tpr=tpr,
        precision=precision,
        recall=recall,
        roc_hdi=(roc_hdi_lo, roc_hdi_hi),
        pr_hdi=(pr_hdi_lo, pr_hdi_hi),
        title_prefix=title_prefix,
    )


# ---------------------------------------------------------------------------
# Decision curve analysis
# ---------------------------------------------------------------------------


def compute_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> float:
    """Compute model net benefit at one decision threshold."""
    y = _validate_binary_labels(y_true)
    prob = np.asarray(y_prob, dtype=float).ravel()

    if y.shape[0] != prob.shape[0]:
        raise ValueError("y_true and y_prob must have the same length.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    pred_pos = prob >= threshold
    n = y.size
    tp = np.sum(pred_pos & (y == 1))
    fp = np.sum(pred_pos & (y == 0))
    odds_at_threshold = threshold / (1.0 - threshold)
    return float(tp / n - (fp / n) * odds_at_threshold)


def compute_net_benefit_treat_all(
    y_true: np.ndarray,
    threshold: float,
) -> float:
    """Compute net benefit for the treat-all strategy at one threshold."""
    y = _validate_binary_labels(y_true)

    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    n = y.size
    n_pos = np.sum(y == 1)
    n_neg = n - n_pos
    odds_at_threshold = threshold / (1.0 - threshold)
    return float(n_pos / n - (n_neg / n) * odds_at_threshold)


def plot_decision_curve_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    model_name: str = "Model",
    thresholds: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 6),
    ylim: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """Plot Decision Curve Analysis for a binary risk prediction model."""
    y = _validate_binary_labels(y_true)
    prob = np.asarray(y_prob, dtype=float).ravel()
    if y.shape[0] != prob.shape[0]:
        raise ValueError("y_true and y_prob must have the same length.")

    if thresholds is None:
        thresholds = np.arange(0.005, 0.51, 0.005)
    thresholds = np.asarray(thresholds, dtype=float)
    if np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("All thresholds must be between 0 and 1.")

    nb_model = np.array([compute_net_benefit(y, prob, t) for t in thresholds])
    nb_treat_all = np.array([compute_net_benefit_treat_all(y, t) for t in thresholds])
    nb_treat_none = np.zeros_like(thresholds)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(thresholds, nb_model, linewidth=2, label=model_name)
    ax.plot(thresholds, nb_treat_all, linestyle="--", linewidth=1, label="Treat All")
    ax.plot(thresholds, nb_treat_none, linestyle=":", linewidth=1, label="Treat None")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title or "Decision Curve Analysis")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(thresholds.min(), thresholds.max())

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        lower = min(float(nb_model.min()), float(nb_treat_all.min()), 0.0)
        upper = max(float(nb_model.max()), float(nb_treat_all.max()), 0.02)
        ax.set_ylim(lower - 0.005, upper + 0.01)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Calibration utilities
# ---------------------------------------------------------------------------


def _compute_calibration_slope_intercept(
    mean_pred: np.ndarray,
    obs_frac: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate slope and intercept by linear regression through calibration points:
    ``obs_frac = intercept + slope * mean_pred``.
    """
    if len(mean_pred) < 2:
        return np.nan, np.nan
    # np.polyfit(x, y, 1) → [slope, intercept]
    coeffs = np.polyfit(mean_pred, obs_frac, 1)
    return float(coeffs[0]), float(coeffs[1])


def _plot_calibration_bayesian(
    y_true: np.ndarray,
    p: np.ndarray,
    p_mean: np.ndarray,
    *,
    n_bins: int = 10,
    hdi_prob: float = 0.95,
    n_curve_samples: Optional[int] = 2000,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Bayesian calibration (reliability) plot: per-draw curves, HDI band,
    slope/intercept posteriors.
    """
    p = np.asarray(p)
    n_draws = p.shape[0]

    # Fixed bins from percentiles of p_mean (same bin edges for all posterior draws)
    bin_edges = np.percentile(p_mean, np.linspace(0, 100, n_bins + 1))
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        bin_edges = np.linspace(0, 1, n_bins + 1)

    # Observation indices per bin (assignment by p_mean)
    bin_indices: List[np.ndarray] = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        idx = np.where((p_mean >= lo) & (p_mean < hi))[0]
        if i == len(bin_edges) - 2:
            idx = np.where((p_mean >= lo) & (p_mean <= hi))[0]
        bin_indices.append(idx)

    # Per bin: obs_frac (fixed), pred_per_draw (one value per posterior draw)
    obs_frac_list: List[float] = []
    pred_per_draw_list: List[np.ndarray] = []  # each element has shape (S,)

    for indices in bin_indices:
        if len(indices) == 0:
            continue
        obs_frac_list.append(float(np.mean(y_true[indices])))
        # Within-bin mean predicted probability for each posterior draw s
        pred_s = np.mean(p[:, indices], axis=1)  # (S,)
        pred_per_draw_list.append(pred_s)

    obs_frac_arr = np.array(obs_frac_list)
    n_valid_bins = len(obs_frac_list)

    # Slope and intercept per posterior draw
    slopes = np.zeros(n_draws)
    intercepts = np.zeros(n_draws)
    for s in range(n_draws):
        pred_s = np.array([pred_per_draw_list[i][s] for i in range(n_valid_bins)])
        slopes[s], intercepts[s] = _compute_calibration_slope_intercept(
            pred_s, obs_frac_arr
        )

    # Mean curve and HDI
    mean_pred_arr = np.array(
        [np.mean(pred_per_draw_list[i]) for i in range(n_valid_bins)]
    )
    hdi_lo = np.array(
        [
            float(
                np.atleast_1d(
                    az.hdi(pred_per_draw_list[i], hdi_prob=hdi_prob)
                ).flatten()[0]
            )
            for i in range(n_valid_bins)
        ]
    )
    hdi_hi = np.array(
        [
            float(
                np.atleast_1d(
                    az.hdi(pred_per_draw_list[i], hdi_prob=hdi_prob)
                ).flatten()[-1]
            )
            for i in range(n_valid_bins)
        ]
    )

    # Layout: calibration (left), slope/intercept posteriors (right)
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])

    ax_cal = fig.add_subplot(gs[0])
    ax_slope = fig.add_subplot(gs[1])
    ax_intercept = fig.add_subplot(gs[2])

    # (1) Calibration curve per posterior draw (faint lines)
    # n_curve_samples=None plots all draws; alpha scales with the number of curves
    n_to_plot = n_draws if n_curve_samples is None else min(n_curve_samples, n_draws)
    if n_curve_samples is None:
        draw_indices = np.arange(n_draws)
    else:
        rng = np.random.default_rng(42)
        draw_indices = rng.choice(n_draws, size=n_to_plot, replace=False)
    # Lower alpha when many curves overlap (avoid an all-black mess)
    curve_alpha = max(0.001, min(0.15, 8.0 / n_to_plot))
    for idx in draw_indices:
        pred_curve = np.array([pred_per_draw_list[i][idx] for i in range(n_valid_bins)])
        ax_cal.plot(
            pred_curve,
            obs_frac_arr,
            "b-",
            alpha=curve_alpha,
            linewidth=1,
        )

    # (2) HDI band (horizontal uncertainty in predicted values)
    # Polygon: left edge → right edge → back along the bottom
    x_band = np.concatenate([hdi_lo, hdi_hi[::-1]])
    y_band = np.concatenate([obs_frac_arr, obs_frac_arr[::-1]])
    ax_cal.fill(x_band, y_band, alpha=0.3, color="steelblue")
    # Mean curve
    ax_cal.plot(
        mean_pred_arr,
        obs_frac_arr,
        "s-",
        color="steelblue",
        linewidth=2,
        markersize=8,
        label="Posterior mean",
    )
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Fraction of positives (observed)")
    ax_cal.set_title(title or "Calibration plot (Reliability diagram)")
    ax_cal.legend()
    ax_cal.grid(alpha=0.3)
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)

    # (3) Posterior of calibration slope
    ax_slope.hist(
        slopes,
        bins=50,
        density=True,
        color="steelblue",
        alpha=0.7,
        edgecolor="black",
    )
    slope_hdi = az.hdi(slopes, hdi_prob=hdi_prob)
    if hasattr(slope_hdi, "values"):
        slope_hdi = slope_hdi.values
    slope_hdi = np.atleast_1d(slope_hdi).flatten()
    ax_slope.axvline(
        np.mean(slopes),
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean={np.mean(slopes):.3f}",
    )
    ax_slope.axvline(slope_hdi[0], color="darkblue", linestyle="--", linewidth=1)
    ax_slope.axvline(slope_hdi[-1], color="darkblue", linestyle="--", linewidth=1)
    ax_slope.axvline(
        1.0, color="gray", linestyle=":", linewidth=1, label="Perfect (1.0)"
    )
    ax_slope.set_xlabel("Calibration slope")
    ax_slope.set_ylabel("Density")
    ax_slope.set_title("Posterior: Calibration slope")
    ax_slope.legend()
    ax_slope.grid(alpha=0.3)

    # (4) Posterior of calibration intercept
    ax_intercept.hist(
        intercepts,
        bins=50,
        density=True,
        color="steelblue",
        alpha=0.7,
        edgecolor="black",
    )
    int_hdi = az.hdi(intercepts, hdi_prob=hdi_prob)
    if hasattr(int_hdi, "values"):
        int_hdi = int_hdi.values
    int_hdi = np.atleast_1d(int_hdi).flatten()
    ax_intercept.axvline(
        np.mean(intercepts),
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean={np.mean(intercepts):.3f}",
    )
    ax_intercept.axvline(int_hdi[0], color="darkblue", linestyle="--", linewidth=1)
    ax_intercept.axvline(int_hdi[-1], color="darkblue", linestyle="--", linewidth=1)
    ax_intercept.axvline(
        0.0, color="gray", linestyle=":", linewidth=1, label="Perfect (0)"
    )
    ax_intercept.set_xlabel("Calibration intercept")
    ax_intercept.set_ylabel("Density")
    ax_intercept.set_title("Posterior: Calibration intercept")
    ax_intercept.legend()
    ax_intercept.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def _plot_calibration_bayesian_cv(
    mean_pred: np.ndarray,
    obs_frac: np.ndarray,
    n_per_bin: np.ndarray,
    hdi_lo: np.ndarray,
    hdi_hi: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    *,
    pred_per_draw_per_fold: List[List[np.ndarray]],
    obs_frac_per_fold: List[np.ndarray],
    n_curve_samples: int = 2000,
    hdi_prob: float = 0.95,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Cross-validated calibration plot: quantile bins, n per bin, curves,
    HDI, slope/intercept posteriors.
    """
    n_valid_bins = len(mean_pred)

    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])

    ax_cal = fig.add_subplot(gs[0])
    ax_slope = fig.add_subplot(gs[1])
    ax_intercept = fig.add_subplot(gs[2])

    # (1) Faint lines: one curve per posterior draw
    n_folds = len(pred_per_draw_per_fold)
    if len(pred_per_draw_per_fold[0][0]) > 0:
        n_draws = len(pred_per_draw_per_fold[0][0])
        n_to_plot = min(n_curve_samples, n_draws * n_folds)
        draw_alpha = max(0.001, min(0.15, 8.0 / n_to_plot))
        plotted = 0
        for fold_idx in range(n_folds):
            if plotted >= n_to_plot:
                break
            obs_f = obs_frac_per_fold[fold_idx]
            for s in range(n_draws):
                if plotted >= n_to_plot:
                    break
                pred_curve = np.array(
                    [
                        pred_per_draw_per_fold[fold_idx][j][s]
                        for j in range(n_valid_bins)
                    ]
                )
                ax_cal.plot(pred_curve, obs_f, "b-", alpha=draw_alpha, linewidth=1)
                plotted += 1

    # (2) HDI band
    x_band = np.concatenate([hdi_lo, hdi_hi[::-1]])
    y_band = np.concatenate([obs_frac, obs_frac[::-1]])
    ax_cal.fill(x_band, y_band, alpha=0.3, color="steelblue")

    # (3) Mean curve
    ax_cal.plot(
        mean_pred,
        obs_frac,
        "s-",
        color="steelblue",
        linewidth=2,
        markersize=8,
        label="Posterior mean (CV)",
    )

    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Fraction of positives (observed)")
    ax_cal.set_title(title or "Calibration plot (Stratified 5-fold CV)".strip())
    ax_cal.legend()
    ax_cal.grid(alpha=0.3)
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)

    # (4) Posterior of calibration slope
    ax_slope.hist(
        slopes, bins=50, density=True, color="steelblue", alpha=0.7, edgecolor="black"
    )
    slope_hdi = az.hdi(slopes, hdi_prob=hdi_prob)
    if hasattr(slope_hdi, "values"):
        slope_hdi = slope_hdi.values
    slope_hdi = np.atleast_1d(slope_hdi).flatten()
    ax_slope.axvline(
        np.mean(slopes),
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean={np.mean(slopes):.3f}",
    )
    ax_slope.axvline(slope_hdi[0], color="darkblue", linestyle="--", linewidth=1)
    ax_slope.axvline(slope_hdi[-1], color="darkblue", linestyle="--", linewidth=1)
    ax_slope.axvline(
        1.0, color="gray", linestyle=":", linewidth=1, label="Perfect (1.0)"
    )
    ax_slope.set_xlabel("Calibration slope")
    ax_slope.set_ylabel("Density")
    ax_slope.set_title("Posterior: Calibration slope")
    ax_slope.legend()
    ax_slope.grid(alpha=0.3)

    # (5) Posterior of calibration intercept
    ax_intercept.hist(
        intercepts,
        bins=50,
        density=True,
        color="steelblue",
        alpha=0.7,
        edgecolor="black",
    )
    int_hdi = az.hdi(intercepts, hdi_prob=hdi_prob)
    if hasattr(int_hdi, "values"):
        int_hdi = int_hdi.values
    int_hdi = np.atleast_1d(int_hdi).flatten()
    ax_intercept.axvline(
        np.mean(intercepts),
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean={np.mean(intercepts):.3f}",
    )
    ax_intercept.axvline(int_hdi[0], color="darkblue", linestyle="--", linewidth=1)
    ax_intercept.axvline(int_hdi[-1], color="darkblue", linestyle="--", linewidth=1)
    ax_intercept.axvline(
        0.0, color="gray", linestyle=":", linewidth=1, label="Perfect (0)"
    )
    ax_intercept.set_xlabel("Calibration intercept")
    ax_intercept.set_ylabel("Density")
    ax_intercept.set_title("Posterior: Calibration intercept")
    ax_intercept.legend()
    ax_intercept.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    p: Optional[np.ndarray] = None,
    n_bins: int = 10,
    strategy: str = "quantile",
    hdi_prob: float = 0.95,
    n_curve_samples: Optional[int] = 2000,
    title: str = "Calibration plot",
    figsize: Tuple[float, float] = (6, 6),
) -> plt.Figure:
    """Plot a calibration/reliability diagram.

    If posterior predictive draws are provided via ``p``, this function keeps
    backward compatibility with the case-study Bayesian calibration plot and
    delegates to ``_plot_calibration_bayesian``. Otherwise, it draws a standard
    calibration curve from point predictions.
    """
    from sklearn.calibration import calibration_curve

    y = _validate_binary_labels(y_true)
    prob = np.asarray(y_prob, dtype=float).ravel()
    if y.shape[0] != prob.shape[0]:
        raise ValueError("y_true and y_prob must have the same length.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    if p is not None:
        return _plot_calibration_bayesian(
            y_true=y,
            p=np.asarray(p, dtype=float),
            p_mean=prob,
            n_bins=n_bins,
            hdi_prob=hdi_prob,
            n_curve_samples=n_curve_samples,
            title=title,
        )

    obs_frac, mean_pred = calibration_curve(y, prob, n_bins=n_bins, strategy=strategy)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(mean_pred, obs_frac, marker="o", linewidth=2, label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event fraction")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    plt.tight_layout()
    return fig


def run_calibration_stratified_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    *,
    standardize_indices: Sequence[int] = (),
    n_splits: int = 5,
    n_bins: int = 10,
    n_draws: int = 500,
    chains: int = 4,
    tune: int = 500,
    random_seed: int = 42,
    hdi_prob: float = 0.95,
    n_curve_samples: Optional[int] = 2000,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Stratified k-fold CV (default k=5) for calibration.

    Uses quantile bins and aggregates test-set predictions across folds.

    Returns
    -------
    mean_pred_agg, obs_frac_agg, n_per_bin_agg, hdi_lo, hdi_hi,
    mean_pred_per_draw_per_fold, obs_frac_per_fold, slopes_per_fold, intercepts_per_fold
    """
    from sklearn.model_selection import StratifiedKFold

    from .bayesian_model import fit_logit_model

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).flatten()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    mean_pred_folds: List[np.ndarray] = []
    obs_frac_folds: List[np.ndarray] = []
    n_per_bin_folds: List[np.ndarray] = []
    pred_per_draw_folds: List[List[np.ndarray]] = (
        []
    )  # fold -> [bin0_preds, bin1_preds, ...]
    slopes_folds: List[np.ndarray] = []
    intercepts_folds: List[np.ndarray] = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        X_train, X_test = standardize_train_test(
            X_train, X_test, standardize_indices=standardize_indices
        )

        model, idata = fit_logit_model(
            X_train,
            y_train,
            cfg,
            draws=n_draws,
            tune=tune,
            chains=chains,
            target_accept=0.9,
            random_seed=random_seed + fold_idx,
        )

        alpha = idata.posterior["alpha"].values.reshape(-1, 1)
        beta = idata.posterior["beta"].values.reshape(-1, X.shape[1])
        logit_p_test = alpha + np.dot(beta, X_test.T)
        p_test = sp.expit(logit_p_test)

        p_mean_test = p_test.mean(axis=0)
        n_draws_actual = p_test.shape[0]

        # Quantile bins on p_mean_test
        bin_edges = np.percentile(p_mean_test, np.linspace(0, 100, n_bins + 1))
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            bin_edges = np.linspace(0, 1, n_bins + 1)

        mean_pred_bin = []
        obs_frac_bin = []
        n_bin = []
        pred_per_draw_bin: List[np.ndarray] = []

        for i in range(len(bin_edges) - 1):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i == len(bin_edges) - 2:
                m = (p_mean_test >= lo) & (p_mean_test <= hi)
            else:
                m = (p_mean_test >= lo) & (p_mean_test < hi)
            indices = np.where(m)[0]
            if len(indices) == 0:
                continue
            mean_pred_bin.append(float(np.mean(p_mean_test[indices])))
            obs_frac_bin.append(float(np.mean(y_test[indices])))
            n_bin.append(len(indices))
            pred_per_draw_bin.append(np.mean(p_test[:, indices], axis=1))

        mean_pred_folds.append(np.array(mean_pred_bin))
        obs_frac_folds.append(np.array(obs_frac_bin))
        n_per_bin_folds.append(np.array(n_bin))
        pred_per_draw_folds.append(pred_per_draw_bin)

        slopes_s = np.zeros(n_draws_actual)
        intercepts_s = np.zeros(n_draws_actual)
        for s in range(n_draws_actual):
            pred_s = np.array(
                [pred_per_draw_bin[j][s] for j in range(len(pred_per_draw_bin))]
            )
            slopes_s[s], intercepts_s[s] = _compute_calibration_slope_intercept(
                pred_s, np.array(obs_frac_bin)
            )
        slopes_folds.append(slopes_s)
        intercepts_folds.append(intercepts_s)

    # Aggregate: mean across folds per bin (truncate to the smallest bin count
    # if folds differ)
    n_valid_bins = min(len(mean_pred_folds[i]) for i in range(n_splits))
    mean_pred_agg = np.mean(
        [mean_pred_folds[i][:n_valid_bins] for i in range(n_splits)], axis=0
    )
    obs_frac_agg = np.mean(
        [obs_frac_folds[i][:n_valid_bins] for i in range(n_splits)], axis=0
    )
    n_per_bin_agg = np.sum(
        [n_per_bin_folds[i][:n_valid_bins] for i in range(n_splits)], axis=0
    )

    # HDI: pool pred_per_draw across folds within each bin
    hdi_lo = np.zeros(n_valid_bins)
    hdi_hi = np.zeros(n_valid_bins)
    for j in range(n_valid_bins):
        pooled = np.concatenate(
            [
                pred_per_draw_folds[i][j]
                for i in range(n_splits)
                if j < len(pred_per_draw_folds[i])
            ]
        )
        if len(pooled) == 0:
            hdi_lo[j], hdi_hi[j] = np.nan, np.nan
            continue
        hdi_j = az.hdi(pooled, hdi_prob=hdi_prob)
        if hasattr(hdi_j, "values"):
            hdi_j = hdi_j.values
        hdi_j = np.atleast_1d(hdi_j).flatten()
        hdi_lo[j] = float(hdi_j[0])
        hdi_hi[j] = float(hdi_j[-1])

    slopes_all = np.concatenate(slopes_folds)
    intercepts_all = np.concatenate(intercepts_folds)

    # Trim pred_per_draw_folds to n_valid_bins
    pred_per_draw_trimmed = [
        [pred_per_draw_folds[i][j] for j in range(n_valid_bins)]
        for i in range(n_splits)
    ]
    obs_frac_trimmed = [obs_frac_folds[i][:n_valid_bins] for i in range(n_splits)]

    return (
        mean_pred_agg,
        obs_frac_agg,
        n_per_bin_agg,
        hdi_lo,
        hdi_hi,
        pred_per_draw_trimmed,
        obs_frac_trimmed,
        slopes_all,
        intercepts_all,
    )


# ---------------------------------------------------------------------------
# Case-study specific posterior predictive plots
# ---------------------------------------------------------------------------


def plot_posterior_predictive_curve_by_gfr(
    gfr: np.ndarray,
    p_mean: np.ndarray,
    *,
    p: Optional[np.ndarray] = None,
    n_bins: int = 15,
    hdi_prob: float = 0.95,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Plot posterior mean predicted probability (π) along GFR.

    Bin GFR and plot the mean posterior mean probability within each bin.
    If ``p`` is provided, add a per-bin HDI band (default 95%).

    Parameters
    ----------
    gfr :
        Raw GFR values from the dataset (before standardization).
    p_mean :
        Posterior mean predicted probability per observation.
    p :
        Full posterior sample matrix of shape (S, N); optional, for HDI bands.
    n_bins :
        Number of GFR bins.
    hdi_prob :
        HDI probability (default 0.95).
    title :
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    gfr = np.asarray(gfr).flatten()
    p_mean = np.asarray(p_mean).flatten()

    fig, ax = plt.subplots(figsize=(8, 5))

    # Sort by GFR
    order = np.argsort(gfr)
    gfr_sorted = gfr[order]
    p_sorted = p_mean[order]

    # Bin GFR; compute bin midpoints and mean probabilities
    bins = np.percentile(gfr_sorted, np.linspace(0, 100, n_bins + 1))
    bins = np.unique(bins)
    if len(bins) < 2:
        ax.scatter(gfr_sorted, p_sorted, alpha=0.5, s=10)
    else:
        bin_centers = []
        bin_means = []
        bin_hdi_lo = []
        bin_hdi_hi = []

        for i in range(len(bins) - 1):
            m = (gfr_sorted >= bins[i]) & (gfr_sorted < bins[i + 1])
            if i == len(bins) - 2:
                m = (gfr_sorted >= bins[i]) & (gfr_sorted <= bins[i + 1])
            if np.sum(m) <= 0:
                continue
            bin_centers.append((bins[i] + bins[i + 1]) / 2)
            bin_means.append(np.mean(p_sorted[m]))

            # HDI band: original observation indices in this bin (positions
            # before sort order)
            if p is not None:
                orig_indices = order[np.where(m)[0]]
                p_bin = np.asarray(p[:, orig_indices])
                mean_per_draw = np.mean(p_bin, axis=1)
                hdi_result = az.hdi(mean_per_draw, hdi_prob=hdi_prob)
                if hasattr(hdi_result, "values"):
                    hdi_result = hdi_result.values
                hdi_vals = np.atleast_1d(hdi_result).flatten()
                bin_hdi_lo.append(float(hdi_vals[0]))
                bin_hdi_hi.append(float(hdi_vals[-1]))

        if bin_centers:
            color = "#1f77b4"
            if p is not None and bin_hdi_lo and bin_hdi_hi:
                ax.fill_between(
                    bin_centers,
                    bin_hdi_lo,
                    bin_hdi_hi,
                    alpha=0.25,
                    color=color,
                )
            ax.plot(
                bin_centers,
                bin_means,
                "o-",
                linewidth=2,
                markersize=6,
                color=color,
            )

    ax.set_xlabel("GFR (mL/min/1.73m²)")
    ax.set_ylabel("Posterior mean predicted probability (π)")
    ax.set_title(title or "Posterior predictive curve by GFR")
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.02, 1.02)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Cross-validated Bayesian evaluation
# ---------------------------------------------------------------------------


def run_roc_pr_stratified_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    *,
    standardize_indices: Sequence[int] = (),
    n_splits: int = 5,
    n_draws_for_auc: int = 2000,
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    random_seed: int = 42,
    hdi_prob: float = 0.95,
    return_oof: bool = False,
) -> tuple:
    """Compute ROC/AP and curves from pooled posterior-mean OOF probabilities.

    Pass unstandardized X and continuous column indices for fold-local scaling.
    With empty indices, X is used as supplied (no scaling).

    The 12-item return layout is retained. Items 7 and 10 (one-based) now
    contain pooled OOF ROC-AUC and average precision, not fold-draw means.
    Items 1/2 contain pooled within-fold draw-wise ROC-AUC/AP values; items
    8/9 and 11/12 summarize these distributions (HDI). These are descriptive
    fold/draw summaries, NOT intervals for the OOF metrics or generalization.
    If return_oof=True, append p_oof in original input-row order as item 13.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from .bayesian_model import fit_logit_model

    X = np.asarray(X, dtype=float)
    raw_y = np.asarray(y).ravel()
    if not np.all(np.isin(raw_y, [0, 1])):
        raise ValueError("y must contain only 0/1 labels.")
    y = raw_y.astype(int)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2D matrix aligned with y.")
    if n_splits < 2 or np.bincount(y, minlength=2).min() < n_splits:
        raise ValueError("Each class must have at least n_splits observations.")
    if n_draws_for_auc < 1 or not 0 < hdi_prob < 1:
        raise ValueError("Invalid n_draws_for_auc or hdi_prob.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    rng = np.random.default_rng(random_seed)
    p_oof = np.full(len(y), np.nan)
    seen = np.zeros(len(y), dtype=int)
    roc_aucs_list = []
    pr_aucs_list = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = standardize_train_test(
            X[train_idx], X[test_idx], standardize_indices=standardize_indices
        )
        y_train, y_test = y[train_idx], y[test_idx]
        _, idata = fit_logit_model(
            X_train,
            y_train,
            cfg,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=0.9,
            random_seed=random_seed + fold_idx,
        )
        # All posterior draws contribute to the OOF point prediction.
        p_test, p_mean_test = posterior_predict_proba(idata, X_test)
        p_oof[test_idx] = p_mean_test
        seen[test_idx] += 1

        # Optional subsampling affects only the descriptive draw-wise summaries.
        n_samples = p_test.shape[0]
        indices = (
            rng.choice(n_samples, size=n_draws_for_auc, replace=False)
            if n_samples > n_draws_for_auc
            else np.arange(n_samples)
        )
        roc_aucs_list.append(
            np.array([roc_auc_score(y_test, p_test[s]) for s in indices])
        )
        pr_aucs_list.append(
            np.array([average_precision_score(y_test, p_test[s]) for s in indices])
        )

    if not np.all(seen == 1) or not np.isfinite(p_oof).all():
        raise RuntimeError("Each observation must receive exactly one OOF prediction.")

    # Both curves and displayed point estimates come from the same predictions.
    roc_auc, ap, fpr, tpr, precision, recall = compute_roc_pr_auc(y, p_oof)
    roc_aucs_all = np.concatenate(roc_aucs_list)
    pr_aucs_all = np.concatenate(pr_aucs_list)

    def descriptive_hdi(values: np.ndarray) -> tuple[float, float]:
        # Support ArviZ 0.x (hdi_prob) and 1.x (prob).
        try:
            interval = az.hdi(values, hdi_prob=hdi_prob)
        except TypeError as exc:
            if "hdi_prob" not in str(exc):
                raise
            interval = az.hdi(values, prob=hdi_prob)
        lo, hi = np.asarray(interval).ravel()
        return float(lo), float(hi)

    roc_lo, roc_hi = descriptive_hdi(roc_aucs_all)
    pr_lo, pr_hi = descriptive_hdi(pr_aucs_all)
    result = (
        roc_aucs_all,
        pr_aucs_all,
        fpr,
        tpr,
        precision,
        recall,
        roc_auc,
        float(roc_lo),
        float(roc_hi),
        ap,
        float(pr_lo),
        float(pr_hi),
    )
    return (*result, p_oof) if return_oof else result


def run_dca_stratified_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    *,
    standardize_indices: Sequence[int] = (),
    n_splits: int = 5,
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decision curve analysis with stratified k-fold CV.

    Collect out-of-fold test predictions from every fold, concatenate them,
    and run DCA once on that
    pooled set (standard CV-DCA workflow).

    Steps
    -------
    1. Stratified K-fold split (K=5 by default).
    2. On each fold: fit on train, predict on test.
    3. Save test predicted probabilities (``p_test_all``).
    4. Concatenate across folds: ``p_cv = concat(p_test_all)``.
    5. Run DCA (net benefit vs threshold) using ``p_cv``.

    Returns
    -------
    y_cv :
        Concatenated test labels across folds.
    p_cv :
        Concatenated test predicted probabilities (posterior mean) across folds.
    """
    from sklearn.model_selection import StratifiedKFold

    from .bayesian_model import fit_logit_model

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).flatten()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    y_test_all: List[np.ndarray] = []
    p_mean_test_all: List[np.ndarray] = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        X_train, X_test = standardize_train_test(
            X_train, X_test, standardize_indices=standardize_indices
        )

        # Fit on train
        model, idata = fit_logit_model(
            X_train,
            y_train,
            cfg,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=0.9,
            random_seed=random_seed + fold_idx,
        )

        # Predict on test (posterior mean)
        alpha = idata.posterior["alpha"].values.reshape(-1, 1)
        beta = idata.posterior["beta"].values.reshape(-1, X.shape[1])
        logit_p_test = alpha + np.dot(beta, X_test.T)
        p_test = sp.expit(logit_p_test)
        p_mean_test = p_test.mean(axis=0)

        y_test_all.append(y_test)
        p_mean_test_all.append(p_mean_test)

    # Concatenate out-of-fold test predictions
    y_cv = np.concatenate(y_test_all)
    p_cv = np.concatenate(p_mean_test_all)

    return y_cv, p_cv


# ---------------------------------------------------------------------------
# High-level orchestration
# ---------------------------------------------------------------------------


def run_posterior_predictive_evaluation(
    prep: Any,
    idatas: Dict[str, Any],
    config_names: List[str],
    *,
    configs: List[Dict[str, Any]],
    df_raw: pd.DataFrame,
    figs_dir: str,
    tables_dir: str,
    n_calibration_curve_samples: Optional[int] = 2000,
    run_cv_roc_pr: bool = True,
) -> None:
    """
    Run the full posterior predictive evaluation workflow.

    For each config:

    1. Posterior predictive curve along GFR (π).
    2. Calibration plot.
    3. Decision curve analysis (clinical decision thresholding).
    4. ROC-AUC / PR-AUC and ROC/PR curves.
    5. Pooled OOF ROC-AUC/AP with separate descriptive fold/draw HDIs.

    Saves figures under ``figs_dir`` and tables under ``tables_dir``.

    Parameters
    ----------
    prep :
        ``PreprocessResult`` (contains ``X``, ``y``).
    idatas :
        ``{config_name: InferenceData}``.
    config_names :
        Config names to process.
    df_raw :
        Raw dataframe (for the GFR column).
    figs_dir :
        Directory for figures.
    tables_dir :
        Directory for tables.
    n_calibration_curve_samples :
        Number of calibration curves to draw; ``None`` uses all posterior draws.
    run_cv_roc_pr :
        If True, run stratified k-fold CV for ROC/PR-AUC and save an extra figure.
    """
    import os

    os.makedirs(figs_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    y = np.asarray(prep.y).astype(int)
    # df_raw must be in the same observation order as prep.X and prep.y.
    X_raw = df_raw.loc[:, prep.feature_names].to_numpy(dtype=float)
    if X_raw.shape != prep.X.shape or len(y) != len(X_raw):
        raise ValueError("df_raw and prep must have the same rows and features.")
    standardize_indices = [
        prep.feature_names.index(col)
        for col in prep.numeric_cols
        if col in prep.feature_names
    ]

    # GFR from raw data (row order must match ``prep``)
    if "GFR" not in df_raw.columns:
        raise ValueError("df_raw must contain a 'GFR' column.")

    gfr = df_raw["GFR"].values

    auc_rows: List[Dict[str, Any]] = []

    for name in config_names:
        if name not in idatas:
            print(f"  [SKIP] Posterior predictive evaluation: no trace for {name}")
            continue

        print(f"  [Posterior Predictive Eval] {name}")

        idata = idatas[name]
        p, p_mean = posterior_predict_proba(idata, prep.X)

        # (1) Posterior predictive curve by GFR (with HDI band)
        fig1 = plot_posterior_predictive_curve_by_gfr(
            gfr,
            p_mean,
            p=p,
            n_bins=15,
            hdi_prob=0.95,
            title=f"Posterior predictive curve by GFR: {name}",
        )
        fig1.savefig(
            os.path.join(figs_dir, f"{name}_posterior_predictive_curve_gfr.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig1)

        # (2) Calibration (stratified 5-fold CV, quantile bins, n per bin)
        cfg = next((c for c in configs if c["name"] == name), None)
        if cfg is not None:
            (
                mean_pred_cv,
                obs_frac_cv,
                n_per_bin_cv,
                hdi_lo_cv,
                hdi_hi_cv,
                pred_per_draw_fold,
                obs_frac_fold,
                slopes_cv,
                intercepts_cv,
            ) = run_calibration_stratified_kfold_cv(
                X_raw,
                prep.y,
                cfg,
                standardize_indices=standardize_indices,
                n_splits=5,
                n_bins=10,
                n_draws=500,
                chains=4,
                tune=500,
                random_seed=42,
                hdi_prob=0.95,
                n_curve_samples=n_calibration_curve_samples,
            )
            fig2 = _plot_calibration_bayesian_cv(
                mean_pred_cv,
                obs_frac_cv,
                n_per_bin_cv,
                hdi_lo_cv,
                hdi_hi_cv,
                slopes_cv,
                intercepts_cv,
                pred_per_draw_per_fold=pred_per_draw_fold,
                obs_frac_per_fold=obs_frac_fold,
                n_curve_samples=n_calibration_curve_samples,
                hdi_prob=0.95,
                title=f"Calibration plot: {name}",
            )
        else:
            fig2 = plot_calibration(
                y,
                p_mean,
                p=p,
                n_bins=10,
                hdi_prob=0.95,
                n_curve_samples=n_calibration_curve_samples,
                title=f"Calibration plot: {name}",
            )
        fig2.savefig(
            os.path.join(figs_dir, f"{name}_calibration.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig2)

        # (3) Decision curve analysis
        # Stratified 5-fold CV: pool fold-wise test predictions, then one DCA
        if cfg is not None:
            print(f"  [CV DCA] {name} (5-fold, 500 draws/fold)...")
            y_cv, p_cv = run_dca_stratified_kfold_cv(
                X_raw,
                prep.y,
                cfg,
                standardize_indices=standardize_indices,
                n_splits=5,
                draws=500,
                tune=500,
                chains=4,
                random_seed=42,
            )
            fig_dca = plot_decision_curve_analysis(
                y_cv,
                p_cv,
                model_name=name,
                title=f"Decision Curve Analysis (Stratified 5-fold CV): {name}",
            )
        else:
            fig_dca = plot_decision_curve_analysis(
                y,
                p_mean,
                model_name=name,
                title=f"Decision Curve Analysis: {name}",
            )
        fig_dca.savefig(
            os.path.join(figs_dir, f"{name}_decision_curve_analysis.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig_dca)

        # (4) ROC-AUC / PR-AUC (in-notebook style curves)
        roc_auc, pr_auc, fpr, tpr, precision, recall = compute_roc_pr_auc(y, p_mean)

        fig3 = plot_roc_pr_curves(
            y,
            p_mean,
            roc_auc=roc_auc,
            pr_auc=pr_auc,
            fpr=fpr,
            tpr=tpr,
            precision=precision,
            recall=recall,
            title_prefix=name,
        )
        fig3.savefig(
            os.path.join(figs_dir, f"{name}_roc_pr_curves.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig3)

        # (5) Pooled OOF ROC-AUC/AP and separate fold/draw summaries
        row = {"config": name, "ROC_AUC": roc_auc, "PR_AUC": pr_auc}
        if run_cv_roc_pr:
            cfg = next((c for c in configs if c["name"] == name), None)
            if cfg is not None:
                print(f"  [CV ROC/PR] {name} (5-fold, 2000 draws/fold)...")
                (
                    _,
                    _,
                    fpr_cv,
                    tpr_cv,
                    prec_cv,
                    rec_cv,
                    roc_mean_cv,
                    roc_lo,
                    roc_hi,
                    pr_mean_cv,
                    pr_lo,
                    pr_hi,
                    p_oof,
                ) = run_roc_pr_stratified_kfold_cv(
                    X_raw,
                    prep.y,
                    cfg,
                    standardize_indices=standardize_indices,
                    n_splits=5,
                    n_draws_for_auc=2000,
                    draws=500,
                    tune=500,
                    chains=4,
                    random_seed=42,
                    hdi_prob=0.95,
                    return_oof=True,
                )
                fig4 = plot_roc_pr_curves(
                    y,
                    p_oof,
                    roc_auc=roc_mean_cv,
                    pr_auc=pr_mean_cv,
                    fpr=fpr_cv,
                    tpr=tpr_cv,
                    precision=prec_cv,
                    recall=rec_cv,
                    title_prefix=name,
                )
                fig4.savefig(
                    os.path.join(figs_dir, f"{name}_roc_pr_curves_cv.png"),
                    dpi=150,
                    bbox_inches="tight",
                )
                plt.close(fig4)
                row["ROC_AUC_CV"] = roc_mean_cv
                row["ROC_AUC_FOLD_DRAW_HDI_lo"] = roc_lo
                row["ROC_AUC_FOLD_DRAW_HDI_hi"] = roc_hi
                row["AP_CV"] = pr_mean_cv
                row["AP_FOLD_DRAW_HDI_lo"] = pr_lo
                row["AP_FOLD_DRAW_HDI_hi"] = pr_hi
        auc_rows.append(row)

    if auc_rows:
        auc_df = pd.DataFrame(auc_rows)
        auc_path = os.path.join(tables_dir, "posterior_predictive_auc.csv")
        auc_df.to_csv(auc_path, index=False)
        print(f"  Saved: {format_repo_path(auc_path)}")

    print(
        "  Posterior predictive evaluation (curves, calibration, ROC/PR-AUC) complete."
    )
