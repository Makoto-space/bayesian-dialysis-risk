from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt


def plot_target_distribution(
    y: pd.Series,
    config: Mapping[str, Any],
) -> Figure:
    """Plot target class counts and return the figure."""
    fig, ax = plt.subplots(
        figsize=config["plots"]["figsize_small"],
        dpi=config["plots"]["dpi"],
    )
    y.value_counts().sort_index().plot(
        kind="bar",
        ax=ax,
        color=config["plots"]["target_count_color"],
    )
    ax.set_title("Target distribution")
    ax.set_xlabel(config["columns"]["target"])
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    return fig


def plot_confusion_matrix_result(
    cm: np.ndarray,
    config: Mapping[str, Any],
) -> Figure:
    """Plot a confusion matrix from computed results and return the figure."""
    fig, ax = plt.subplots(
        figsize=config["plots"]["figsize_small"],
        dpi=config["plots"]["dpi"],
    )
    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion matrix")

    fig.tight_layout()

    return fig


def plot_roc_curve_result(
    y_test: ArrayLike,
    y_proba: ArrayLike,
    config: Mapping[str, Any],
) -> Figure:
    """Plot ROC curve and AUC and return the figure."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_value = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(
        figsize=config["plots"]["figsize_small"],
        dpi=config["plots"]["dpi"],
    )
    ax.plot(fpr, tpr, label=f"{config['plots']['roc_label']} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_title("ROC curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()

    fig.tight_layout()

    return fig


def plot_ranked_barh(
    coef_df: pd.DataFrame,
    value_col: str,
    title: str,
    xlabel: str,
    color: str | None,
    config: Mapping[str, Any],
) -> Figure:
    """Plot top-ranked coefficients or odds ratios and return the figure."""
    max_features = config["plots"]["max_features_to_plot"]
    plot_df = coef_df.head(max_features).sort_values(value_col, ascending=True)

    fig, ax = plt.subplots(
        figsize=config["plots"]["figsize_tall"],
        dpi=config["plots"]["dpi"],
    )
    ax.barh(plot_df["feature"], plot_df[value_col], color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Feature")

    fig.tight_layout()

    return fig
