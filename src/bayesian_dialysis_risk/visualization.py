"""Visualization utilities for Bayesian dialysis risk analyses."""

from __future__ import annotations

import os
from os import PathLike
from typing import Any

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bayesian_model import build_logit_model
from .ppc import (
    plot_predictive_positive_count_histogram,
    posterior_predict_proba,
    run_ppc,
    run_prior_predictive,
)
from .utils import format_repo_path

DEFAULT_FIGURES_DIR = "results/prior_sensitivity_analysis/figures"
DEFAULT_TABLES_DIR = "results/prior_sensitivity_analysis/tables"


def run_load_analyses(
    prep: Any,
    idatas: dict,
    configs: list,
    *,
    figures_dir: str | PathLike[str] = DEFAULT_FIGURES_DIR,
    tables_dir: str | PathLike[str] = DEFAULT_TABLES_DIR,
    dpi: int = 150,
) -> None:
    """
    Analyze loaded prior-sensitivity traces and save diagnostic outputs.

    For each config, this function saves posterior probability histograms,
    posterior predictive checks, and ArviZ summary tables.
    """
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    y = np.asarray(prep.y).astype(int)

    for name, idata in idatas.items():
        cfg = next((c for c in configs if c["name"] == name), None)
        if cfg is None:
            continue
        print(f"\n[ANALYZE] {name}")

        p, p_mean = posterior_predict_proba(idata, prep.X)
        print(f"  p_mean.mean(): {float(p_mean.mean()):.6f}")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(p_mean, bins=30, edgecolor="black", alpha=0.7)
        ax.set_xlabel("p (posterior mean per observation)")
        ax.set_ylabel("Count")
        ax.set_title(f"Histogram of p.mean(axis=0): {name}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(figures_dir, f"{name}_hist_p_mean.png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(p.flatten(), bins=50, edgecolor="black", alpha=0.7)
        ax.set_xlabel("p (all posterior samples)")
        ax.set_ylabel("Count")
        ax.set_title(f"Histogram of p.flatten(): {name}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(figures_dir, f"{name}_hist_p_flatten.png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(
            p_mean[y == 0],
            bins=30,
            alpha=0.6,
            label="y=0",
            color="blue",
            edgecolor="black",
        )
        ax.hist(
            p_mean[y == 1],
            bins=30,
            alpha=0.6,
            label="y=1",
            color="orange",
            edgecolor="black",
        )
        ax.set_xlabel("p_mean (posterior mean per observation)")
        ax.set_ylabel("Count")
        ax.set_title(f"Histogram of p_mean by class: {name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(figures_dir, f"{name}_hist_p_mean_by_class.png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

        model = build_logit_model(prep.X, prep.y, cfg)
        ppc = run_ppc(model, idata, random_seed=42)
        fig = plot_predictive_positive_count_histogram(
            ppc,
            prep.y,
            group="posterior_predictive",
            var_name="y_obs",
            title=f"PPC: {name}",
        )
        fig.savefig(
            os.path.join(figures_dir, f"{name}_ppc.png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

        summ = az.summary(idata, var_names=["alpha", "beta"], hdi_prob=0.95)
        summ.to_csv(os.path.join(tables_dir, f"{name}_summary.csv"))

        figures_repo_dir = format_repo_path(figures_dir)
        tables_repo_dir = format_repo_path(tables_dir)

        print(
            f"  Saved files to:\n"
            f"{figures_repo_dir}/{name}_hist_p_mean.png\n"
            f"{figures_repo_dir}/{name}_hist_p_flatten.png\n"
            f"{figures_repo_dir}/{name}_hist_p_mean_by_class.png\n"
            f"{figures_repo_dir}/{name}_ppc.png\n "
            f"{tables_repo_dir}/{name}_summary.cv"
        )


def plot_OR_mean_hdi(
    results_df: pd.DataFrame,
    *,
    per_config: bool = False,
    figures_dir: str | PathLike[str] = DEFAULT_FIGURES_DIR,
    dpi: int = 150,
) -> None:
    """
    Plot OR_mean with OR_hdi_lower / OR_hdi_upper and save under figures/.

    Args:
        results_df: Summary table containing config, param_pretty, OR_mean,
            OR_hdi_lower, and OR_hdi_upper columns.
        per_config: If True, save one ``{config}_OR_mean_hdi.png`` per config.
            If False, save a single ``prior_sensitivity_OR_mean_hdi.png``.
        figures_dir: Directory where figure files are saved.
        dpi: Output image resolution.
    """
    os.makedirs(figures_dir, exist_ok=True)
    df = results_df.dropna(subset=["OR_mean"]).copy()
    if df.empty:
        print("  [SKIP] No OR_mean rows to plot")
        return

    configs = df["config"].unique()
    param_order = sorted(df["param_pretty"].unique())
    param_to_idx = {p: i for i, p in enumerate(param_order)}

    def _plot_one(ax, subset: pd.DataFrame, config: str, color: str) -> None:
        """Plot one config's OR error bars on ``ax``."""
        sub = subset.copy()
        sub["x_idx"] = sub["param_pretty"].map(param_to_idx)
        sub = sub.dropna(subset=["x_idx", "OR_mean"])
        if sub.empty:
            return
        x_pos = sub["x_idx"].values
        yerr_lo = sub["OR_mean"].values - sub["OR_hdi_lower"].values
        yerr_hi = sub["OR_hdi_upper"].values - sub["OR_mean"].values
        ax.errorbar(
            x_pos,
            sub["OR_mean"].values,
            yerr=[yerr_lo, yerr_hi],
            fmt="o",
            label=config,
            color=color,
            capsize=3,
            capthick=1,
        )

    if per_config:
        colors = plt.cm.tab10(np.linspace(0, 1, len(configs)))
        for i, config in enumerate(configs):
            subset = df[df["config"] == config]
            if subset.empty:
                continue
            fig, ax = plt.subplots(figsize=(10, 6))
            _plot_one(ax, subset, config, colors[i])
            ax.set_xticks(np.arange(len(param_order)))
            ax.set_xticklabels(param_order, rotation=45, ha="right")
            ax.set_ylabel("OR (Odds Ratio)")
            ax.set_title(f"OR_mean with 95% HDI: {config}")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.axhline(y=1, color="gray", linestyle="--", alpha=0.7)
            fig.tight_layout()
            out_path = os.path.join(figures_dir, f"{config}_OR_mean_hdi.png")
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {format_repo_path(out_path)}")
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(configs)))
        config_color = dict(zip(configs, colors))
        n_configs = len(configs)
        bar_width = 0.8 / n_configs

        for i, config in enumerate(configs):
            subset = df[df["config"] == config].copy()
            subset["x_idx"] = subset["param_pretty"].map(param_to_idx)
            subset = subset.dropna(subset=["x_idx", "OR_mean"])
            if subset.empty:
                continue
            x_offset = (i - (n_configs - 1) / 2) * bar_width
            subset["x_pos"] = subset["x_idx"].values + x_offset
            yerr_lo = subset["OR_mean"].values - subset["OR_hdi_lower"].values
            yerr_hi = subset["OR_hdi_upper"].values - subset["OR_mean"].values
            ax.errorbar(
                subset["x_pos"].values,
                subset["OR_mean"].values,
                yerr=[yerr_lo, yerr_hi],
                fmt="o",
                label=config,
                color=config_color[config],
                capsize=3,
                capthick=1,
            )

        ax.set_xticks(np.arange(len(param_order)))
        ax.set_xticklabels(param_order, rotation=45, ha="right")
        ax.set_ylabel("OR (Odds Ratio)")
        ax.set_title("Prior Sensitivity: OR_mean with 95% HDI")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.axhline(y=1, color="gray", linestyle="--", alpha=0.7)
        fig.tight_layout()
        out_path = os.path.join(figures_dir, "prior_sensitivity_OR_mean_hdi.png")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {format_repo_path(out_path)}")


def run_prior_predictive_checks(
    prep: Any,
    configs: list,
    *,
    draws: int = 500,
    figures_dir: str | PathLike[str] = DEFAULT_FIGURES_DIR,
    dpi: int = 150,
) -> None:
    """Run prior predictive checks and save replicated y=1 count histograms."""
    os.makedirs(figures_dir, exist_ok=True)
    y = np.asarray(prep.y).astype(int)

    for cfg in configs:
        name = cfg["name"]
        print(f"[Prior Predictive] {name}")
        model = build_logit_model(prep.X, prep.y, cfg)
        idata_prior = run_prior_predictive(model, draws=draws, random_seed=42)
        fig = plot_predictive_positive_count_histogram(
            idata_prior,
            y,
            group="prior_predictive",
            var_name="y_obs",
            title=f"Prior Predictive Check: {name}",
        )
        out_path = os.path.join(figures_dir, f"{name}_prior_predictive.png")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {format_repo_path(out_path)}")
    print(
        f"  Prior predictive checks done: {format_repo_path(figures_dir)}"
        "/*_prior_predictive.png"
    )


def plot_all_trace_plots(
    idatas: dict,
    config_names: list,
    *,
    figures_dir: str | PathLike[str] = DEFAULT_FIGURES_DIR,
    dpi: int = 150,
) -> None:
    """Save ArviZ trace plots for every config under ``figures_dir``."""
    os.makedirs(figures_dir, exist_ok=True)
    for name in config_names:
        if name not in idatas:
            print(f"[SKIP] No trace for: {name}")
            continue
        az.plot_trace(idatas[name])
        fig = plt.gcf()
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.suptitle(f"Trace plot: {name}", fontsize=14, y=0.98)
        fig.savefig(
            os.path.join(figures_dir, f"trace_{name}.png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)
    print(f"  Saved: {format_repo_path(figures_dir)}/trace_*.png")
