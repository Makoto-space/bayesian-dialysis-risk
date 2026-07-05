"""
prior_sensitivity.py
- Build prior / model configurations
- Batch sampling across multiple priors
- Aggregate mean, HDI, OR, r_hat, ESS, divergences in one tabular format and save
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import os
import re

import numpy as np
import pandas as pd
import arviz as az

from .bayesian_model import fit_logit_model

_BETA_INDEX_RE = re.compile(r"^beta\[(\d+)\]$")


def build_configs(alpha_mu: float = -4.3) -> List[Dict[str, Any]]:

    return [
        {
            "name": "normal_beta0.5_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "normal",
            "sigma_beta": 0.5,
            "shrinkage": False,
        },
        {
            "name": "normal_beta0.3_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "normal",
            "sigma_beta": 0.3,
            "shrinkage": False,
        },
        {
            "name": "studentt_df3_beta0.5_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "studentt",
            "df_t": 3,
            "sigma_beta": 0.5,
            "shrinkage": False,
        },
        {
            "name": "studentt_df3_beta0.3_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "studentt",
            "df_t": 3,
            "sigma_beta": 0.3,
            "shrinkage": False,
        },
        # α ~ Normal(-4.3, 1), τ ~ HalfNormal(σ=0.5), β ~ Normal(0, τ)
        {
            "name": "shrink_tauHN0.5_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "normal",
            "sigma_beta": 0.5,
            "shrinkage": True,
            "tau_sigma": 0.5,
        },
        # α ~ Normal(-4.3, 1), τ ~ HalfNormal(σ=0.3), β ~ Normal(0, τ)
        {
            "name": "shrink_tauHN0.3_a1.0",
            "alpha_mu": alpha_mu,
            "alpha_sigma": 1.0,
            "prior_family": "normal",
            "sigma_beta": 0.3,
            "shrinkage": True,
            "tau_sigma": 0.3,
        },
    ]


def summarize_idata(
    idata,
    cfg: Dict[str, Any],
    feature_names: Sequence[str],
    *,
    hdi_prob: float = 0.95,
) -> pd.DataFrame:
    """
    Equivalent to the notebook ``summarize_idata`` helper; tolerant to
    small differences in ``az.summary`` column names.
    """
    summ = (
        az.summary(
            idata,
            var_names=(
                ["alpha", "beta", "tau"]
                if "tau" in getattr(idata, "posterior", {})
                else ["alpha", "beta"]
            ),
            hdi_prob=hdi_prob,
            round_to=None,
        )
        .reset_index()
        .rename(columns={"index": "param"})
    )

    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(np.asarray(idata.sample_stats["diverging"]).sum())
    else:
        divergences = np.nan

    summ["config"] = cfg["name"]
    summ["divergences"] = divergences

    # pretty names
    param_pretty = []
    for p in summ["param"].tolist():
        m = _BETA_INDEX_RE.match(p)
        if m:
            j = int(m.group(1))
            param_pretty.append(feature_names[j])
        else:
            param_pretty.append(p)
    summ["param_pretty"] = param_pretty

    # HDI columns
    hdi_cols = [c for c in summ.columns if c.startswith("hdi_")]
    if len(hdi_cols) < 2:
        raise ValueError(
            f"No HDI columns found. Columns from az.summary: {summ.columns.tolist()}"
        )
    hdi_lower = sorted(hdi_cols)[0]
    hdi_upper = sorted(hdi_cols)[-1]

    # OR columns for beta only
    summ["OR_mean"] = np.nan
    summ["OR_hdi_lower"] = np.nan
    summ["OR_hdi_upper"] = np.nan

    is_beta = summ["param"].astype(str).str.startswith("beta[")
    summ.loc[is_beta, "OR_mean"] = np.exp(summ.loc[is_beta, "mean"].astype(float))
    summ.loc[is_beta, "OR_hdi_lower"] = np.exp(
        summ.loc[is_beta, hdi_lower].astype(float)
    )
    summ.loc[is_beta, "OR_hdi_upper"] = np.exp(
        summ.loc[is_beta, hdi_upper].astype(float)
    )

    keep_cols = [
        "config",
        "param",
        "param_pretty",
        "mean",
        hdi_lower,
        hdi_upper,
        "OR_mean",
        "OR_hdi_lower",
        "OR_hdi_upper",
        "r_hat",
        "ess_bulk",
        "ess_tail",
        "divergences",
    ]
    keep_cols = [c for c in keep_cols if c in summ.columns]
    return summ[keep_cols]


def run_prior_sensitivity_suite(
    X: np.ndarray,
    y: np.ndarray,
    configs: Sequence[Dict[str, Any]],
    *,
    feature_names: Optional[Sequence[str]] = None,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_seed: int = 42,
    cores: int = 1,
    out_dir: str = "results/prior_sensitivity_analysis/traces",
    save_results_csv: bool = True,
    results_csv_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Run all ``configs`` in batch and return:

    - ``results_df``: summary table
    - ``idatas``: ``{config_name: InferenceData}``
    - ``models``: ``{config_name: PyMC Model}`` (e.g. for PPC)

    Also saves NetCDF traces under ``out_dir``.
    """
    os.makedirs(out_dir, exist_ok=True)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    n_features = X.shape[1]

    if feature_names is None:
        feature_names = [f"x{i}" for i in range(n_features)]
    if len(feature_names) != n_features:
        raise ValueError("feature_names length must match the number of columns in X.")

    all_rows: List[pd.DataFrame] = []
    idatas: Dict[str, Any] = {}
    models: Dict[str, Any] = {}

    for cfg in configs:
        name = cfg["name"]
        print(f"[RUN] {name}")
        model, idata = fit_logit_model(
            X,
            y,
            cfg,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            cores=cores,
        )

        # save trace
        idata.to_netcdf(os.path.join(out_dir, f"trace_{name}.nc"))

        summ_df = summarize_idata(idata, cfg, feature_names, hdi_prob=0.95)
        all_rows.append(summ_df)

        idatas[name] = idata
        models[name] = model

    results_df = pd.concat(all_rows, ignore_index=True)
    if save_results_csv:
        csv_dir = results_csv_dir if results_csv_dir is not None else out_dir
        os.makedirs(csv_dir, exist_ok=True)
        results_df.to_csv(
            os.path.join(csv_dir, "prior_sensitivity_results.csv"), index=False
        )

    return results_df, idatas, models
