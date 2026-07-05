"""
run_prior_sensitivity_analysis.py
Run low-draw MCMC for comparison of different prior configurations and write
all figures and tables under ``results/prior_sensitivity_analysis``.

MCMC settings: draws=1000, tune=1000, target_accept=0.9, chains=4, cores=4

If the --load argument is provided, the script skips MCMC and loads existing traces
from the specified directory (TRACES_DIR by default).
If --load is not provided, the script runs MCMC and saves traces to TRACES_DIR.

Examples:
  python scripts/run_prior_sensitivity_analysis.py
  python scripts/run_prior_sensitivity_analysis.py --load
  python scripts/run_prior_sensitivity_analysis.py --load
    results/prior_sensitivity_analysis/traces
"""

from __future__ import annotations
from pathlib import Path
import argparse
import os

import arviz as az
import pandas as pd

from bayesian_dialysis_risk.utils import find_project_root
from bayesian_dialysis_risk.preprocess import preprocess_pipeline
from bayesian_dialysis_risk.prior_sensitivity import (
    build_configs,
    run_prior_sensitivity_suite,
)
from bayesian_dialysis_risk.visualization import (
    run_load_analyses,
    plot_OR_mean_hdi,
    plot_all_trace_plots,
    run_prior_predictive_checks,
)

PROJECT_ROOT = find_project_root()

# Output under results/prior_sensitivity_analysis/
PRIOR_SENS_ANALYSIS_DIR = PROJECT_ROOT / "results" / "prior_sensitivity_analysis"
FIGS_DIR = PRIOR_SENS_ANALYSIS_DIR / "figures"
TABLES_DIR = PRIOR_SENS_ANALYSIS_DIR / "tables"
TRACES_DIR = PRIOR_SENS_ANALYSIS_DIR / "traces"

MCMC_SETTINGS = {
    "draws": 1000,
    "tune": 1000,
    "target_accept": 0.9,
    "chains": 4,
    "cores": 4,
    "random_seed": 42,
}


def main(load_from: str | None = None):
    """
    Args:
        load_from: Directory of existing traces. When set, skip MCMC;
        only build trace and OR plots from disk.
    """
    file_path = PROJECT_ROOT / "data" / "raw" / "kidney_disease_dataset.csv"
    prep = preprocess_pipeline(file_path)

    out_dir = load_from or TRACES_DIR
    configs = build_configs(alpha_mu=-4.3)
    config_names = [c["name"] for c in configs]

    if load_from:
        # Load traces from disk and analyze loaded configs
        print(f"[LOAD] from {out_dir}")
        idatas = {}
        for cfg_name in config_names:
            trace_path = Path(out_dir) / f"trace_{cfg_name}.nc"
            if os.path.exists(trace_path):
                idatas[cfg_name] = az.from_netcdf(trace_path)
                print(f"  loaded: {cfg_name}")
            else:
                print(f"  [SKIP] No trace file: {trace_path}")
        if not idatas:
            raise FileNotFoundError(
                f"No traces could be loaded. Ensure trace_*.nc exists under: {out_dir}"
            )
        # Additional posterior analyses -> figures/ and tables/
        run_load_analyses(
            prep,
            idatas,
            configs,
            figures_dir=FIGS_DIR,
            tables_dir=TABLES_DIR,
        )
        # Prior predictive for all configs -> figures/
        run_prior_predictive_checks(prep, configs, figures_dir=FIGS_DIR)
        # Trace plots -> figures/
        plot_all_trace_plots(idatas, config_names, figures_dir=FIGS_DIR)
        # OR plot if prior_sensitivity_results.csv exists (prefer TABLES_DIR,
        # else out_dir)
        results_csv = TABLES_DIR / "prior_sensitivity_results.csv"
        if not os.path.exists(results_csv):
            results_csv = os.path.join(out_dir, "prior_sensitivity_results.csv")
        if os.path.exists(results_csv):
            results_df = pd.read_csv(results_csv)
            plot_OR_mean_hdi(results_df, figures_dir=FIGS_DIR)
        return

    # Default: MCMC -> trace plots -> tables -> OR figure
    results_df, idatas, _models = run_prior_sensitivity_suite(
        prep.X,
        prep.y,
        configs,
        feature_names=prep.feature_names,
        out_dir=TRACES_DIR,
        results_csv_dir=TABLES_DIR,
        **MCMC_SETTINGS,
    )

    # Additional posterior analyses -> figures/ and tables/
    run_load_analyses(
        prep,
        idatas,
        configs,
        figures_dir=FIGS_DIR,
        tables_dir=TABLES_DIR,
    )
    # Prior predictive for all configs -> figures/
    run_prior_predictive_checks(prep, configs, figures_dir=FIGS_DIR)
    # Trace plots for all configs -> figures/
    plot_all_trace_plots(idatas, config_names, figures_dir=FIGS_DIR)
    # OR_mean / HDI figure -> figures/
    plot_OR_mean_hdi(results_df, figures_dir=FIGS_DIR)
    print(
        "\n[DONE] MCMC, posterior analyses, prior predictive checks, "
        "trace plots, and OR figures are saved."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Bayesian logistic regression: prior sensitivity analysis "
            "(MCMC or --load traces)."
        )
    )
    parser.add_argument(
        "--load",
        nargs="?",
        const=str(TRACES_DIR),
        default=None,
        metavar="DIR",
        help=(
            "Directory of existing traces. If --load is provided without DIR, "
            "the default TRACES_DIR is used. Skips MCMC when set."
        ),
    )
    args = parser.parse_args()
    main(load_from=args.load)
