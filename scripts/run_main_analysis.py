"""
run_main_analysis.py
Run higher-draw MCMC for configs chosen in prior sensitivity analysis and write
all figures and tables under ``results/main_analysis``.

MCMC settings: draws=4000, tune=4000, target_accept=0.92, chains=6, cores=6

Examples:
  python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0,normal_beta0.5_a1.0
  python scripts/run_main_analysis.py --configs all
"""

from __future__ import annotations

import argparse
import pandas as pd

from bayesian_dialysis_risk.utils import find_project_root, format_repo_path
from bayesian_dialysis_risk.preprocess import preprocess_pipeline
from bayesian_dialysis_risk.prior_sensitivity import (
    build_configs,
    run_prior_sensitivity_suite,
)
from bayesian_dialysis_risk.ppc import run_posterior_predictive_evaluation

# Reuse plotting helpers from run_prior_sensitivity_analysis
# (output paths patched below)
import run_prior_sensitivity_analysis as ra

PROJECT_ROOT = find_project_root()

# Output under results/main_analysis/
MAIN_ANALYSIS_DIR = PROJECT_ROOT / "results" / "main_analysis"
MAIN_ANALYSIS_FIGURES_DIR = MAIN_ANALYSIS_DIR / "figures"
MAIN_ANALYSIS_TABLES_DIR = MAIN_ANALYSIS_DIR / "tables"
MAIN_ANALYSIS_TRACES_DIR = MAIN_ANALYSIS_DIR / "traces"

MCMC_SETTINGS = {
    "draws": 4000,
    "tune": 4000,
    "target_accept": 0.92,
    "chains": 6,
    "cores": 6,
    "random_seed": 42,
}


def main(configs_arg: str, *, all_calibration_curves: bool = False) -> None:
    """
    Args:
        configs_arg: Comma-separated config names, or ``all``.
    """
    file_path = "data/raw/kidney_disease_dataset.csv"
    prep = preprocess_pipeline(file_path)
    all_configs = build_configs()  # alpha_mu=-4.3
    all_config_names = [c["name"] for c in all_configs]

    # Restrict to configs listed in --configs
    if configs_arg.strip().lower() == "all":
        configs = all_configs
    else:
        selected_names = [s.strip() for s in configs_arg.split(",") if s.strip()]
        configs = [c for c in all_configs if c["name"] in selected_names]
        not_found = [n for n in selected_names if n not in all_config_names]
        if not_found:
            raise ValueError(
                f"Unknown config name(s): {not_found}. Valid: {all_config_names}"
            )
    config_names = [c["name"] for c in configs]

    # Create directories if they don't exist
    for directory in [
        MAIN_ANALYSIS_DIR,
        MAIN_ANALYSIS_FIGURES_DIR,
        MAIN_ANALYSIS_TABLES_DIR,
        MAIN_ANALYSIS_TRACES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    print(f"[MAIN ANALYSIS] configs: {config_names}")
    print(f"[MAIN ANALYSIS] MCMC settings: {MCMC_SETTINGS}")

    # MCMC with increased draws; do not write prior_sensitivity_results.csv here
    results_df, idatas, models = run_prior_sensitivity_suite(
        prep.X,
        prep.y,
        configs,
        feature_names=prep.feature_names,
        out_dir=MAIN_ANALYSIS_TRACES_DIR,
        save_results_csv=False,
        **MCMC_SETTINGS,
    )

    # 1. Trace plots → results/main_analysis/figures/
    ra.plot_all_trace_plots(idatas, config_names, figures_dir=MAIN_ANALYSIS_FIGURES_DIR)

    # 2. OR plots → results/main_analysis/figures/{config}_OR_mean_hdi.png
    ra.plot_OR_mean_hdi(
        results_df, per_config=True, figures_dir=MAIN_ANALYSIS_FIGURES_DIR
    )

    # 2b. Per-config performance table → results/main_analysis/tables/
    # {config}_performance_results.csv
    for name in config_names:
        cfg_df = results_df[results_df["config"] == name]
        if not cfg_df.empty:
            out_path = MAIN_ANALYSIS_TABLES_DIR / f"{name}_performance_results.csv"
            cfg_df.to_csv(out_path, index=False)
            print(f"  Saved: {format_repo_path(out_path)}")

    # 3. Histograms, PPC, per-config summaries → results/main_analysis/
    ra.run_load_analyses(
        prep,
        idatas,
        configs,
        figures_dir=MAIN_ANALYSIS_FIGURES_DIR,
        tables_dir=MAIN_ANALYSIS_TABLES_DIR,
    )

    # 4. Posterior predictive evaluation (GFR curve, calibration, ROC/PR-AUC)
    df_raw = pd.read_csv(file_path)
    n_cal_curves = None if all_calibration_curves else 2000
    run_posterior_predictive_evaluation(
        prep,
        idatas,
        config_names,
        configs=configs,
        df_raw=df_raw,
        figs_dir=MAIN_ANALYSIS_FIGURES_DIR,
        tables_dir=MAIN_ANALYSIS_TABLES_DIR,
        n_calibration_curve_samples=n_cal_curves,
        run_cv_roc_pr=True,
    )

    print("\n[DONE] All figures and tables saved under results/main_analysis/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Main analysis: higher-draw MCMC for selected prior configs."
    )
    parser.add_argument(
        "--configs",
        metavar="CONFIGS",
        required=True,
        help="Configs: comma-separated names or 'all'. Example: "
        "normal_beta0.3_a1.0,normal_beta0.5_a1.0",
    )
    parser.add_argument(
        "--all-calibration-curves",
        action="store_true",
        help="Draw calibration curves for every posterior draw (default: 2000). Slow.",
    )
    args = parser.parse_args()
    main(configs_arg=args.configs, all_calibration_curves=args.all_calibration_curves)
