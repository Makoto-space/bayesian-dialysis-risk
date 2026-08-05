# Bayesian Dialysis Risk Prediction

[![CI](https://github.com/Makoto-space/bayesian-dialysis-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Makoto-space/bayesian-dialysis-risk/actions/workflows/ci.yml)

**Dialysis risk prediction using MCMC Bayesian logistic regression**

This repository estimates dialysis transition risk among patients with chronic kidney disease (CKD) using Bayesian logistic regression with PyMC (NUTS). The dataset has a low-event structure, with 31 dialysis transition events among 2,304 patients. JAX / NumPyro sampling is also available as an optional dependency. The project implements a reproducible Bayesian analysis pipeline for imbalanced, low-event medical data, including prior selection, prior sensitivity analysis, high-quality MCMC sampling, posterior evaluation, and model performance assessment.

> Japanese version: [README.ja.md](README.ja.md)

---

## 📌 Project objectives

- Implement Bayesian inference suitable for low-event medical data
- Assess robustness through prior sensitivity analysis
- Obtain stable posterior estimates using MCMC (NUTS)
- Visualize predictive performance and model fit
- Provide a reproducible directory structure and script-based workflow

---

## 📁 Dataset

This analysis uses the following Kaggle dataset:

- [Kidney Disease Risk Dataset](https://www.kaggle.com/datasets/miadul/kidney-disease-risk-dataset)

After downloading the dataset, place the CSV file as follows:

```text
data/raw/kidney_disease_dataset.csv
```

---

## 🧭 Analysis workflow (Bayesian Workflow)

This repository follows a two-stage Bayesian workflow. For details, see `reports/ckd-bayesian-analysis-report.en.md`.

### Stage 1: Prior predictive checks and prior sensitivity analysis

Six prior specifications (Normal / Student-t / shrinkage) are compared to assess robustness and convergence of parameter estimation.

**Command**: `python scripts/run_prior_sensitivity_analysis.py`

**Default MCMC settings**: draws=1000, tune=1000, chains=4, cores=4, target_accept=0.9

**Outputs** (`results/prior_sensitivity_analysis/`):

- Prior predictive checks
- Posterior samples (`trace_*.nc`)
- Trace plots
- Odds ratio plot (`prior_sensitivity_OR_mean_hdi.png`)
- Integrated summary table (`tables/prior_sensitivity_results.csv`) generated only when MCMC is run
- Histogram of posterior mean predicted probabilities (`p_mean`)
- Histogram of all posterior predictive probability samples (`p.flatten`)
- Class-wise `p_mean` histograms
- Posterior predictive checks
- ArviZ summary for each config (`tables/{config}_summary.csv`)

Note: MCMC trace files (`trace_*.nc`) are large files generated during local execution and are not included in the GitHub repository. Run the scripts above to regenerate them when needed.

**Reanalysis from existing traces only** (skip MCMC):

```bash
python scripts/run_prior_sensitivity_analysis.py --load
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces
```

With `--load`, figures and `{config}_summary.csv` files are regenerated. `prior_sensitivity_results.csv` is only loaded from a previous MCMC run; if it is not available, the combined odds ratio plot is skipped.

### Stage 2: Main analysis

The selected prior configuration from the prior sensitivity analysis is used for the final high-quality MCMC analysis.

**Command**: `python scripts/run_main_analysis.py --configs <config_name>`

**MCMC settings**: draws=4000, tune=4000, chains=6, cores=6, target_accept=0.92

**Outputs** (`results/main_analysis/`):

- Posterior samples
- Trace plots
- Odds ratio plot for each config (`{config}_OR_mean_hdi.png`)
- Performance summary for each config (`tables/{config}_performance_results.csv`)
- Histograms of posterior mean predicted probabilities (`p_mean`), all posterior probability samples (`p.flatten`), and class-wise `p_mean`
- Posterior predictive checks
- Posterior predictive curve along GFR
- Calibration plot using stratified 5-fold cross-validation; by default, up to 2,000 curves are drawn
- Decision Curve Analysis using stratified 5-fold cross-validation
- ROC / PR curves using stratified 5-fold cross-validation
- Summary table including posterior distributions of coefficients (`tables/{config}_summary.csv`)

---

## 🛠 Environment setup

This project was primarily developed and validated in a WSL2 Ubuntu environment with Python 3.11 using conda.

The `venv + pip` setup is provided as a lightweight option for basic package installation, editable install, import checks, and pytest checks. For full MCMC sampling with PyMC, JAX, and NumPyro, the validated conda environment is recommended.

### Conda (recommended)

From the repository root in a WSL Ubuntu terminal, run:

```bash
conda env create -f environment.yml
conda activate pymc-jax  # match the name defined in environment.yml

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### venv + pip (lightweight setup)

#### WSL / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If you want to install JAX / NumPyro using pip only, use:

```bash
python -m pip install -e ".[dev,jax]"
```

For full MCMC execution, however, the validated conda environment is recommended.

#### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Running notebooks in JupyterLab

If you only want to view the notebooks, you can inspect them directly on GitHub or open them in JupyterLab. To rerun the notebooks, use the conda environment `pymc-jax` as the Jupyter kernel.

```bash
conda activate pymc-jax

python -m ipykernel install --user \
  --name pymc-jax \
  --display-name "Python (pymc-jax)"

jupyter lab
```

After opening a notebook, select `Python (pymc-jax)` as the kernel.

---

## 🧪 How to run

```bash
# 1. Prior sensitivity analysis (run MCMC)
python scripts/run_prior_sensitivity_analysis.py

# 1b. Regenerate figures and tables from existing traces only (skip MCMC)
python scripts/run_prior_sensitivity_analysis.py --load
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces

# 2. Main analysis with the selected prior config
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0
python scripts/run_main_analysis.py --configs all
# Draw all posterior calibration curves (heavy): --all-calibration-curves
```

Run all commands from the project root directory, where `README.md` is located, using the form `python scripts/run_xxx.py`. Input data under `data/` and outputs under `results/` are resolved relative to the project root. Before running scripts or notebooks, install the package with `python -m pip install -e ".[dev]"` in the target environment.

**Tests (optional)**

After installing development dependencies, run tests from the project root:

```bash
python -m pytest
# Examples: tests/test_standardize_numeric.py, tests/test_detect_categorical_candidates.py,
#           tests/test_roc.py, tests/test_plot_calibration.py, tests/test_compute_net_benefit.py
```

---

## 📓 Notebooks

For interactive analysis, use the notebooks in `notebooks/`. All three notebooks centralize notebook-specific settings in an initial `CONFIG` block, while reusable logic is imported from `src/bayesian_dialysis_risk/`. The project root is automatically detected using `find_project_root()` from `utils`.

| File | Description | Main package modules | Default output directory |
|------|-------------|----------------------|--------------------------|
| `01_eda.ipynb` | Exploratory data analysis: data structure, descriptive statistics, distributions, binary variable counts, correlations, and target-group comparisons | `utils`, `preprocess` | `results/eda_logistic_regression/` |
| `02_logistic.ipynb` | Frequentist logistic regression: stratified split, preprocessing pipeline, discrimination performance, coefficients, and odds ratios | `utils`, `preprocess`, `sklearn_model`, `evaluation`, `classification_plotting` | `results/eda_logistic_regression/` |
| `03_bayesian_logistic.ipynb` | Bayesian logistic regression, prior sensitivity, prior/posterior predictive checks, calibration, DCA, ROC, and PR curves | `utils`, `preprocess`, `bayesian_model`, `prior_sensitivity`, `ppc`, `visualization` | Prior sensitivity: `results/prior_sensitivity_analysis/`; main analysis: `results/main_analysis/` |

**Notebook design notes**

- Imports are consolidated at the beginning of each notebook; `03_bayesian_logistic.ipynb` keeps all MCMC-related imports in a single cell
- EDA-specific plotting utilities such as histograms and correlation heatmaps are kept inside `01_eda.ipynb`
- The preprocessing pipeline in `02_logistic.ipynb` uses `preprocess.build_preprocessor` through `sklearn_model.build_model_pipeline`
- `03_bayesian_logistic.ipynb` follows the same workflow as `run_prior_sensitivity_analysis.py` and `run_main_analysis.py`

---

## Using scripts

This project provides scripts that reproduce the notebook workflow.

| Script | Description |
|--------|-------------|
| `run_prior_sensitivity_analysis.py` | Prior sensitivity analysis. Runs MCMC, or regenerates figures and tables from existing traces with `--load`. Outputs prior/posterior predictive checks, trace plots, odds ratio plots, posterior probability histograms, PPC, summaries, and related results to `results/prior_sensitivity_analysis/` |
| `run_main_analysis.py --configs <config_name>` | Main analysis with high-quality MCMC settings (draws=4000, chains=6). For the selected config, outputs traces, odds ratio plots, histograms, PPC, `performance_results.csv`, posterior predictive evaluation, GFR curves, calibration, DCA, and ROC/PR-AUC. Use `--all-calibration-curves` to draw all calibration curves |

Visualization logic is centralized in `src/bayesian_dialysis_risk/visualization.py`. `run_main_analysis.py` explicitly passes `figures_dir` and `tables_dir` and saves outputs under `results/main_analysis/`.

```bash
# Examples from the project root
python scripts/run_prior_sensitivity_analysis.py
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0
python scripts/run_main_analysis.py --configs all
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0 --all-calibration-curves
```

---

## Prior configurations (`build_configs`)

| Name | Description |
|------|-------------|
| `normal_beta0.5_a1.0` | α ~ Normal(-4.3, 1), β ~ Normal(0, 0.5) |
| `normal_beta0.3_a1.0` | α ~ Normal(-4.3, 1), β ~ Normal(0, 0.3) |
| `studentt_df3_beta0.5_a1.0` | α ~ Normal(-4.3, 1), β ~ Student-t(df=3, σ=0.5) |
| `studentt_df3_beta0.3_a1.0` | α ~ Normal(-4.3, 1), β ~ Student-t(df=3, σ=0.3) |
| `shrink_tauHN0.5_a1.0` | α ~ Normal(-4.3, 1), τ ~ HalfNormal(0.5), β ~ Normal(0, τ) |
| `shrink_tauHN0.3_a1.0` | α ~ Normal(-4.3, 1), τ ~ HalfNormal(0.3), β ~ Normal(0, τ) |

---

## Modules (`src/bayesian_dialysis_risk/`)

| Module | Description |
|--------|-------------|
| `preprocess` | Preprocessing for tabular data, including `load_dataset`, `standardize_numeric`, `detect_categorical_candidates`, `prepare_features_and_target`, `infer_feature_columns`, `build_preprocessor`, and `preprocess_pipeline` |
| `bayesian_model` | PyMC Bayesian logistic regression: `build_logit_model`, `fit_logit_model` |
| `sklearn_model` | scikit-learn pipeline: `build_model_pipeline`, `extract_logistic_coefficients` |
| `evaluation` | Frequentist model evaluation: `evaluate_classifier`, classification report, confusion matrix, and ROC-AUC |
| `classification_plotting` | Plotting utilities for frequentist models: target distribution, confusion matrix, ROC, coefficient and odds-ratio bar plots |
| `prior_sensitivity` | Prior sensitivity analysis: `build_configs`, `run_prior_sensitivity_suite`, `summarize_idata` |
| `visualization` | Bayesian diagnostic visualization: `run_load_analyses`, `plot_OR_mean_hdi`, `plot_all_trace_plots`, `run_prior_predictive_checks` |
| `utils` | Project root detection (`find_project_root`) and repository-relative path formatting (`format_repo_path`) |
| `ppc` | Prior/posterior predictive checks, posterior predictive probabilities, calibration, DCA, ROC/PR, and batch evaluation |

The package-level `__init__.py` exports `preprocess_pipeline` and `detect_categorical_candidates`.

### Main features of the `preprocess` module

- **Data loading and validation**: `load_dataset`, `validate_columns`, `validate_target_column`
- **Feature splitting for frequentist models**: `prepare_features_and_target`, `infer_feature_columns`, `build_preprocessor`
- **Standardization and categorical candidate detection**: `standardize_numeric`, `detect_categorical_candidates`
- **Script-oriented preprocessing pipeline**: `preprocess_pipeline`, `make_design_matrix` returning a `PreprocessResult`
- **EDA helpers**: `summarize_binary_columns`, `get_target_group`

### `sklearn_model` / `evaluation` / `classification_plotting`

- **sklearn_model**: `build_model_pipeline`, combining `preprocess.build_preprocessor` and `LogisticRegression`; `extract_logistic_coefficients`
- **evaluation**: `evaluate_classifier`, returning a dictionary that includes a classification report, confusion matrix, and ROC-AUC
- **classification_plotting**: `plot_target_distribution`, `plot_confusion_matrix_result`, `plot_roc_curve_result`, `plot_ranked_barh`

### Main features of the `ppc` module

- **Posterior predictive checks**: `run_ppc`, `plot_ppc_histogram`, `plot_predictive_positive_count_histogram`, `attach_ppc`
- **Prior predictive checks**: `run_prior_predictive`, `plot_prior_predictive_histogram`
- **Posterior predictive probabilities**: `posterior_predict_proba`
- **Posterior predictive curve along GFR**: `plot_posterior_predictive_curve_by_gfr`
- **Calibration**: `plot_calibration`, `run_calibration_stratified_kfold_cv`
- **Decision Curve Analysis**: `plot_decision_curve_analysis`, `run_dca_stratified_kfold_cv`, with helpers `compute_net_benefit` and `compute_net_benefit_treat_all`
- **ROC/PR**: `compute_roc_pr_auc`, `plot_roc_pr_curves`, `plot_roc_pr_curves_with_hdi`, `run_roc_pr_stratified_kfold_cv`
- **Batch evaluation**: `run_posterior_predictive_evaluation`

### Main features of the `visualization` module

- **Batch posterior diagnostic outputs**: `run_load_analyses`, including `p_mean`, `p.flatten`, class-wise histograms, PPC, and `{config}_summary.csv`
- **Odds ratio visualization**: `plot_OR_mean_hdi`, either combined across configs or config-wise with `per_config=True`
- **Trace plots**: `plot_all_trace_plots`
- **Prior predictive checks**: `run_prior_predictive_checks`

---

## 📂 Directory structure

### Folder tree

```text
bayesian-dialysis-risk/
├── data/
│   ├── raw/              # Input data (kidney_disease_dataset.csv)
├── notebooks/            # Jupyter notebooks for analysis and visualization
│   ├── 01_eda.ipynb
│   ├── 02_logistic.ipynb
│   └── 03_bayesian_logistic.ipynb
├── reports/              # Reports (Markdown, PDF)
│   ├── ckd-bayesian-analysis-report.en.md
│   ├── ckd-bayesian-analysis-report.en.pdf
│   ├── ckd-bayesian-analysis-report.ja.md
│   └── ckd-bayesian-analysis-report.ja.pdf
├── docs/                 # Static project site (GitHub Pages)
│   └── index.html        # Project overview and analysis results
├── results/              # Output results
│   ├── eda_logistic_regression/  # EDA and frequentist logistic regression (01_eda / 02_logistic)
│   │   ├── figures/
│   │   └── tables/
│   ├── main_analysis/    # Main analysis outputs (run_main_analysis.py / 03_bayesian_logistic main analysis)
│   │   ├── figures/      # Figures such as GFR curve, calibration, DCA, ROC/PR
│   │   ├── tables/       # Tables such as summary and performance_results
│   │   └── traces/       # MCMC traces (trace_*.nc; locally generated and not tracked by Git)
│   └── prior_sensitivity_analysis/  # Prior sensitivity analysis outputs
│       ├── figures/      # Figures such as traces, histograms, PPC, and OR plots
│       ├── tables/       # Tables such as prior_sensitivity_results.csv and {config}_summary.csv
│       └── traces/       # MCMC traces (trace_*.nc; locally generated and not tracked by Git)
├── scripts/              # Execution scripts
│   ├── run_main_analysis.py
│   └── run_prior_sensitivity_analysis.py
├── src/
│   └── bayesian_dialysis_risk/  # Package source code
│       ├── __init__.py
│       ├── bayesian_model.py      # PyMC Bayesian logistic regression
│       ├── sklearn_model.py       # scikit-learn pipeline
│       ├── evaluation.py          # Frequentist model evaluation
│       ├── classification_plotting.py
│       ├── preprocess.py
│       ├── prior_sensitivity.py
│       ├── visualization.py
│       ├── utils.py
│       └── ppc.py
├── tests/                # pytest tests for preprocess, ppc, calibration, and related functions
├── pyproject.toml        # pip package metadata, optional dependencies, and tool settings
├── environment.yml       # Conda environment definition
├── LICENSE
├── README.md
└── README.ja.md
```

---

## 📄 Reports

A summary of the background, methods, and results is available in the [English report (Markdown)](reports/ckd-bayesian-analysis-report.en.md).

The PDF version can be downloaded here: [English report (PDF)](reports/ckd-bayesian-analysis-report.en.pdf?raw=1).

Japanese reports are also available:

- [Japanese report (Markdown)](reports/ckd-bayesian-analysis-report.ja.md)
- [Japanese report (PDF)](reports/ckd-bayesian-analysis-report.ja.pdf?raw=1)

---

## 🧬 Technical features for medical data analysis

- **Low-event data support**: Bayesian logistic regression with weakly informative priors is used to mitigate estimation instability that can arise in conventional logistic regression
- **Prior sensitivity analysis**: Six prior specifications are compared to assess consistency of estimation
- **High-quality MCMC**: R-hat ≈ 1.00, no divergences, and sufficient effective sample size (ESS)
- **Reproducibility**: The analysis is organized as a pipeline using a structured directory layout and scripts
- **Medical model transparency**: Uncertainty is explicitly visualized using HDI and PPC

---

Copyright (c) 2026 Makoto Komori. All rights reserved.

This repository is provided solely for portfolio and demonstration purposes.

Commercial use, redistribution, or incorporation of this repository's contents into proprietary or commercial products is prohibited without prior written permission.

## 👤 Author (Freelance Data Scientist)

**Makoto Komori**

I am a freelance data scientist specializing in medical data analysis, Bayesian statistics, and predictive modeling. I develop analytical workflows for low-event and imbalanced medical datasets.

For inquiries, please contact me through my GitHub profile.
