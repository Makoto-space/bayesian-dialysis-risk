# Bayesian Dialysis Risk Prediction

[![CI](https://github.com/Makoto-space/bayesian-dialysis-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Makoto-space/bayesian-dialysis-risk/actions/workflows/ci.yml)

**MCMC ベイズロジスティック回帰による透析リスク推定**

本リポジトリでは、慢性腎疾患（CKD）患者 2,304 名中 31 名が透析へ移行した「低イベントデータ」に対し、PyMC（NUTS）によるベイズロジスティック回帰を用いて透析リスクを推定しています。依存関係のオプションとして JAX / NumPyro サンプラも利用できます。医療データ特有の不均衡・小イベント問題に対して、事前分布の選定・感度分析・高品質な MCMC サンプリングに基づく、再現性の高いベイズ解析パイプラインを構築しています。

---

## 📌 プロジェクトの目的

- 低イベント医療データに適したベイズ推論の実装
- 事前感度分析（prior sensitivity）による頑健性確認
- MCMC（NUTS）による安定した事後推定
- 予測性能・モデル適合性の可視化
- 再現性を重視したディレクトリ構造とスクリプト構成

---

## 📁 データセット

本分析では Kaggle 上の次のデータセットを利用します：

- [Kidney Disease Risk Dataset](https://www.kaggle.com/datasets/miadul/kidney-disease-risk-dataset)

ダウンロード後、CSVファイルを以下のように配置してください。

```text
data/raw/kidney_disease_dataset.csv
```

---

## 🧭 分析ワークフロー（Bayesian Workflow）

本リポジトリでは、ベイズ統計の標準手順に沿った 2 段階構成を採用しています（詳細は `reports/ckd-bayesian-analysis-report.ja.md` を参照）。

### Stage 1：事前予測チェックおよび事前感度分析（Prior Sensitivity Analysis）

6 種類の事前分布（Normal / Student-t / Shrinkage）を比較し、パラメータ推定の頑健性・収束性を評価します。

**実行**: `python scripts/run_prior_sensitivity_analysis.py`

**MCMC 設定（デフォルト）**: draws=1000, tune=1000, chains=4, cores=4, target_accept=0.9

**生成物**（`results/prior_sensitivity_analysis/`）:

- 事前予測チェック（Prior Predictive Check）
- 事後サンプル（トレース `trace_*.nc`）
- トレースプロット
- Odds Ratio グラフ（`prior_sensitivity_OR_mean_hdi.png`）
- 統合サマリー表（`tables/prior_sensitivity_results.csv`）※ MCMC 実行時のみ
- 事後予測確率の平均（`p_mean`）ヒストグラム
- 事後予測確率の全サンプル集合（`p.flatten`）ヒストグラム
- クラス別 `p_mean` ヒストグラム
- 事後予測チェック（Posterior Predictive Check）
- config ごとの ArviZ summary（`tables/{config}_summary.csv`）

※ MCMCトレース（`trace_*.nc`）はローカル実行時に生成される大容量ファイルのため、GitHubには含めていません。必要な場合は、上記スクリプトを実行して再生成してください。

**既存トレースのみ再解析**（MCMC スキップ）:

```bash
python scripts/run_prior_sensitivity_analysis.py --load
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces
```

`--load` では図・`{config}_summary.csv` は再生成されますが、`prior_sensitivity_results.csv` は過去の MCMC 実行で作成済みのものを読み込むだけです（無い場合は OR 総合グラフはスキップされます）。

### Stage 2：本番分析（Main Analysis）

事前感度分析で選んだ config について、高品質設定で最終 MCMC を実施します。

**実行**: `python scripts/run_main_analysis.py --configs <config名>`

**MCMC 設定**: draws=4000, tune=4000, chains=6, cores=6, target_accept=0.92

**生成物**（`results/main_analysis/`）:

- 事後サンプル（トレース）
- トレースプロット
- Odds Ratio グラフ（config ごと `{config}_OR_mean_hdi.png`）
- 各 config のパフォーマンス集計 `tables/{config}_performance_results.csv`
- 事後予測確率の平均（`p_mean`）・全サンプル集合（`p.flatten`）・クラス別ヒストグラム
- 事後予測チェック（Posterior Predictive Check）
- GFR 事後予測曲線
- キャリブレーションプロット（Stratified 5-fold CV。デフォルトは曲線本数上限 2000）
- Decision Curve Analysis（Stratified 5-fold CV）
- ROC / PR 曲線（Stratified 5-fold CV）
- 係数の事後分布を含む summary 表（`tables/{config}_summary.csv`）

---

## 🛠 環境構築

本プロジェクトは、主に WSL2 Ubuntu 環境（Python 3.11）で conda を用いて開発・動作確認しています。

`venv + pip` による方法は、基本的なパッケージインストール、editable install、import確認、pytest確認用の軽量セットアップとして提供しています。  
PyMC、JAX、NumPyro を用いた本格的な MCMC 実行には conda 環境を推奨します。

### Conda（推奨）

WSL Ubuntu のターミナルでリポジトリ直下に移動し、以下のコマンドを実行してください。

```bash
conda env create -f environment.yml
conda activate pymc-jax  # environment.yml の name に合わせる

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### venv + pip（軽量確認用）

#### WSL / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```
pipのみでJAX / NumPyroもインストールする場合は、以下を使用できます。

```bash
python -m pip install -e ".[dev,jax]"
```

ただし、本格的なMCMC実行には、動作確認済みのconda環境を推奨します。

#### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### JupyterLabでNotebookを実行する場合

Notebookを閲覧するだけであれば、GitHub上またはJupyterLab上でそのまま確認できます。
Notebookを再実行する場合は、conda環境 `pymc-jax` をJupyterカーネルとして使用してください。

```bash
conda activate pymc-jax

python -m ipykernel install --user \
  --name pymc-jax \
  --display-name "Python (pymc-jax)"

jupyter lab
```

Notebookを開いた後、カーネルとして `Python (pymc-jax)` を選択してください。

---

## 🧪 実行方法

```bash
# 1. 事前感度分析（MCMC 実行）
python scripts/run_prior_sensitivity_analysis.py

# 1b. 既存トレースから図・表のみ再生成（MCMC 再実行なし）
python scripts/run_prior_sensitivity_analysis.py --load
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces

# 2. 本分析（事前分析で決定した config でサンプル数増加 MCMC）
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0
python scripts/run_main_analysis.py --configs all
# calibration 曲線を事後サンプルすべて描画（重い）: --all-calibration-curves
```

※ **プロジェクトルート**（`README.md` があるディレクトリ）から `python scripts/run_xxx.py` の形式で実行してください。  
入力データ（`data/`）と出力先（`results/`）はプロジェクトルート基準の相対パスです。  
スクリプト・ノートブックともに、事前に `python -m pip install -e ".[dev]"`（または Conda 環境 + 同コマンド）で `bayesian_dialysis_risk` パッケージをインストールしてください。

**テスト（任意）**

開発依存を入れたうえで、プロジェクトルートから実行します（`python -m pip install -e ".[dev]"` または Conda 環境）。

```bash
python -m pytest
# 例: tests/test_standardize_numeric.py, tests/test_detect_categorical_candidates.py,
#     tests/test_roc.py, tests/test_plot_calibration.py, tests/test_compute_net_benefit.py
```

---

## 📓 ノートブック

対話的に確認する場合は `notebooks/` の次を使います。3 本とも設定値は冒頭の `CONFIG` に集約し、再利用ロジックは `src/bayesian_dialysis_risk/` から import する構成です。プロジェクトルートは `find_project_root()`（`utils`）で自動検出します。

| ファイル | 内容 | 主なパッケージモジュール | 出力先（既定） |
|-----------|------|--------------------------|----------------|
| `01_eda.ipynb` | 探索的データ分析（データ構造・記述統計・分布・二値変数件数・相関・目的変数別比較） | `utils`, `preprocess` | `results/eda_logistic_regression/` |
| `02_logistic.ipynb` | 頻度論ロジスティック回帰（層化分割・前処理パイプライン・識別性能・係数/オッズ比） | `utils`, `preprocess`, `sklearn_model`, `evaluation`, `classification_plotting` | `results/eda_logistic_regression/` |
| `03_bayesian_logistic.ipynb` | ベイズロジスティック・事前感度・事前/事後予測チェック・Calibration/DCA/ROC/PR | `utils`, `preprocess`, `bayesian_model`, `prior_sensitivity`, `ppc`, `visualization` | 事前感度: `results/prior_sensitivity_analysis/`、本解析: `results/main_analysis/` |

**Notebook 構成の要点**

- import は各 Notebook の先頭セルに集約（`03_bayesian_logistic.ipynb` は MCMC 関連を含む全 import を 1 セルに統合）
- EDA 固有の可視化（ヒストグラム・相関ヒートマップ等）は `01_eda.ipynb` 内の Utility functions に配置
- `02_logistic.ipynb` の前処理は `sklearn_model.build_model_pipeline` 内で `preprocess.build_preprocessor` を呼び出す
- `03_bayesian_logistic.ipynb` はスクリプト `run_prior_sensitivity_analysis.py` / `run_main_analysis.py` と同系統のワークフロー

---

## Scripts の利用 / Using Scripts

本プロジェクトでは、ノートブックの処理をスクリプト化した以下のコマンドが利用できます。

(The following scripts replicate the notebook workflow.)

| スクリプト | 説明 |
|-----------|------|
| `run_prior_sensitivity_analysis.py` | 事前感度分析。MCMC 実行、または `--load` で既存トレースから図・表を再生成。事前/事後予測チェック、トレースプロット、OR グラフ、事後確率ヒストグラム、PPC、summary 等を `results/prior_sensitivity_analysis/` に出力 |
| `run_main_analysis.py --configs <config名>` | 本分析（draws=4000, chains=6）。選択 config の高品質 MCMC、トレース/OR/ヒストグラム/PPC、各 config の `performance_results.csv`、事後予測評価（GFR 曲線、Calibration、DCA、ROC/PR-AUC）。`--all-calibration-curves` で calibration を全サンプル分描画 |

可視化ロジックは `src/bayesian_dialysis_risk/visualization.py` に集約されています。`run_main_analysis.py` は `figures_dir` / `tables_dir` を明示して `results/main_analysis/` に保存します。

```bash
# 実行例（プロジェクトルートから）
python scripts/run_prior_sensitivity_analysis.py
python scripts/run_prior_sensitivity_analysis.py --load results/prior_sensitivity_analysis/traces
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0
python scripts/run_main_analysis.py --configs all
python scripts/run_main_analysis.py --configs normal_beta0.3_a1.0 --all-calibration-curves
```

---

## 事前分布 config（build_configs）

| 名前 | 説明 |
|------|------|
| `normal_beta0.5_a1.0` | α ~ Normal(-4.3, 1), β ~ Normal(0, 0.5) |
| `normal_beta0.3_a1.0` | α ~ Normal(-4.3, 1), β ~ Normal(0, 0.3) |
| `studentt_df3_beta0.5_a1.0` | α ~ Normal(-4.3, 1), β ~ Student-t(df=3, σ=0.5) |
| `studentt_df3_beta0.3_a1.0` | α ~ Normal(-4.3, 1), β ~ Student-t(df=3, σ=0.3) |
| `shrink_tauHN0.5_a1.0` | α ~ Normal(-4.3, 1), τ ~ HalfNormal(0.5), β ~ Normal(0, τ) |
| `shrink_tauHN0.3_a1.0` | α ~ Normal(-4.3, 1), τ ~ HalfNormal(0.3), β ~ Normal(0, τ) |

---

## モジュール（`src/bayesian_dialysis_risk/`）

| モジュール | 説明 |
|-----------|------|
| `preprocess` | 表形式データの前処理（`load_dataset`, `standardize_numeric`, `detect_categorical_candidates`, `prepare_features_and_target`, `infer_feature_columns`, `build_preprocessor`, `preprocess_pipeline` 等） |
| `bayesian_model` | PyMC ベイズロジスティック回帰（`build_logit_model`, `fit_logit_model`） |
| `sklearn_model` | scikit-learn パイプライン（`build_model_pipeline`, `extract_logistic_coefficients`） |
| `evaluation` | 頻度論モデルの評価（`evaluate_classifier`：分類レポート・混同行列・ROC-AUC） |
| `classification_plotting` | 頻度論モデル向け図（目的変数分布、混同行列、ROC、係数/オッズ比棒グラフ） |
| `prior_sensitivity` | 事前感度分析（`build_configs`, `run_prior_sensitivity_suite`, `summarize_idata`） |
| `visualization` | ベイズ診断の可視化（`run_load_analyses`, `plot_OR_mean_hdi`, `plot_all_trace_plots`, `run_prior_predictive_checks`） |
| `utils` | プロジェクトルート検出（`find_project_root`）、リポジトリ相対パス表示（`format_repo_path`） |
| `ppc` | 事前・事後予測チェック、事後予測確率、キャリブレーション、DCA、ROC/PR、一括評価 |

パッケージ直下からは `preprocess_pipeline` と `detect_categorical_candidates` がエクスポートされます（`__init__.py`）。

### preprocess モジュールの主な機能

- **データ読み込み・検証**: `load_dataset`, `validate_columns`, `validate_target_column`
- **特徴量分割（頻度論向け）**: `prepare_features_and_target`, `infer_feature_columns`, `build_preprocessor`
- **標準化・カテゴリ候補**: `standardize_numeric`, `detect_categorical_candidates`
- **スクリプト用パイプライン**: `preprocess_pipeline`, `make_design_matrix`（`PreprocessResult` を返す）
- **EDA 補助**: `summarize_binary_columns`, `get_target_group`

### sklearn_model / evaluation / classification_plotting

- **sklearn_model**: `build_model_pipeline`（`preprocess.build_preprocessor` + `LogisticRegression`）、`extract_logistic_coefficients`
- **evaluation**: `evaluate_classifier`（分類レポート・混同行列・ROC-AUC を dict で返す）
- **classification_plotting**: `plot_target_distribution`, `plot_confusion_matrix_result`, `plot_roc_curve_result`, `plot_ranked_barh`

### ppc モジュールの主な機能

- **事後予測チェック**: `run_ppc`, `plot_ppc_histogram`, `plot_predictive_positive_count_histogram`, `attach_ppc`
- **事前予測チェック**: `run_prior_predictive`, `plot_prior_predictive_histogram`
- **事後予測確率**: `posterior_predict_proba`
- **GFR 事後予測曲線**: `plot_posterior_predictive_curve_by_gfr`
- **信頼性図（Calibration）**: `plot_calibration`, `run_calibration_stratified_kfold_cv`
- **Decision Curve Analysis**: `plot_decision_curve_analysis`, `run_dca_stratified_kfold_cv`、補助として `compute_net_benefit`, `compute_net_benefit_treat_all`
- **ROC/PR**: `compute_roc_pr_auc`, `plot_roc_pr_curves`, `plot_roc_pr_curves_with_hdi`, `run_roc_pr_stratified_kfold_cv`
- **一括評価**: `run_posterior_predictive_evaluation`

### visualization モジュールの主な機能

- **事後診断の一括出力**: `run_load_analyses`（`p_mean` / `p.flatten` / クラス別ヒストグラム、PPC、`{config}_summary.csv`）
- **OR 可視化**: `plot_OR_mean_hdi`（全 config 重ね描き、または `per_config=True` で config 別）
- **トレース**: `plot_all_trace_plots`
- **事前予測**: `run_prior_predictive_checks`

---

## 📂 ディレクトリ構造

### フォルダ構成図

```
bayesian-dialysis-risk/
├── data/
│   ├── raw/              # 入力データ（kidney_disease_dataset.csv）
├── notebooks/            # Jupyter ノートブック（解析・可視化）
│   ├── 01_eda.ipynb
│   ├── 02_logistic.ipynb
│   └── 03_bayesian_logistic.ipynb
├── reports/              # レポート（Markdown, pdf）
│   ├── ckd-bayesian-analysis-report.en.md
│   ├── ckd-bayesian-analysis-report.en.pdf
│   ├── ckd-bayesian-analysis-report.ja.md
│   └── ckd-bayesian-analysis-report.ja.pdf
├── docs/                 # 静的プロジェクトサイト（GitHub Pages）
│   └── index.html        # プロジェクト概要・解析結果の表示
├── results/              # 出力結果
│   ├── eda_logistic_regression/  # EDA・頻度論ロジスティック（01_eda / 02_logistic）
│   │   ├── figures/
│   │   └── tables/
│   ├── main_analysis/    # 本分析の出力（run_main_analysis.py / 03_bayesian_logistic 本解析）
│   │   ├── figures/      # 図（GFR 曲線、Calibration、DCA、ROC/PR 等）
│   │   ├── tables/       # 表（summary、performance_results 等）
│   │   └── traces/       # MCMC トレース（trace_*.nc、ローカル生成・Git管理対象外）
│   └── prior_sensitivity_analysis/  # 事前感度分析の出力
│       ├── figures/      # 図（トレース、ヒストグラム、PPC、OR 等）
│       ├── tables/       # 表（prior_sensitivity_results.csv、{config}_summary.csv 等）
│       └── traces/       # MCMC トレース（trace_*.nc、ローカル生成・Git管理対象外）
├── scripts/              # 実行スクリプト
│   ├── run_main_analysis.py
│   └── run_prior_sensitivity_analysis.py
├── src/
│   └── bayesian_dialysis_risk/  # パッケージ本体
│       ├── __init__.py
│       ├── bayesian_model.py      # PyMC ベイズロジスティック
│       ├── sklearn_model.py       # scikit-learn パイプライン
│       ├── evaluation.py          # 頻度論モデル評価
│       ├── classification_plotting.py
│       ├── preprocess.py
│       ├── prior_sensitivity.py
│       ├── visualization.py
│       ├── utils.py
│       └── ppc.py
├── tests/                # pytest（preprocess, ppc, calibration 等）
├── pyproject.toml        # pip パッケージ定義・オプション依存・ツール設定
├── environment.yml       # Conda 環境定義
├── LICENSE
├── README.md
└── README.ja.md
```

---

## 📄 レポート

解析の背景・方法・結果の要約は、[日本語レポート（Markdown）](reports/ckd-bayesian-analysis-report.ja.md) に記載しています。

PDF版は必要に応じて [こちらからダウンロード](reports/ckd-bayesian-analysis-report.ja.pdf?raw=1) できます。

---

## 🧬 技術的特徴（医療データ解析に最適化）

- **低イベントデータ対応**: ベイズロジスティック回帰と弱情報事前分布により、古典的ロジスティック回帰で生じやすい推定不安定性の緩和を図る
- **事前感度分析**: 6 種類の事前で推定の一貫性を評価
- **高品質 MCMC**: R-hat ≈ 1.00、Divergence なし、十分な ESS
- **再現性**: ディレクトリ構造とスクリプトにより pipeline 化
- **医療向けの信頼性**: 不確実性の可視化（HDI, PPC）により結果の透明性を確保

---

Copyright (c) 2026 Makoto Komori. All rights reserved.

本リポジトリは、ポートフォリオおよびデモンストレーション目的のみに提供されています。

書面による許可なく、本リポジトリの内容を商用利用、再配布、または独自製品・商用製品へ組み込むことを禁じます。

## 👤 著者（Freelance Data Scientist）

**小森 誠 / Makoto Komori**

医療データ解析・ベイズ統計・予測モデル構築を専門としたフリーランス。低イベントデータや不均衡データに強い解析基盤の構築に従事しています。

お問い合わせは GitHub のプロフィールよりご連絡ください。
