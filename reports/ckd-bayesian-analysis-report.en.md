**Prediction of Dialysis Transition Risk in Patients with Chronic Kidney Disease (CKD) Using an MCMC Bayesian Logistic Regression Model**

*A Bayesian Statistical Analysis Workflow for Low-Event Medical Data*

Author: Makoto Komori, Freelance Medical Data Scientist

# Overview

To estimate the risk of transition to dialysis among patients with chronic kidney disease (CKD), I developed an MCMC Bayesian logistic regression model using PyMC and performed high-speed sampling with NumPyro using the JAX backend. The target dataset had an extremely low-event structure: only 31 of 2,304 patients transitioned to dialysis. Under such conditions, conventional logistic regression can produce unstable estimates.

Therefore, this analysis adopted a comprehensive Bayesian statistical workflow based on current Bayesian workflow principles. The workflow included prior sensitivity analysis to select an appropriate prior distribution, high-quality MCMC posterior estimation, predictive performance evaluation, and reproducible code design. Even with a dialysis event rate of approximately 1.35%, Bayesian estimation offers important advantages: model parameters do not diverge, odds ratios can be estimated stably, and uncertainty can be reported explicitly using highest density intervals (HDIs).

  - Dataset: Kaggle — Kidney Disease Risk Dataset

  - Dataset URL: https://www.kaggle.com/datasets/miadul/kidney-disease-risk-dataset

  - The dataset should be downloaded from Kaggle and placed under: data/raw/

  - Execution environment: conda environment pymc-jax

# Overall Bayesian Statistical Workflow

This analysis was structured according to the Bayesian workflow framework described by Gelman and colleagues.

# Stage 1: Prior Predictive Check and Prior Sensitivity Analysis

## Objective

The objective of Stage 1 was to select the production prior distribution by evaluating six candidate prior specifications using sampling diagnostics, prior predictive checks, prior sensitivity analysis, posterior predictive probabilities, and posterior predictive checks.

## Methods

### 1.1 Analysis settings

  - Execution command: python scripts/run\_prior\_sensitivity\_analysis.py

  - MCMC sampling settings: draws=1000, tune=1000, chains=4, target\_accept=0.9

  - Six prior specifications were evaluated as follows:

### Normal priors

  - alpha \~ Normal(-4.3, 1), beta \~ Normal(0, 0.5)

  - alpha \~ Normal(-4.3, 1), beta \~ Normal(0, 0.3)

### Student-t priors

  - alpha \~ Normal(-4.3, 1), beta \~ Student-t(df=3, 0, 0.5)

  - alpha \~ Normal(-4.3, 1), beta \~ Student-t(df=3, 0, 0.3)

### Hierarchical shrinkage priors with Half-Normal tau

  - alpha \~ Normal(-4.3, 1), tau \~ HalfNormal(sigma=0.5), beta \~ Normal(0, tau)

  - alpha \~ Normal(-4.3, 1), tau \~ HalfNormal(sigma=0.3), beta \~ Normal(0, tau)

### 1.2 Processing flow

  - The analysis dataset was loaded, and MCMC sampling was performed for each of the six prior specifications using PyMC, NumPyro, and JAX.

  - For each prior specification, prior predictive checks, posterior samples (traces), and trace plots were generated.

  - Odds ratio plots were created for each explanatory variable so that the results could be compared across prior distributions.

  - Summary tables were generated to compare regression coefficients, 95% HDIs, odds ratios, and sampling diagnostic indicators such as R-hat and ESS across prior distributions.

  - Histograms were produced for the mean posterior predictive probability (p\_mean), the full posterior predictive probability sample set (p.flatten), and the posterior predictive check distribution.

  - For each explanatory variable, summary tables including regression coefficients, 95% HDIs, posterior mean and standard deviation estimates, and Monte Carlo standard errors were generated to compare the prior specifications.

## Results and discussion

1\. Sampling diagnostics showed no problems with MCMC convergence or mixing under all prior settings. Specifically, R-hat was 1.0 for all parameters, divergences were 0, the minimum ESS\_bulk was approximately 1,541 for shrink\_tauHN0.5, and the minimum ESS\_tail was approximately 1,736 for studentt\_df3\_beta0.3.

2\. Prior predictive checks showed that the Student-t priors tended to generate a relatively high frequency of more than 100 dialysis events, deviating from the observed value of 31 events. In contrast, the Normal and hierarchical shrinkage priors suppressed the frequency of simulations with more than 100 dialysis events. When the standard deviation was set to 0.3, the simulated event counts tended to concentrate more closely around the observed value of 31.

3\. Prior sensitivity analysis showed that the coefficients for GFR and CKD\_Status were particularly sensitive to the choice of prior distribution. Under the Student-t and hierarchical shrinkage priors, the coefficients tended to diverge strongly in the negative direction. The Normal priors produced more stable estimates.

4\. Based on these findings, the two Normal prior specifications were selected as candidates. The subsequent results and discussion were therefore focused only on the two Normal prior specifications.

5\. The mean of the mean posterior predictive probability (p\_mean) was approximately 0.0142 for normal\_beta0.3\_a1.0 and approximately 0.0146 for normal\_beta0.5\_a1.0. Since the observed dialysis event rate was 31 of 2,304 patients, or approximately 0.0135, the mean posterior predictive probabilities from both models were considered appropriate.

6\. The histogram of mean posterior predictive probabilities (p\_mean) showed that, for normal\_beta0.3\_a1.0, most cases had p\_mean values around 0 to 0.02, with a high-risk tail that was present but relatively restrained. For normal\_beta0.5\_a1.0, the overall distribution was similar, but the right tail was longer, and some cases reached probabilities of 0.4 to 0.6. This suggested that normal\_beta0.5\_a1.0 assigned substantially higher risk to some high-risk patients.

7\. The histogram of the full posterior predictive probability sample set (p.flatten) showed that, under normal\_beta0.3\_a1.0, the posterior distribution of p was strongly concentrated near zero and had a relatively restrained right tail. Under normal\_beta0.5\_a1.0, p was also concentrated near zero, but the right tail was slightly longer, indicating that the prior allowed larger predicted probabilities.

8\. The posterior predictive check histogram showed that, under normal\_beta0.3\_a1.0, the observed count of 31 dialysis events fell within the high-density region of the posterior predictive distribution. Although the distribution center was slightly to the right of the observed count, the discrepancy was limited. Under normal\_beta0.5\_a1.0, the center of the distribution showed a somewhat larger difference from the observed value.

## Conclusion for Stage 1

The prior specification normal\_beta0.3\_a1.0 was selected as the most stable prior distribution.

# Stage 2: Main Analysis

## Objective

Using the selected prior distribution normal\_beta0.3\_a1.0, a large number of high-quality MCMC samples were generated for posterior estimation, followed by predictive performance evaluation.

## Methods

  - Execution command: python scripts/run\_main\_analysis.py --configs normal\_beta0.3\_a1.0

### 3.1 Analysis settings

  - MCMC sampling settings: draws=4000, tune=4000, chains=6, cores=6, target\_accept=0.92

  - The prior distribution was specified as a Normal prior: alpha \~ Normal(-4.3, 1), beta \~ Normal(0, 0.3).

### 3.2 Processing flow

The analysis dataset was loaded, and MCMC sampling was performed using PyMC, NumPyro, and JAX. The following outputs were then generated:

  - Posterior samples (traces)

  - Trace plots

  - Odds ratio plots for each explanatory variable

  - Histogram of the mean posterior predictive probability (p\_mean)

  - Histogram of the full posterior predictive probability sample set (p.flatten)

  - Posterior predictive check (PPC) histogram

  - Posterior predictive curve along GFR

  - Calibration plot

  - ROC-AUC and Precision-Recall AUC plots and tables, both with and without cross-validation

  - Decision Curve Analysis (DCA)

  - Tables summarizing regression coefficients, 95% HDIs, odds ratios, and sampling diagnostic indicators such as R-hat and ESS for each explanatory variable

  - Summary tables including regression coefficients, 95% HDIs, posterior mean and standard deviation estimates, and Monte Carlo standard errors for each explanatory variable

  - The number of replicated datasets used in the posterior predictive check was 24,000.

## Results and discussion

1\. The convergence indicators r\_hat, ess\_bulk, ess\_tail, and divergences were favorable, confirming high sampling quality and supporting the reliability of the posterior estimates.

2\. The mean of the mean posterior predictive probability (p\_mean) was approximately 0.0142, which was nearly identical to the observed dialysis event rate of 0.0135. The posterior predictive probability mean was therefore considered appropriate.

3\. The explanatory variables whose 95% HDIs for the coefficients did not cross zero were GFR and the intercept alpha. The posterior mean coefficient for GFR was approximately -2.065 (95% HDI: -2.451 to -1.701), and the posterior mean odds ratio for GFR was approximately 0.127 (95% HDI: 0.086 to 0.183). This indicates a very strong effect: when GFR increases by one standard deviation, the odds of a dialysis event decrease to approximately 12.7% of the baseline odds.

4\. The 95% HDIs for the coefficients of the other explanatory variables, including Age, Creatinine\_Level, BUN, Diabetes, Hypertension, Urine\_Output, and CKD\_Status, crossed zero. Therefore, clear evidence for independent effects of these variables was not obtained in this model.

5\. In the posterior predictive check histogram, the number of dialysis events in the replicated datasets was smoothly distributed mainly around 25 to 45 events, and the observed count of 31 dialysis events was located near the center of this distribution. The model reproduced the observed number of dialysis events accurately and was considered to have good validity.

6\. The posterior predictive curve showed that the mean posterior predictive probability increased as GFR decreased. Even at the maximum predicted probability, the value remained below 0.2, which is clinically plausible given that the observed dialysis event rate was approximately 0.0135. This supports the clinical validity of the model.

7\. The cross-validation calibration plot showed a favorable relationship between the mean predicted probability and the observed dialysis event rate within each bin, with the points lying close to the diagonal line. The calibration intercept was approximately zero, indicating good calibration. However, the mean calibration slope was 1.549, suggesting that the variance of predicted probabilities was small and that the model was somewhat conservative. Possible explanations include: (1) relatively strong shrinkage in the prior distribution, (2) the low dialysis event rate, and (3) shrinkage of predicted probabilities due to the use of cross-validation.

8\. The cross-validation ROC curve and Precision-Recall curve showed strong discrimination performance. The ROC-AUC was 0.997 (95% HDI: 0.992 to 1.000), and the PR-AUC was 0.877 (95% HDI: 0.679 to 1.000), demonstrating that the model could identify dialysis events with high accuracy.

9\. The cross-validation Decision Curve Analysis showed a higher net benefit than the Treat None strategy across threshold probabilities from 0.01 to 0.25. This suggests that the model may be useful for clinical decision-making related to dialysis transition risk.

# Overall Conclusion

The MCMC Bayesian logistic regression model developed in this study showed favorable performance for predicting dialysis events from the perspectives of sampling quality, model fit, discrimination, calibration, and clinical decision-making utility. GFR was identified as the strongest predictor of dialysis events, and lower GFR was associated with a marked increase in dialysis transition risk.

# Contact

For requests related to medical data statistical analysis, Bayesian inference, predictive model development, report writing, or research support, please use the contact information listed in the author profile.
