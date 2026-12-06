# 7-Day Working Plan & Project Roadmap
## AcademeX: Predictive Analytics for Student Performance in Exams
**Course:** Data Science Fundamentals and Statistical Intuition  
**Target Organization:** L&T EduTech  
**Author / Student:** Student Submission  
**Dataset:** [UCI Machine Learning Repository — Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)  

---

## 1. Project Objective
The objective of this project is to develop an end-to-end predictive analytics system to estimate and analyze student academic performance in final examinations ($G3$) based on study hours, prior academic grades ($G1, G2$), absences, past failures, and demographic/socio-economic variables using Machine Learning (Multiple Linear Regression).

The final project will be delivered as a comprehensive, publication-quality **PDF Report** and an interactive **Deployment Prediction System** for the L&T EduTech student portal.

---

## 2. 7-Day Structured Working Plan

| Day | Project Phase | Core Tasks & Sub-steps | Status | Deliverables |
| :--- | :--- | :--- | :---: | :--- |
| **Day 1** | **Data Collection & Preprocessing** | • Gather and extract UCI student performance data.<br>• Perform data hygiene, profiling, and missing value checks.<br>• Binary mapping & one-hot encoding for nominal attributes.<br>• Feature engineering (`prior_avg_grade`, `support_index`, `passed`).<br>• Save clean dataset & stratified train/test split. | **COMPLETED** ✅ | • `data/student-mat.csv`<br>• `src/preprocess.py`<br>• `data/student_clean.csv` |
| **Day 2 (1/4)** | **Univariate Descriptive Statistics & Profiling** | • Compute parametric & non-parametric central tendency (mean, median, mode).<br>• Evaluate dispersion (variance, std dev, IQR, range, CV%).<br>• Distribution asymmetry (skewness & kurtosis).<br>• Stratified subgroup breakdowns (study hours vs grades, failures vs grades). | **COMPLETED** ✅ | • `src/eda_descriptive_stats.py`<br>• `reports/day2_part1_descriptive_stats.csv`<br>• `reports/day2_part1_studytime_breakdown.csv`<br>• `reports/day2_part1_summary.md` |
| **Day 2 (2/4)** | **Target Variable Distribution & Normality** | • Shapiro-Wilk & D'Agostino-Pearson normality tests.<br>• Density distribution & zero-grade dropout analysis.<br>• Academic grade category distribution. | **COMPLETED** ✅ | • `src/eda_target_normality.py`<br>• `figures/target_distribution_and_qq.png`<br>• `figures/grade_tiers_breakdown.png`<br>• `reports/day2_part2_normality_tests.csv`<br>• `reports/day2_part2_grade_tiers.csv`<br>• `reports/day2_part2_summary.md` |
| **Day 2 (3/4)** | **Correlation & Association Analysis** | • Pearson & Spearman rank correlation matrices.<br>• Heatmap visualization and statistical significance testing.<br>• Multicollinearity screening between predictors. | **COMPLETED** ✅ | • `src/eda_correlations.py`<br>• `figures/correlation_heatmap.png`<br>• `figures/top_correlations_bar.png`<br>• `reports/day2_part3_correlation_matrix.csv`<br>• `reports/day2_part3_feature_correlations_ranked.csv`<br>• `reports/day2_part3_summary.md` |
| **Day 2 (4/4)** | **Feature Deep Dives & Visualization** | • Study time vs final grades boxplots & violin plots.<br>• Prior grades ($G1, G2$) linear regression fit scatter.<br>• School absences & class failures risk interaction.<br>• Parental education & aspirations interaction. | **COMPLETED** ✅ | • `src/eda_deep_dives.py`<br>• `figures/studytime_vs_grade.png`<br>• `figures/prior_grades_vs_final.png`<br>• `figures/absences_failures_effect.png`<br>• `figures/parental_edu_and_aspirations.png`<br>• `reports/day2_part4_deep_dive_metrics.csv`<br>• `reports/day2_part4_summary.md` |
| **Day 3 (1/4)** | **OLS Mathematical Formulation & Univariate Baselines** | • Derive Ordinary Least Squares (OLS) closed-form matrix solution $\hat{\beta} = (X^T X)^{-1} X^T y$.<br>• Fit univariate baselines ($studytime \rightarrow G3, G1 \rightarrow G3, G2 \rightarrow G3$).<br>• Compute $R^2$, Adj $R^2$, MSE, RMSE, MAE, slope ($\beta_1$), intercept ($\beta_0$), $p$-values. | **COMPLETED** ✅ | • `src/baseline_univariate_models.py`<br>• `figures/univariate_baselines_fit.png`<br>• `reports/day3_part1_univariate_baselines.csv`<br>• `reports/day3_part1_summary.md` |
| **Day 3 (2/4)** | **Academic Core Baseline (Multivariate Progression)** | • Fit core models: Bivariate ($G1 + G2 \rightarrow G3$) and Trivariate ($G1 + G2 + studytime \rightarrow G3$).<br>• Step-wise variance explained ($\Delta R^2$) and incremental predictive power.<br>• Comparison against the cumulative average benchmark (`prior_avg_grade`). | **COMPLETED** ✅ | • `src/baseline_core_model.py`<br>• `figures/model_progression_r2_rmse.png`<br>• `figures/baseline_coefficients_comparison.png`<br>• `reports/day3_part2_model_progression.csv`<br>• `reports/day3_part2_summary.md` |
| **Day 3 (3/4)** | **Gauss-Markov Assumptions & Residual Diagnostics** | • Verify 5 Gauss-Markov BLUE conditions (Linearity, Exogeneity, Homoscedasticity, No Autocorrelation, Rank).<br>• Breusch-Pagan / White test for homoscedasticity.<br>• Durbin-Watson statistic for residual independence.<br>• Residual normality tests (Shapiro-Wilk, Jarque-Bera on residuals). | **COMPLETED** ✅ | • `src/baseline_assumptions.py`<br>• `figures/baseline_residual_diagnostics.png`<br>• `reports/day3_part3_gauss_markov_tests.csv`<br>• `reports/day3_part3_summary.md` |
| **Day 3 (4/4)** | **Multicollinearity Diagnostics & Variance Inflation Factor (VIF)** | • Formulate and compute Variance Inflation Factor ($\text{VIF}_j = \frac{1}{1 - R_j^2}$) for all candidate predictors.<br>• Identify severe collinearity boundaries ($\text{VIF} > 5, \text{VIF} > 10$).<br>• Formulate structural insights for Day 4 regularization (Ridge/Lasso). | **COMPLETED** ✅ | • `src/baseline_vif_multicollinearity.py`<br>• `figures/vif_predictors_bar.png`<br>• `reports/day3_part4_vif_analysis.csv`<br>• `reports/day3_part4_summary.md` |
| **Day 4 (1/4)** | **Full Multiple Linear Regression (OLS with 43 features)** | • Train unregularized full Multiple Linear Regression on all 43 encoded features.<br>• Compute OLS coefficients, standard errors, $t$-statistics, and $p$-values.<br>• Evaluate Train $R^2$, Test $R^2$, Adjusted $R^2$, MSE, RMSE, MAE, AIC, and BIC. | **COMPLETED** ✅ | • `src/model_full_ols.py`<br>• `figures/full_ols_coefficients.png`<br>• `reports/day4_part1_full_ols_results.csv`<br>• `reports/day4_part1_summary.md` |
| **Day 4 (2/4)** | **Ridge Regression (L2 Regularization) & Alpha CV** | • Formulate Ridge objective: $\min_\beta \|y - X\beta\|^2 + \alpha \|\beta\|_2^2$.<br>• Perform 5-fold cross-validation (`RidgeCV`) over $\alpha \in [10^{-3}, 10^3]$.<br>• Generate Ridge trace plot showing continuous coefficient shrinkage. | **COMPLETED** ✅ | • `src/model_ridge.py`<br>• `figures/ridge_trace_plot.png`<br>• `figures/ridge_cv_mse_curve.png`<br>• `reports/day4_part2_ridge_results.csv`<br>• `reports/day4_part2_summary.md` |
| **Day 4 (3/4)** | **Lasso Regression (L1 Regularization) & Feature Selection** | • Formulate Lasso objective: $\min_\beta \frac{1}{2n}\|y - X\beta\|^2 + \alpha \|\beta\|_1$.<br>• Perform 5-fold cross-validation (`LassoCV`) to determine optimal $\alpha^*$.<br>• Identify retained active predictors vs zeroed-out sparse features. | **COMPLETED** ✅ | • `src/model_lasso.py`<br>• `figures/lasso_trace_plot.png`<br>• `figures/lasso_selected_features_bar.png`<br>• `reports/day4_part3_lasso_results.csv`<br>• `reports/day4_part3_selected_features.csv`<br>• `reports/day4_part3_summary.md` |
| **Day 4 (4/4)** | **Tri-Model Comparative Synthesis & Serialization** | • Benchmarking synthesis: Full OLS vs Ridge vs Lasso vs Elastic Net.<br>• Comparative metric evaluation ($R^2$, Adj $R^2$, RMSE, MAE, AIC, BIC).<br>• Serialize best generalized model bundle to `models/linear_regression_model.joblib`. | **COMPLETED** ✅ | • `src/model_comparison.py`<br>• `figures/model_comparison_metrics_bar.png`<br>• `models/linear_regression_model.joblib`<br>• `reports/day4_part4_summary.md` |
| **Day 5 (1/4)** | **Continuous Regression Diagnostics & Residual Structure** | • Parity plot (Actual vs Predicted $G3$) with $95\%$ prediction interval bounds ($\pm 2\text{RMSE}$).<br>• Residuals vs Fitted values scatter & polynomial trendline for linearity check.<br>• Residual normality evaluation (Shapiro-Wilk, Jarque-Bera, skewness, excess kurtosis).<br>• Scale-Location plot ($\sqrt{|\text{Standardized Residuals}|}$) for homoscedasticity. | **COMPLETED** ✅ | • `src/model_diagnostics.py`<br>• `figures/day5_part1_continuous_diagnostics.png`<br>• `reports/day5_part1_continuous_diagnostics.csv`<br>• `reports/day5_part1_summary.md` |
| **Day 5 (2/4)** | **Passing Threshold Discretization & Confusion Matrix** | • Continuous score thresholding at $G3 \ge 10/20$ (Portuguese academic pass boundary).<br>• Generate $2 \times 2$ Confusion Matrix (True Positives, False Positives, True Negatives, False Negatives).<br>• Confusion Matrix heatmap visualization with counts and proportions. | **COMPLETED** ✅ | • `src/classification_eval.py`<br>• `figures/day5_part2_confusion_matrix.png`<br>• `reports/day5_part2_confusion_matrix.csv`<br>• `reports/day5_part2_summary.md` |
| **Day 5 (3/4)** | **Classification Performance Metrics & ROC/AUC Curve** | • Formulate and compute Accuracy, Precision, Recall (Sensitivity), Specificity, and F1-Score.<br>• Evaluate Precision-Recall trade-off & threshold curve across cutoff spectrum $[5, 15]$.<br>• Generate ROC Curve, Area Under the Curve (AUC) & Precision-Recall curve. | **COMPLETED** ✅ | • `src/classification_metrics.py`<br>• `figures/day5_part3_roc_pr_curves.png`<br>• `reports/day5_part3_classification_metrics.csv`<br>• `reports/day5_part3_summary.md` |
| **Day 5 (4/4)** | **Pedagogical Error Cost Analysis & Asymmetric Loss** | • Cost matrix formulation: Cost(FP - false security) vs Cost(FN - false alarm).<br>• Institutional utility loss analysis for educational decision makers.<br>• Synthesize Day 5 findings into unified evaluation report. | **COMPLETED** ✅ | • `src/pedagogical_cost_analysis.py`<br>• `figures/day5_part4_cost_utility_curve.png`<br>• `reports/day5_part4_summary.md` |
| **Day 6 (1/4)** | **Prediction Engine Architecture & Pipeline Packaging** | • Build production `StudentPerformancePredictor` class.<br>• Implement input preprocessing and feature transformation pipeline.<br>• Formulate point predictions, confidence intervals, and risk tiers. | **COMPLETED** ✅ | • `src/deployment.py`<br>• `reports/day6_part1_persona_evaluations.csv`<br>• `reports/day6_part1_summary.md` |
| **Day 6 (2/4)** | **Advisory Engine & Academic Risk Tier Stratification** | • Map continuous predictions into 5-tier risk taxonomy (Distinction, Good, Pass, Marginal, Critical).<br>• Rule-based advisory engine generating tailored pedagogical interventions.<br>• Profile testing across diverse demographic and behavioral profiles. | **COMPLETED** ✅ | • `src/advisory_engine.py`<br>• `figures/day6_part2_risk_tiers_distribution.png`<br>• `reports/day6_part2_summary.md` |
| **Day 6 (3/4)** | **Interactive Command-Line Interface (CLI) Prediction System** | • Develop guided interactive CLI with input sanitization and domain validation.<br>• Provide real-time instant score predictions, 95% confidence bounds, and advisory cards.<br>• Demo session validation and user prompt simulation. | **COMPLETED** ✅ | • `src/cli_app.py`<br>• `reports/day6_part3_cli_simulation_results.csv`<br>• `reports/day6_part3_summary.md` |
| **Day 6 (4/4)** | **Batch Prediction Pipeline & Deployment Quality Verification** | • Batch scoring engine processing roster CSV files with multi-student evaluation.<br>• Input validation suite, edge case tests (boundary scores 0 and 20).<br>• Output batch risk summary with department-level intervention reports. | **COMPLETED** ✅ | • `src/batch_prediction.py`<br>• `reports/day6_part4_batch_predictions.csv`<br>• `reports/day6_part4_summary.md` |
| **Day 7 (1/4)** | **Report Architecture & Synthesis of Methodologies** | • Synthesize problem statement, theoretical derivations, data hygiene & EDA findings.<br>• Structure formal academic manuscript sections for L&T EduTech portal.<br>• Prepare tabular digests and mathematical proofs. | **COMPLETED** ✅ | • `reports/day7_part1_report_structure.md` |
| **Day 7 (2/4)** | **Table & Metric Compilation for Academic Document** | • Extract, format, and assemble master summary tables across all 6 days.<br>• Curate high-resolution chart assets and captions for PDF embedding.<br>• Build automated data aggregation helper script. | **COMPLETED** ✅ | • `src/compile_report_data.py`<br>• `reports/day7_part2_master_tables.json`<br>• `reports/day7_part2_summary.md` |
| **Day 7 (3/4)** | **Automated PDF Generation via ReportLab Engine** | • Implement publication-grade ReportLab document builder (`src/generate_pdf_report.py`).<br>• Custom header/footer numbering canvas ("Page X of Y"), academic navy styling palette.<br>• Embed 14 high-resolution figures, tabular benchmarks, OLS proofs, advisory cards, and Section 10 full Source Code Appendix. | **COMPLETED** ✅ | • `src/generate_pdf_report.py`<br>• `Report.pdf` (12 Pages) |
| **Day 7 (4/4)** | **Final Document Quality Audit & Portal Deliverable Verification** | • Multi-page aesthetic inspection, margin verification, font hierarchy check.<br>• Confirm compliance with L&T EduTech portal submission criteria.<br>• Final GitHub master commit and push. | **COMPLETED** ✅ | • `Report.pdf`<br>• `reports/day7_part4_final_audit.md` |
| **Day 6** | **Interactive Deployment System** | • Build modular prediction system (`StudentPerformancePredictor`).<br>• Implement risk classification tiers (Distinction, Pass, At-Risk).<br>• Implement automated educational recommendations engine.<br>• Provide interactive Command-Line Interface (CLI) and batch inference. | **PENDING** ⏳ | • `src/deployment.py`<br>• CLI prediction interface<br>• Deployment validation suite |
| **Day 7** | **Final Project Report & PDF Generation** | • Synthesize all methodologies, mathematics, code, and insights.<br>• Generate high-resolution figures and data tables.<br>• Compile into formal PDF document via ReportLab.<br>• Quality audit and final submission package for L&T EduTech portal. | **PENDING** ⏳ | • `Report.pdf`<br>• Final project repository archive |

---

## 3. Directory Structure

```text
d:\My Pro\L&T Pro\
│
├── plan.md                          # 7-day working plan and milestone tracking
├── data/
│   ├── student-mat.csv              # Raw UCI Math student dataset
│   ├── student-por.csv              # Raw UCI Portuguese student dataset
│   └── student_clean.csv            # Cleaned, encoded & engineered dataset
│
├── src/
│   ├── preprocess.py                # Data loading, cleaning, encoding & splitting
│   ├── eda.py                       # Statistical visualizations and EDA scripts
│   ├── model.py                     # Linear Regression training, evaluation & diagnostics
│   └── deployment.py                # Interactive CLI prediction and recommendation system
│
├── figures/                         # High-resolution charts (300 DPI)
│   ├── distribution_target.png
│   ├── correlation_heatmap.png
│   ├── studytime_vs_grade.png
│   ├── prior_grades_vs_final.png
│   ├── absences_failures_effect.png
│   ├── actual_vs_predicted.png
│   ├── residual_analysis.png
│   ├── confusion_matrix.png
│   └── feature_coefficients.png
│
├── models/
│   └── linear_regression_model.joblib # Serialized model and metadata
│
└── Report.pdf   # Final submission PDF for L&T EduTech Portal
```

---

## 4. Key Metrics & Benchmarks

### Regression Metrics
- **$R^2$ (Coefficient of Determination):** Proportion of variance in final grades explained by the model.
- **Adjusted $R^2$:** Penalizes non-contributing features ($1 - (1-R^2)\frac{n-1}{n-p-1}$).
- **Mean Absolute Error (MAE):** Average magnitude of prediction errors in grade points.
- **Root Mean Squared Error (RMSE):** Penalizes larger deviation errors.

### Classification Metrics (Threshold: $G3 \ge 10$)
- **Confusion Matrix:** True Positive (Pass correctly predicted), False Positive (Fail predicted as Pass), True Negative (Fail correctly predicted), False Negative (Pass predicted as Fail).
- **Precision:** $\frac{TP}{TP + FP}$
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$
- **F1-Score:** Harmonic mean of Precision and Recall ($2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$).

---

## 5. Daily Progress Log

### Day 1: Completed
- Sourced benchmark UCI dataset (`395` student records, `33` raw attributes).
- Audited missing values (0 missing). Implemented fault-tolerant imputation.
- Applied binary mapping to 13 attributes and one-hot encoding to 4 multi-class categorical attributes.
- Engineered 3 new attributes: `prior_avg_grade`, `support_index`, and `passed`.
- Saved [student_clean.csv](data/student_clean.csv) (45 total columns) and created [preprocess.py](src/preprocess.py).

### Day 2 (Part 1 of 4): Completed
- Built dedicated analytical module: [`src/eda_descriptive_stats.py`](src/eda_descriptive_stats.py).
- Calculated comprehensive parametric & non-parametric summary statistics (Mean, Median, Std Dev, Variance, IQR, Min, Max, Skewness, Kurtosis, CV%) across all numeric academic features.
- Generated subgroup cross-tabulations analyzing final grades ($G3$) across Weekly Study Time categories and Past Class Failures.
- Exported audit artifacts:
  - [`reports/day2_part1_descriptive_stats.csv`](reports/day2_part1_descriptive_stats.csv)
  - [`reports/day2_part1_studytime_breakdown.csv`](reports/day2_part1_studytime_breakdown.csv)
  - [`reports/day2_part1_summary.md`](reports/day2_part1_summary.md)

### Day 2 (Part 2 of 4): Completed
- Built target evaluation module: [`src/eda_target_normality.py`](src/eda_target_normality.py).
- Conducted hypothesis tests for normality: Shapiro-Wilk ($W=0.9287, p=8.84\times 10^{-13}$), D'Agostino-Pearson omnibus test ($K^2=32.06, p=1.09\times 10^{-7}$).
- Isolated and analyzed zero-score phenomenon: 38 students (9.62%) with $G3=0$ representing unexcused exam absenteeism/dropouts. Evaluated active sitting cohort ($N=357, G3>0$) showing quasi-normal distribution ($\mu=11.52, \text{Skew}=0.209$).
- Classified student outcomes into 5 academic grade tiers: Distinction (10.13%), Good (15.19%), Pass (41.77%), Failing (23.29%), Zero-score dropouts (9.62%).
- Generated diagnostic visualizations:
  - [`figures/target_distribution_and_qq.png`](figures/target_distribution_and_qq.png) (Empirical KDE, theoretical normal PDF fit, Normal Q-Q plot)
  - [`figures/grade_tiers_breakdown.png`](figures/grade_tiers_breakdown.png) (Academic tier count and percentage distribution)
- Exported audit artifacts:
  - [`reports/day2_part2_normality_tests.csv`](reports/day2_part2_normality_tests.csv)
  - [`reports/day2_part2_grade_tiers.csv`](reports/day2_part2_grade_tiers.csv)
  - [`reports/day2_part2_summary.md`](reports/day2_part2_summary.md)

### Day 2 (Part 3 of 4): Completed
- Built correlation engine: [`src/eda_correlations.py`](src/eda_correlations.py).
- Computed Pearson linear ($r$) and Spearman monotonic ($\rho$) correlation matrices with exact two-tailed $p$-values.
- Ranked all candidate predictors: Identified top positive drivers ($G2: r=+0.905, G1: r=+0.801, Medu: r=+0.217, higher: r=+0.182$) and strongest negative penalties ($failures: r=-0.360, goout: r=-0.133, Dalc: r=-0.055$).
- Screened for multicollinearity: Detected severe inter-predictor collinearity between $G1$ and $G2$ ($r = 0.852, p < 10^{-100}$), and moderate collinearity between parental education ($Medu-Fedu, r = 0.623$) and alcohol consumption ($Dalc-Walc, r = 0.648$).
- Generated publication-grade diagnostic plots:
  - [`figures/correlation_heatmap.png`](figures/correlation_heatmap.png) (Annotated lower-triangle correlation heatmap)
  - [`figures/top_correlations_bar.png`](figures/top_correlations_bar.png) (Ranked bar chart of top positive and negative predictors)
- Exported audit artifacts:
  - [`reports/day2_part3_correlation_matrix.csv`](reports/day2_part3_correlation_matrix.csv)
  - [`reports/day2_part3_feature_correlations_ranked.csv`](reports/day2_part3_feature_correlations_ranked.csv)
  - [`reports/day2_part3_summary.md`](reports/day2_part3_summary.md)

### Day 2 (Part 4 of 4): Completed
- Built comprehensive visual deep-dive module: [`src/eda_deep_dives.py`](src/eda_deep_dives.py).
- Bivariate Regression Trajectories: Fitted and plotted $G1 \rightarrow G3$ ($R^2 = 0.642, \beta_1 = 1.106$) and $G2 \rightarrow G3$ ($R^2 = 0.819, \beta_1 = 1.102$) demonstrating that Period 2 exams drive over 80% of final grade variability.
- Quantified failure penalty cliff: Mean scores drop sharply from 11.25 (0 failures) to 8.12 (1 failure) and 5.69 (3 failures).
- Analyzed parental education & aspiration interaction: Higher education aspirations (`higher`) serve as a resilient protective buffer, boosting grades across all parental education tiers.
- Generated high-resolution visualization suite (300 DPI):
  - [`figures/studytime_vs_grade.png`](figures/studytime_vs_grade.png)
  - [`figures/prior_grades_vs_final.png`](figures/prior_grades_vs_final.png)
  - [`figures/absences_failures_effect.png`](figures/absences_failures_effect.png)
  - [`figures/parental_edu_and_aspirations.png`](figures/parental_edu_and_aspirations.png)
- Exported audit artifacts:
  - [`reports/day2_part4_deep_dive_metrics.csv`](reports/day2_part4_deep_dive_metrics.csv)
  - [`reports/day2_part4_summary.md`](reports/day2_part4_summary.md)

### Day 3 (Part 1 of 4): Completed
- Formulated closed-form Ordinary Least Squares (OLS) Normal Equations matrix solution: $\hat{\beta} = (X^T X)^{-1} X^T y$ with analytical standard errors, $t$-statistics, and exact $p$-values.
- Developed univariate modeling engine: [`src/baseline_univariate_models.py`](src/baseline_univariate_models.py).
- Fitted and benchmarked 7 candidate univariate baselines on out-of-sample test data:
  - Period 2 Exam ($G2$): $R^2 = 0.794, \text{RMSE} = 2.04, \beta_1 = 1.108$ ($p < 10^{-100}$)
  - Prior Average Grade: $R^2 = 0.749, \text{RMSE} = 2.24, \beta_1 = 1.217$ ($p < 10^{-100}$)
  - Period 1 Exam ($G1$): $R^2 = 0.609, \text{RMSE} = 2.80, \beta_1 = 1.134$ ($p < 10^{-60}$)
  - Maternal Education ($Medu$): $R^2 = 0.060, \text{RMSE} = 4.34, \beta_1 = 0.869$ ($p < 0.001$)
  - Study Time ($studytime$): $R^2 = 0.016, \text{RMSE} = 4.45, \beta_1 = 0.501$ ($p = 0.11$)
  - Absences ($absences$): $R^2 = 0.002, \text{RMSE} = 4.48$
  - Past Failures ($failures$): Baseline penalty slope $\beta_1 = -2.445$ ($p < 10^{-10}$)
- Generated 4-panel diagnostic regression plot: [`figures/univariate_baselines_fit.png`](figures/univariate_baselines_fit.png).
- Exported audit artifacts:
  - [`reports/day3_part1_univariate_baselines.csv`](reports/day3_part1_univariate_baselines.csv)
  - [`reports/day3_part1_summary.md`](reports/day3_part1_summary.md)

### Day 3 (Part 2 of 4): Completed
- Developed multivariate progression framework: [`src/baseline_core_model.py`](src/baseline_core_model.py).
- Fitted and benchmarked 5 hierarchical baseline tiers on train and out-of-sample test data:
  - Tier 1 (Univariate $G2$): Test $R^2 = 0.7936, \text{RMSE} = 2.036, \text{AIC} = 116.35$
  - Tier 2 (Bivariate $G1 + G2$): Test $R^2 = 0.7909, \text{RMSE} = 2.049, \text{AIC} = 119.35$
  - Tier 3 (Trivariate Core $G1 + G2 + studytime$): Test $R^2 = 0.7920, \text{RMSE} = 2.044, \text{AIC} = 120.95$
  - Tier 4 (Core + Risk Factors $G1+G2+studytime+failures+absences$): Test $R^2 = 0.7922, \text{RMSE} = 2.043, \text{AIC} = 124.88$
  - Tier 5 (Engineered Features Baseline): Test $R^2 = 0.7596, \text{RMSE} = 2.197, \text{AIC} = 136.37$
- Analyzed coefficient stabilization: Moving from univariate $G2$ to bivariate $G1+G2$ redistributes slope weight from 1.108 to $G2 (\beta = 0.985)$ and $G1 (\beta = 0.165)$. Adding $studytime$ yields a positive slope lift $\beta = +0.102$.
- Generated visual diagnostics:
  - [`figures/model_progression_r2_rmse.png`](figures/model_progression_r2_rmse.png) (Dual-axis $R^2$ vs RMSE progression)
  - [`figures/baseline_coefficients_comparison.png`](figures/baseline_coefficients_comparison.png) (Comparative coefficient shifts across tiers)
- Exported audit artifacts:
  - [`reports/day3_part2_model_progression.csv`](reports/day3_part2_model_progression.csv)
  - [`reports/day3_part2_summary.md`](reports/day3_part2_summary.md)

### Day 3 (Part 3 of 4): Completed
- Built Gauss-Markov diagnostic suite: [`src/baseline_assumptions.py`](src/baseline_assumptions.py).
- Verified the 5 Gauss-Markov BLUE conditions on the Academic Core Model ($G1, G2, studytime$):
  - A1 (Linearity): Satisfied (Affine linear combination).
  - A2 (Zero Conditional Mean): Satisfied ($\text{Mean}(e) = -1.35 \times 10^{-14}, \max |r| = 1.60 \times 10^{-15}$).
  - A3 (Full Rank): Satisfied ($\text{rank}(X) = 4/4$, Condition No. = 66.36).
  - A4 (Homoscedasticity): Breusch-Pagan test $\text{LM} = 17.13, p = 6.63 \times 10^{-4}$ indicates mild heteroscedasticity caused by low-end zero-score dropouts.
  - A5 (No Autocorrelation): Durbin-Watson $d = 2.067$ (falls cleanly within [1.80, 2.20] uncorrelated corridor).
- Generated 4-in-1 publication diagnostic plot: [`figures/baseline_residual_diagnostics.png`](figures/baseline_residual_diagnostics.png) (Residuals vs Fitted, Normal Q-Q, Scale-Location, Residuals vs Leverage with Cook's distance).
- Exported audit artifacts:
  - [`reports/day3_part3_gauss_markov_tests.csv`](reports/day3_part3_gauss_markov_tests.csv)
  - [`reports/day3_part3_summary.md`](reports/day3_part3_summary.md)

### Day 3 (Part 4 of 4): Completed
- Formulated and built VIF multicollinearity engine: [`src/baseline_vif_multicollinearity.py`](src/baseline_vif_multicollinearity.py).
- Conducted full VIF and Tolerance audit across all candidate predictors:
  - Identified primary collinear pair: $G1$ ($\text{VIF} = 4.00, \text{Tolerance} = 0.250$) and $G2$ ($\text{VIF} = 3.97, \text{Tolerance} = 0.252$).
  - Identified social lifestyle collinearity: $Walc$ ($\text{VIF} = 2.25$) and $Dalc$ ($\text{VIF} = 1.86$).
  - Identified parental education assortativity: $Medu$ ($\text{VIF} = 1.80$) and $Fedu$ ($\text{VIF} = 1.75$).
- Evaluated engineered dimensional solution: Substituting $G1$ and $G2$ with `prior_avg_grade` collapsed the maximum VIF down to 1.56, eliminating all collinear instability.
- Generated publication-grade horizontal ranking chart: [`figures/vif_predictors_bar.png`](figures/vif_predictors_bar.png) with benchmark guidelines at 2.5, 5.0, and 10.0.
- Established theoretical rationale for Day 4 regularization (Ridge $L_2$ and Lasso $L_1$).
- Exported audit artifacts:
  - [`reports/day3_part4_vif_analysis.csv`](reports/day3_part4_vif_analysis.csv)
  - [`reports/day3_part4_summary.md`](reports/day3_part4_summary.md)

### Day 4 (Part 1 of 4): Completed
- Trained unconstrained Multiple Linear Regression (OLS) across all 43 engineered predictors: [`src/model_full_ols.py`](src/model_full_ols.py).
- Evaluated model fit and overfitting penalties:
  - In-Sample Train $R^2 = 0.8529$, Out-of-Sample Test $R^2 = 0.7712$.
  - Adjusted Test $R^2 = 0.4902$ (a steep drop reflecting severe parameter proliferation penalty with $p = 43$ on $N_{\text{test}} = 79$).
  - Test $\text{RMSE} = 2.143$, $\text{MAE} = 1.545$, $\text{AIC} = 208.64$, $\text{BIC} = 312.89$.
- Computed analytical standard errors, $t$-statistics, and two-tailed $p$-values for all 43 slope coefficients. Identified top positive drivers ($G2: \beta = 0.750, \text{prior\_avg\_grade}: \beta = 0.382, famrel: \beta = 0.302$) and drag factors ($activities: \beta = -0.499$).
- Generated 300 DPI visualization: [`figures/full_ols_coefficients.png`](figures/full_ols_coefficients.png) (Top 15 regression coefficients ranked by magnitude).
- Exported audit artifacts:
  - [`reports/day4_part1_full_ols_results.csv`](reports/day4_part1_full_ols_results.csv)
  - [`reports/day4_part1_summary.md`](reports/day4_part1_summary.md)

### Day 4 (Part 2 of 4): Completed
- Formulated and implemented Ridge Regression ($L_2$ Regularization) with standardized regressors: [`src/model_ridge.py`](src/model_ridge.py).
- Executed 5-fold cross-validation (`RidgeCV`) across 100 log-spaced candidate penalties $\alpha \in [10^{-3}, 10^3]$, determining optimal penalty parameter $\alpha^* = 15.199$.
- Evaluated bias-variance tradeoff:
  - Test $R^2 = 0.7698, \text{RMSE} = 2.150, \text{MAE} = 1.555$.
  - Compressed maximum coefficient magnitude from 2.718 (OLS) to 2.325 (Ridge) and mean coefficient magnitude from 0.203 to 0.193, dampening high-variance sampling noise.
- Generated publication-grade diagnostic plots (300 DPI):
  - [`figures/ridge_trace_plot.png`](figures/ridge_trace_plot.png) (Regularization trace path showing continuous shrinkage of 43 features as $\alpha \to \infty$).
  - [`figures/ridge_cv_mse_curve.png`](figures/ridge_cv_mse_curve.png) (Out-of-sample Test MSE curve highlighting minimum valley at $\alpha^* = 15.199$).
- Exported audit artifacts:
  - [`reports/day4_part2_ridge_results.csv`](reports/day4_part2_ridge_results.csv)
  - [`reports/day4_part2_summary.md`](reports/day4_part2_summary.md)

### Day 4 (Part 3 of 4): Completed
- Formulated and implemented Lasso Regression ($L_1$ Regularization) with automated sparse feature selection: [`src/model_lasso.py`](src/model_lasso.py).
- Executed 5-fold cross-validation (`LassoCV`) across 120 candidate penalty parameters $\alpha \in [10^{-4}, 10^{0.5}]$, finding optimal parameter $\alpha^* = 0.1060$.
- Achieved massive model parsimony: Automatically pruned 27 non-essential/noisy regressors (62.8% sparsity rate), retaining exactly 16 core active features.
- Performance breakthrough:
  - Highest Out-of-Sample Test $R^2 = 0.7949$ (surpassing both OLS at 0.7712 and Ridge at 0.7698).
  - Massive surge in Adjusted Test $R^2$ to $0.7420$ (compared to $0.4902$ in unregularized OLS).
  - Lowest Test RMSE ($2.029$) and lowest AIC ($145.82$ vs $208.46$).
- Generated publication-grade diagnostic plots (300 DPI):
  - [`figures/lasso_trace_plot.png`](figures/lasso_trace_plot.png) (Lasso regularization path displaying sharp parameter elimination to zero).
  - [`figures/lasso_selected_features_bar.png`](figures/lasso_selected_features_bar.png) (Bar chart of the 16 retained active predictors).
- Exported audit artifacts:
  - [`reports/day4_part3_lasso_results.csv`](reports/day4_part3_lasso_results.csv)
  - [`reports/day4_part3_selected_features.csv`](reports/day4_part3_selected_features.csv)
  - [`reports/day4_part3_summary.md`](reports/day4_part3_summary.md)
