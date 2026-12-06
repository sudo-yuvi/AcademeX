# AcademeX: Predictive Analytics for Student Performance in Exams
**Course:** Data Science Fundamentals and Statistical Intuition  
**Target:** L&T EduTech Project-1 Submission  
**Repository:** [https://github.com/sudo-yuvi/AcademeX](https://github.com/sudo-yuvi/AcademeX)  

---

## 📌 Project Overview
**AcademeX** is an end-to-end machine learning and statistical intuition project developed to forecast student examination scores ($G3$) using demographic, social, and academic behavioral indicators. The project leverages Multiple Linear Regression alongside regularized models (Ridge and Lasso) and translates regression outputs into academic classification metrics (Confusion Matrix, Precision, Recall, F1-Score) based on standard passing criteria ($G3 \ge 10/20$).

---

## 📅 7-Day Project Plan

For full details, see [`plan.md`](plan.md).

- **Day 1 (Completed ✅):** Data Collection, Preprocessing, Encoding & Feature Engineering (`prior_avg_grade`, `support_index`, `passed`).
- **Day 2 (Completed ✅):** Exploratory Data Analysis (EDA) & Statistical Intuition.
  - **Part 1/4 (Completed ✅):** Univariate Descriptive Statistics & Feature Profiling (`src/eda_descriptive_stats.py`, `reports/`).
  - **Part 2/4 (Completed ✅):** Target Variable Distribution, Q-Q Plot & Normality Testing (`src/eda_target_normality.py`, `figures/`).
  - **Part 3/4 (Completed ✅):** Correlation & Multicollinearity Analysis (`src/eda_correlations.py`, `figures/correlation_heatmap.png`, `reports/`).
  - **Part 4/4 (Completed ✅):** Feature Deep Dives & Longitudinal Visualizations (`src/eda_deep_dives.py`, `figures/`).
- **Day 3 (Completed ✅):** Baseline Regression & Theoretical Foundations.
  - **Part 1/4 (Completed ✅):** OLS Mathematical Formulation & Univariate Baselines (`src/baseline_univariate_models.py`, `figures/`).
  - **Part 2/4 (Completed ✅):** Academic Core Baseline & Multivariate Progression (`src/baseline_core_model.py`, `figures/`).
  - **Part 3/4 (Completed ✅):** Gauss-Markov Assumptions Verification & Residual Diagnostics (`src/baseline_assumptions.py`, `figures/`).
  - **Part 4/4 (Completed ✅):** Multicollinearity Diagnostics & Variance Inflation Factor (`src/baseline_vif_multicollinearity.py`, `figures/`).
- **Day 4 (Completed ✅):** Multiple Linear Regression & Regularization (Ridge / Lasso / Elastic Net).
  - **Part 1/4 (Completed ✅):** Full Multiple Linear Regression (OLS with 43 features) (`src/model_full_ols.py`, `figures/`).
  - **Part 2/4 (Completed ✅):** Ridge Regression ($L_2$ Regularization) & Alpha CV (`src/model_ridge.py`, `figures/`).
  - **Part 3/4 (Completed ✅):** Lasso Regression ($L_1$ Regularization) & Sparse Feature Selection (`src/model_lasso.py`, `figures/`).
  - **Part 4/4 (Completed ✅):** Tri-Model Comparative Synthesis & Model Serialization (`src/model_comparison.py`, `models/linear_regression_model.joblib`).
- **Day 5 (Completed ✅):** Model Evaluation, Diagnostics & Classification (Confusion Matrix).
  - **Part 1/4 (Completed ✅):** Continuous Regression Diagnostics & Error Analysis (`src/model_diagnostics.py`, `figures/day5_part1_continuous_diagnostics.png`, `reports/day5_part1_summary.md`).
  - **Part 2/4 (Completed ✅):** Passing Threshold Discretization & Confusion Matrix (`src/classification_eval.py`, `figures/day5_part2_confusion_matrix.png`, `reports/day5_part2_summary.md`).
  - **Part 3/4 (Completed ✅):** Classification Metrics, Precision-Recall & ROC/AUC (`src/classification_metrics.py`, `figures/day5_part3_roc_pr_curves.png`, `reports/day5_part3_summary.md`).
  - **Part 4/4 (Completed ✅):** Pedagogical Error Cost Analysis & Asymmetric Loss (`src/pedagogical_cost_analysis.py`, `figures/day5_part4_cost_utility_curve.png`, `reports/day5_part4_summary.md`).
- **Day 6 (Completed ✅):** Interactive Prediction & Academic Advisory System Deployment.
  - **Part 1/4 (Completed ✅):** Prediction Engine Architecture & Pipeline Packaging (`src/deployment.py`, `reports/day6_part1_summary.md`).
  - **Part 2/4 (Completed ✅):** Advisory Engine & Academic Risk Tier Stratification (`src/advisory_engine.py`, `figures/day6_part2_risk_tiers_distribution.png`, `reports/day6_part2_summary.md`).
  - **Part 3/4 (Completed ✅):** Interactive Command-Line Interface (CLI) System (`src/cli_app.py`, `reports/day6_part3_summary.md`).
  - **Part 4/4 (Completed ✅):** Batch Prediction Pipeline & Deployment Verification (`src/batch_prediction.py`, `reports/day6_part4_batch_predictions.csv`, `reports/day6_part4_summary.md`).
- **Day 7 (Completed ✅):** Final Project Report & Submission-ready PDF Generation.
  - **Part 1/4 (Completed ✅):** Report Architecture & Synthesis of Methodologies (`reports/day7_part1_report_structure.md`).
  - **Part 2/4 (Completed ✅):** Master Table & Metric Compilation (`src/compile_report_data.py`, `reports/day7_part2_master_tables.json`, `reports/day7_part2_summary.md`).
  - **Part 3/4 (Completed ✅):** Automated PDF Generation via ReportLab (`src/generate_pdf_report.py`, `Report.pdf` - 1.91 MB, 12 Pages with embedded figures and Source Code Appendix).
  - **Part 4/4 (Completed ✅):** Quality Audit & Final Portal Deliverable Verification (`reports/day7_part4_final_audit.md`).

---

## 📂 Repository Structure

```text
├── plan.md                          # Comprehensive 7-day working plan
├── README.md                        # Project documentation
├── .gitignore                       # Git ignore file
├── data/
│   ├── student-mat.csv              # Raw UCI Math student dataset
│   ├── student-por.csv              # Raw UCI Portuguese student dataset
│   └── student_clean.csv            # Cleaned, encoded & engineered dataset
├── src/
│   ├── preprocess.py                # Data loading, cleaning, encoding & splitting
│   ├── eda.py                       # Statistical visualizations and EDA scripts
│   ├── model.py                     # Linear Regression training, evaluation & diagnostics
│   └── deployment.py                # Interactive CLI prediction and recommendation system
├── figures/                         # High-resolution charts (300 DPI)
└── models/
    └── linear_regression_model.joblib # Serialized model bundle
```

---

## 🚀 Quickstart & Usage

### 1. Requirements
Ensure Python 3.10+ is installed along with dependencies:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn reportlab joblib
```

### 2. Preprocess Data
```bash
python src/preprocess.py
```

### 3. Run Exploratory Data Analysis (EDA)
```bash
python src/eda.py
```

### 4. Train & Evaluate Models
```bash
python src/model.py
```

### 5. Run Interactive Prediction Deployment
```bash
python src/deployment.py
```

---

## 📊 Key Results Benchmark
- **Linear Regression $R^2$:** ~0.77 - 0.79
- **Root Mean Squared Error (RMSE):** ~2.04 - 2.14 grade points
- **Classification Accuracy ($G3 \ge 10$):** ~81.0%
- **F1-Score:** ~0.835
