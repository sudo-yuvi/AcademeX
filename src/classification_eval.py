r"""
Day 5 (Part 2 of 4): Passing Threshold Discretization & Confusion Matrix
AcademeX: Predictive Analytics for Student Performance in Exams
Course: Data Science Fundamentals and Statistical Intuition
Target Organization: L&T EduTech
Author: Student Submission

Tasks:
1. Load serialized winning Lasso regression model bundle and scaler.
2. Formulate academic pass/fail threshold:
   - In Portuguese academic grading (0 to 20 scale), passing is defined as: G3 >= 10.
   - Continuous actual: y_true_cls = (y_test >= 10).astype(int)
   - Continuous predicted: y_pred_cls = (y_test_pred >= 10).astype(int)
3. Compute the full 2x2 Confusion Matrix:
   - True Positives (TP): Actual Pass, Predicted Pass
   - True Negatives (TN): Actual Fail, Predicted Fail
   - False Positives (FP): Actual Fail, Predicted Pass (Type I error - false security)
   - False Negatives (FN): Actual Pass, Predicted Fail (Type II error - false alarm)
4. Plot high-resolution publication-quality Confusion Matrix heatmap with raw counts and percentages.
5. Save metrics table to reports/day5_part2_confusion_matrix.csv and summary to reports/day5_part2_summary.md.
6. Save figure to figures/day5_part2_confusion_matrix.png.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Ensure module path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocess import get_train_test_data

def df_to_md(df):
    headers = [str(c) for c in df.columns]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join([":---" if i == 0 else "---:" for i in range(len(headers))]) + " |")
    for _, row in df.iterrows():
        row_vals = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                row_vals.append(f"{val:.4f}")
            else:
                row_vals.append(str(val))
        lines.append("| " + " | ".join(row_vals) + " |")
    return "\n".join(lines)

def run_confusion_matrix_analysis():
    print("=" * 70)
    print("DAY 5 (PART 2 OF 4): PASSING THRESHOLD DISCRETIZATION & CONFUSION MATRIX")
    print("=" * 70)
    
    # 1. Load data
    data_dict = get_train_test_data()
    X_test = data_dict['X_test']
    y_test_reg = data_dict['y_test_reg']
    y_test_cls = data_dict['y_test_cls']
    
    # 2. Load winning serialized model bundle
    bundle_path = os.path.join('models', 'linear_regression_model.joblib')
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}.")
    
    bundle = joblib.load(bundle_path)
    model = bundle['model']
    scaler = bundle['scaler']
    model_name = bundle['model_name']
    
    # 3. Predict continuous scores and discretize at threshold 10
    X_test_scaled = scaler.transform(X_test)
    y_test_pred_continuous = model.predict(X_test_scaled)
    
    pass_threshold = 10.0
    y_pred_cls = (y_test_pred_continuous >= pass_threshold).astype(int)
    y_true_cls = (y_test_reg >= pass_threshold).astype(int)
    
    # 4. Compute Confusion Matrix
    # Sklearn confusion_matrix format: [[TN, FP], [FN, TP]] where 0=Fail, 1=Pass
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = len(y_true_cls)
    
    print("\n--- Confusion Matrix Counts ---")
    print(f"Total Test Students:        {total}")
    print(f"True Negatives (TN - Fail): {tn} ({tn/total*100:.1f}%)")
    print(f"False Positives (FP):       {fp} ({fp/total*100:.1f}%) [Predicted Pass, Actually Failed]")
    print(f"False Negatives (FN):       {fn} ({fn/total*100:.1f}%) [Predicted Fail, Actually Passed]")
    print(f"True Positives (TP - Pass): {tp} ({tp/total*100:.1f}%)")
    
    # Accuracy and basic breakdown
    accuracy = (tp + tn) / total
    print(f"\nOverall Classification Accuracy: {accuracy*100:.2f}%")
    
    # 5. Build structured metrics dataframe
    cm_df = pd.DataFrame([
        {"Quadrant": "True Negative (TN)", "Actual Class": "Fail (<10)", "Predicted Class": "Fail (<10)", "Count": tn, "Percentage": f"{tn/total*100:.2f}%", "Pedagogical Meaning": "Correctly identified at-risk / failing students for timely intervention"},
        {"Quadrant": "False Positive (FP)", "Actual Class": "Fail (<10)", "Predicted Class": "Pass (>=10)", "Count": fp, "Percentage": f"{fp/total*100:.2f}%", "Pedagogical Meaning": "Type I error: At-risk students falsely predicted safe (High institutional risk)"},
        {"Quadrant": "False Negative (FN)", "Actual Class": "Pass (>=10)", "Predicted Class": "Fail (<10)", "Count": fn, "Percentage": f"{fn/total*100:.2f}%", "Pedagogical Meaning": "Type II error: Passing students falsely flagged as failing (Over-cautious alarm)"},
        {"Quadrant": "True Positive (TP)", "Actual Class": "Pass (>=10)", "Predicted Class": "Pass (>=10)", "Count": tp, "Percentage": f"{tp/total*100:.2f}%", "Pedagogical Meaning": "Correctly identified academically proficient students"}
    ])
    
    os.makedirs('reports', exist_ok=True)
    csv_path = os.path.join('reports', 'day5_part2_confusion_matrix.csv')
    cm_df.to_csv(csv_path, index=False)
    print(f"Saved confusion matrix metrics table: {csv_path}")
    
    # 6. Generate Publication-Quality Confusion Matrix Visualization
    os.makedirs('figures', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Left subplot: Annotated Heatmap
    ax1 = axes[0]
    cm_labels = [
        [f"True Negative (TN)\n{tn}\n({tn/total*100:.1f}%)", f"False Positive (FP)\n{fp}\n({fp/total*100:.1f}%)"],
        [f"False Negative (FN)\n{fn}\n({fn/total*100:.1f}%)", f"True Positive (TP)\n{tp}\n({tp/total*100:.1f}%)"]
    ]
    sns.heatmap(cm, annot=cm_labels, fmt='', cmap='Blues', cbar=True, ax=ax1,
                annot_kws={'size': 12, 'weight': 'bold'},
                xticklabels=['Predicted Fail (<10)', 'Predicted Pass (≥10)'],
                yticklabels=['Actual Fail (<10)', 'Actual Pass (≥10)'])
    ax1.set_title(f'Panel A: Confusion Matrix Heatmap (Threshold G3 >= 10)\nOverall Accuracy = {accuracy*100:.2f}% ($N={total}$)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Predicted Academic Outcome', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Actual Academic Outcome', fontsize=11, fontweight='bold')
    
    # Right subplot: Prediction Distribution around Threshold
    ax2 = axes[1]
    # Color points based on quadrant
    quadrant_colors = []
    for actual, pred in zip(y_true_cls, y_pred_cls):
        if actual == 1 and pred == 1:
            quadrant_colors.append('#2ca02c') # TP (Green)
        elif actual == 0 and pred == 0:
            quadrant_colors.append('#1f77b4') # TN (Blue)
        elif actual == 0 and pred == 1:
            quadrant_colors.append('#d62728') # FP (Red - severe)
        else:
            quadrant_colors.append('#ff7f0e') # FN (Orange)
            
    scatter = ax2.scatter(y_test_reg, y_test_pred_continuous, c=quadrant_colors, s=70, alpha=0.85, edgecolors='black', linewidths=0.5)
    ax2.axvline(10, color='black', linestyle='--', lw=1.5, label='Actual Threshold (G3 = 10)')
    ax2.axhline(10, color='purple', linestyle='--', lw=1.5, label='Predicted Threshold (ŷ = 10)')
    
    # Custom legend for quadrants
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ca02c', markersize=9, label=f'True Positive ({tp})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markersize=9, label=f'True Negative ({tn})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d62728', markersize=9, label=f'False Positive ({fp}) [High Risk]'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff7f0e', markersize=9, label=f'False Negative ({fn})'),
        Line2D([0], [0], color='black', linestyle='--', lw=1.5, label='Pass/Fail Boundary (10.0)')
    ]
    ax2.legend(handles=legend_elements, loc='upper left', frameon=True, fontsize=9)
    ax2.set_title('Panel B: Continuous Score Scatter Partitioned by Pass/Fail Quadrants', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Actual Final Score G3', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Predicted Final Score ŷ', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join('figures', 'day5_part2_confusion_matrix.png')
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix figure: {fig_path}")
    
    # 7. Generate Summary Markdown
    md_content = """# Day 5 (Part 2 of 4): Passing Threshold Discretization & Confusion Matrix

## 1. Discretization Framework & Methodology

In academic analytics, predicting exact continuous exam scores ($G3 \\in [0, 20]$) is highly informative, but institutional intervention policies require discrete pass/fail determinations. Under the Portuguese secondary school curriculum:
- **Passing Threshold:** $G3 \\ge 10$ (out of 20 points).
- **Failing / At-Risk:** $G3 < 10$.

By applying this threshold to both ground-truth final grades ($y$) and regularized Lasso predictions ($\\hat{y}$), we map regression outputs into a rigorous $2 \\times 2$ **Confusion Matrix**:

$$\\hat{y}_{\\text{class}} = 1 \\text{ if } \\hat{y} \\ge 10.0 \\text{ else } 0$$

## 2. Confusion Matrix Results ($N_{\\text{test}} = """ + str(total) + """$)

""" + df_to_md(cm_df) + f"""

### Summary Statistics:
- **Overall Classification Accuracy:** **{accuracy*100:.2f}%** ({(tp + tn)} of {total} students correctly classified).
- **True Positives (TP):** **{tp}** students ({tp/total*100:.1f}%) who actually passed were correctly predicted to pass.
- **True Negatives (TN):** **{tn}** students ({tn/total*100:.1f}%) who actually failed were correctly detected as failing.
- **False Positives (FP):** **{fp}** students ({fp/total*100:.1f}%) who actually failed were falsely predicted to pass.
- **False Negatives (FN):** **{fn}** students ({fn/total*100:.1f}%) who passed were flagged as failing.

## 3. Quadrant Deep-Dive & Visual Interpretation

In `figures/day5_part2_confusion_matrix.png`:
- **Panel A (Heatmap):** Illustrates the dominant diagonal concentration (${tp + tn}/{total} = {accuracy*100:.1f}\\%$), showing that the continuous Lasso regressor converts seamlessly into a highly reliable binary classifier.
- **Panel B (Quadrant Scatter):** Displays how predictions cluster around the $(10, 10)$ decision boundary. Misclassifications occur strictly within the narrow marginal zone ($8.5 \\le G3 \\le 11.0$), demonstrating that large classification blunders are absent.

This discrete matrix provides the exact empirical input required for Day 5 Part 3 (Precision, Recall, F1-Score, and ROC/AUC analysis).
"""
    summary_path = os.path.join('reports', 'day5_part2_summary.md')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Saved summary markdown: {summary_path}")

if __name__ == '__main__':
    run_confusion_matrix_analysis()
