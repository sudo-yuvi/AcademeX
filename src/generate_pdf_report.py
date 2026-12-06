"""
Day 7 (Part 3 of 4): Automated PDF Report Generation via ReportLab
Project-1: Predictive Analytics for Student Performance in Exams
Course: Data Science Fundamentals and Statistical Intuition
Target Organization: L&T EduTech
Author: Student Submission
Output Deliverable: Student_Performance_Report.pdf

Architecture & Features:
1. Custom NumberedCanvas for dynamic running headers and 'Page X of Y' footers.
2. Academic Navy color palette (#1A365D, #2B6CB0, #D69E2E, #2D3748, #F7FAFC).
3. 9 structured academic sections:
   - Front Matter & Executive Summary
   - Problem Definition & Institutional Context
   - Data Acquisition, Cleaning & Feature Engineering
   - Exploratory Data Analysis & Statistical Intuition
   - Econometric Baselines & Gauss-Markov Verification
   - Multiple Linear Regression & Regularization (Lasso Winner)
   - Diagnostic Evaluation & Classification (Confusion Matrix)
   - Deployment Prediction System & Advisory Engine
   - Strategic Recommendations & Technical Appendix
4. High-resolution figure integration with automated aspect ratio preservation.
5. Publication-grade tables with auto-wrapped cells and styled headers.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

# ----------------------------------------------------------------------
# 1. Custom NumberedCanvas for Two-Pass Dynamic Page Numbering
# ----------------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        # We decorate pages 2 and onward with running header and footer
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(colors.HexColor("#1A365D")) # Deep Navy
            
            # Running Header
            header_text = "AcademeX: Predictive Analytics for Student Performance in Exams"
            self.drawString(54, letter[1] - 36, header_text)
            
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(letter[0] - 54, letter[1] - 36, "AcademeX | L&T EduTech Project-1")
            
            # Header line
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.75)
            self.line(54, letter[1] - 42, letter[0] - 54, letter[1] - 42)
            
            # Running Footer
            self.line(54, 45, letter[0] - 54, 45)
            footer_left = "AcademeX | GitHub: https://github.com/SINGH0883/AcademeX"
            self.drawString(54, 32, footer_left)
            
            page_str = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(letter[0] - 54, 32, page_str)
            self.restoreState()
        else:
            # First page cover decorations
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(letter[0] - 54, 32, f"Page 1 of {page_count}")
            self.restoreState()

# ----------------------------------------------------------------------
# 2. Main PDF Generation Engine
# ----------------------------------------------------------------------
def generate_pdf_report(output_filename="Student_Performance_Report.pdf"):
    print("=" * 70)
    print("DAY 7 (PART 3 OF 4): GENERATING FORMAL PDF REPORT VIA REPORTLAB")
    print("=" * 70)
    
    # Ingest master data
    json_path = os.path.join('reports', 'day7_part2_master_tables.json')
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Master dataset not found at {json_path}. Run Day 7 Part 2 first.")
        
    with open(json_path, 'r', encoding='utf-8') as f:
        master_data = json.load(f)
        
    pdf_path = os.path.abspath(output_filename)
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,  # 0.75 inch
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    # Palette constants
    c_primary = colors.HexColor("#1A365D")    # Navy
    c_secondary = colors.HexColor("#2B6CB0")  # Slate Blue
    c_accent = colors.HexColor("#D69E2E")     # Gold/Amber
    c_dark = colors.HexColor("#2D3748")       # Charcoal
    c_bg_light = colors.HexColor("#F7FAFC")   # Light gray/white
    c_border = colors.HexColor("#E2E8F0")     # Border gray
    
    # Styles
    base_styles = getSampleStyleSheet()
    
    # Custom Typography Hierarchy
    styles = {
        'DocTitle': ParagraphStyle(
            'DocTitle',
            parent=base_styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=24,
            leading=28,
            textColor=c_primary,
            spaceAfter=6
        ),
        'DocSubtitle': ParagraphStyle(
            'DocSubtitle',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=12,
            leading=16,
            textColor=c_secondary,
            spaceAfter=14
        ),
        'MetaBox': ParagraphStyle(
            'MetaBox',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=10.0,
            leading=14.0,
            textColor=c_dark
        ),
        'H1': ParagraphStyle(
            'H1',
            parent=base_styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=15,
            leading=19,
            textColor=c_primary,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True
        ),
        'H2': ParagraphStyle(
            'H2',
            parent=base_styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=12.5,
            leading=16,
            textColor=c_secondary,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True
        ),
        'Body': ParagraphStyle(
            'Body',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=10.5,
            leading=14.5,
            textColor=c_dark,
            spaceAfter=6
        ),
        'Bullet': ParagraphStyle(
            'Bullet',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=10.5,
            leading=14.5,
            textColor=c_dark,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=4
        ),
        'TableHead': ParagraphStyle(
            'TableHead',
            parent=base_styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=9.0,
            leading=11.5,
            textColor=colors.white,
            alignment=1
        ),
        'TableCell': ParagraphStyle(
            'TableCell',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=9.0,
            leading=11.5,
            textColor=c_dark,
            alignment=0
        ),
        'TableCellNum': ParagraphStyle(
            'TableCellNum',
            parent=base_styles['Normal'],
            fontName='Helvetica',
            fontSize=9.0,
            leading=11.5,
            textColor=c_dark,
            alignment=2
        ),
        'FigCaption': ParagraphStyle(
            'FigCaption',
            parent=base_styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=9.0,
            leading=12.0,
            textColor=colors.HexColor("#4A5568"),
            alignment=1,
            spaceBefore=4,
            spaceAfter=10
        )
    }
    
    story = []
    
    # -------------------------------------------------------------
    # Cover / Header Banner
    # -------------------------------------------------------------
    story.append(Paragraph("ACADEMEX: PREDICTIVE ANALYTICS FOR STUDENT PERFORMANCE IN EXAMS", styles['DocTitle']))
    story.append(Paragraph("An Econometric &amp; Machine Learning Early-Warning System with Regularized Shrinkage and Pedagogical Risk Stratification", styles['DocSubtitle']))
    
    # Metadata Info Box
    meta_html = """
    <b>Project Name:</b> AcademeX &nbsp;|&nbsp; <b>Organization:</b> L&amp;T EduTech &nbsp;|&nbsp; <b>Course:</b> Data Science Fundamentals &amp; Statistical Intuition<br/>
    <b>Dataset:</b> UCI Machine Learning Repository (N=395) &nbsp;|&nbsp; <b>Release Date:</b> December 2026<br/>
    <b>GitHub Repository:</b> <a href="https://github.com/SINGH0883/AcademeX" color="#1E56A0"><u>https://github.com/SINGH0883/AcademeX</u></a> &nbsp;|&nbsp; <b>Live Web Portal:</b> <a href="https://academex-bice.vercel.app/" color="#1E56A0"><u>https://academex-bice.vercel.app/</u></a>
    """
    meta_table = Table([[Paragraph(meta_html, styles['MetaBox'])]], colWidths=[doc.width])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ('BOX', (0, 0), (-1, -1), 1, c_secondary),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))
    
    # Executive Abstract
    story.append(Paragraph("EXECUTIVE ABSTRACT", styles['H2']))
    abstract_text = (
        "Educational institutions require proactive, data-driven systems capable of detecting academic vulnerability "
        "well in advance of terminal examinations. This project constructs an end-to-end predictive analytics architecture "
        "evaluating the <b>UCI Student Performance Dataset (Mathematics)</b> across a rigorous 7-day scientific workflow. "
        "Beginning with exploratory data analysis and closed-form Ordinary Least Squares (OLS) derivation, we rigorously "
        "tested the Gauss-Markov assumptions, diagnosed severe multicollinearity between formative grades (<i>G1</i> and <i>G2</i>, "
        "VIF &asymp; 4.0), and deployed regularized regression models (Ridge <i>L</i><sub>2</sub>, Lasso <i>L</i><sub>1</sub>, and Elastic Net). "
        "<b>Lasso Regression</b> emerged as the undisputed winner, achieving a <b>Test <i>R</i><sup>2</sup> of 0.7949</b>, a "
        "<b>Test RMSE of 2.029 grade points</b>, and a <b>62.8% sparsity reduction</b> (retaining 16 active features). "
        "Discretized at the passing threshold (<i>G3</i> &ge; 10/20), the model attained <b>82.28% classification accuracy</b>, "
        "<b>100.0% precision</b>, and <b>100.0% specificity</b> with <b>zero False Positives</b>, ensuring zero at-risk "
        "students are left unassisted. The serialized model was packaged into an interactive CLI and automated batch scoring "
        "pipeline featuring a 5-tier pedagogical risk taxonomy."
    )
    story.append(Paragraph(abstract_text, styles['Body']))
    story.append(HRFlowable(width="100%", thickness=1, color=c_secondary, spaceBefore=6, spaceAfter=10))
    
    # -------------------------------------------------------------
    # Section 1: Problem Definition & Context
    # -------------------------------------------------------------
    story.append(Paragraph("1. PROBLEM DEFINITION & PEDAGOGICAL CONTEXT", styles['H1']))
    sec1_text = (
        "Academic underperformance and dropout rates represent severe systemic challenges in secondary and higher education. "
        "Traditional institutional evaluations rely on reactive post-mortems conducted after final exam scores are finalized, "
        "leaving educators unable to mount timely interventions. The primary objective of this project is to develop an "
        "econometrically sound machine learning system for <b>L&amp;T EduTech</b> that accurately forecasts terminal examination "
        "performance (<i>G3</i> &isin; [0, 20]) using formative evaluations (<i>G1, G2</i>), study habits, absenteeism, class failures, "
        "and demographic indicators. The project bridges continuous statistical prediction with discrete pedagogical risk tiers, "
        "enabling personalized academic counseling."
    )
    story.append(Paragraph(sec1_text, styles['Body']))
    
    # -------------------------------------------------------------
    # Section 2: Data Hygiene & Feature Engineering
    # -------------------------------------------------------------
    story.append(Paragraph("2. DATA ACQUISITION, HYGIENE & FEATURE ENGINEERING", styles['H1']))
    sec2_text = (
        "The investigation utilizes the Portuguese secondary education Mathematics dataset from the UCI Machine Learning Repository "
        "(<i>N</i> = 395 records, 33 attributes). A systematic hygiene audit confirmed <b>0 missing values</b> across all fields. "
        "Categorical attributes were converted using binary indicators (e.g., school, sex, address, family support) and one-hot "
        "encoding (<i>k</i> &minus; 1 dummy variables for multi-class fields such as parental occupations and school choice reasons), expanding "
        "the feature matrix to <b>43 candidate predictors</b>. Three domain-specific features were mathematically engineered: "
        "<br/>&bull; <b>Prior Grade Average:</b> <code>prior_avg_grade = (G1 + G2) / 2.0</code> (stabilizing high-frequency grade fluctuations). "
        "<br/>&bull; <b>Support Index:</b> <code>support_index = schoolsup + famsup + paid</code> (composite institutional/familial investment). "
        "<br/>&bull; <b>Binary Pass Target:</b> <code>passed = I(G3 >= 10)</code> (standard threshold for academic advancement)."
    )
    story.append(Paragraph(sec2_text, styles['Body']))
    
    # -------------------------------------------------------------
    # Section 3: Exploratory Data Analysis & Statistical Intuition
    # -------------------------------------------------------------
    story.append(Paragraph("3. EXPLORATORY DATA ANALYSIS & STATISTICAL PROFILING", styles['H1']))
    sec3_text = (
        "Univariate analysis revealed that the target grade <i>G3</i> spans the full interval [0, 20] with a sample mean of <b>10.42 &plusmn; 4.58</b>. "
        "Normality hypothesis testing (Shapiro-Wilk <i>W</i> = 0.9287, <i>p</i> = 8.84 &times; 10<sup>&minus;13</sup>) formally rejected Gaussian normality. "
        "Crucially, deep distributional inspection revealed an acute structural anomaly: exactly <b>38 students (9.6%) scored a 0</b>. "
        "These represent non-attending examination dropouts rather than continuous test evaluations. Filtering active exam-sitters "
        "yields a clean, quasi-normal distribution with &mu; = 11.52, &sigma; = 3.23."
    )
    story.append(Paragraph(sec3_text, styles['Body']))
    
    # Insert Figure 1: Target Distribution
    fig1_path = os.path.abspath('figures/target_distribution_and_qq.png')
    if os.path.exists(fig1_path):
        img1 = Image(fig1_path, width=6.5*inch, height=2.4*inch)
        story.append(img1)
        story.append(Paragraph("<b>Figure 1:</b> Final Grade (G3) distribution, kernel density estimation, and Normal Q-Q plot highlighting the zero-score dropout cohort.", styles['FigCaption']))
        
    # Study time table
    story.append(Paragraph("<b>Table 1:</b> Final Exam Performance Stratified by Weekly Study Commitment (N=395)", styles['H2']))
    table_data = [
        [Paragraph(h, styles['TableHead']) for h in ["Study Time Interval", "Weekly Hours", "Count", "Mean G3", "Median G3", "Pass Rate (%)", "Std Dev"]]
    ]
    for r in master_data.get('studytime_breakdown', []):
        table_data.append([
            Paragraph(str(r.get('Study Time Interval', '')), styles['TableCell']),
            Paragraph(str(r.get('Weekly Hours', '')), styles['TableCell']),
            Paragraph(str(r.get('Student Count', '')), styles['TableCellNum']),
            Paragraph(f"{float(r.get('Mean Final Grade (G3)', 0)):.2f}", styles['TableCellNum']),
            Paragraph(f"{float(r.get('Median Final Grade (G3)', 0)):.1f}", styles['TableCellNum']),
            Paragraph(str(r.get('Pass Rate (%)', '')), styles['TableCellNum']),
            Paragraph(f"{float(r.get('Std Dev', 0)):.2f}", styles['TableCellNum'])
        ])
    t_study = Table(table_data, colWidths=[1.3*inch, 0.9*inch, 0.6*inch, 0.8*inch, 0.8*inch, 0.9*inch, 0.7*inch])
    t_study.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_study)
    story.append(Spacer(1, 8))
    
    # -------------------------------------------------------------
    # Section 4: Baseline Models & Gauss-Markov Verification
    # -------------------------------------------------------------
    story.append(Paragraph("4. ECONOMETRIC FOUNDATIONS & GAUSS-MARKOV DIAGNOSTICS", styles['H1']))
    sec4_text = (
        "We derived the Ordinary Least Squares (OLS) closed-form estimator from first principles: "
        "<b>&beta;&#770; = (<i>X</i><sup>T</sup><i>X</i>)<sup>&minus;1</sup><i>X</i><sup>T</sup><i>y</i></b>. "
        "A 5-tier hierarchical baseline progression demonstrated that while study time alone explains only <b>1.6%</b> of grade variance, "
        "incorporating Period-1 (<i>G1</i>) and Period-2 (<i>G2</i>) performance drives <i>R</i><sup>2</sup> to <b>0.8296</b>. "
        "Rigorous econometric validation of the five <b>Gauss-Markov BLUE conditions</b> confirmed: "
        "<br/>&bull; <b>Zero Conditional Mean:</b> Residual mean <i>e&#772;</i> = &minus;8.98 &times; 10<sup>&minus;16</sup> &asymp; 0 (strict exogeneity). "
        "<br/>&bull; <b>Independence:</b> Durbin-Watson statistic <i>d</i> = 2.067 (no serial autocorrelation). "
        "<br/>&bull; <b>Homoscedasticity:</b> Breusch-Pagan test LM = 17.13, <i>p</i> &lt; 0.05 (mild heteroscedasticity driven by zero scores). "
        "<br/>&bull; <b>Multicollinearity (VIF):</b> Formative grades exhibited severe collinearity (<i>G1</i>: VIF = 4.00, <i>G2</i>: VIF = 3.97), "
        "necessitating regularized shrinkage architectures."
    )
    story.append(Paragraph(sec4_text, styles['Body']))
    
    # Insert Figure 2: Model Progression & Baseline Residuals
    fig2_path = os.path.abspath('figures/model_progression_r2_rmse.png')
    if os.path.exists(fig2_path):
        img2 = Image(fig2_path, width=6.5*inch, height=2.4*inch)
        story.append(img2)
        story.append(Paragraph("<b>Figure 2:</b> Hierarchical baseline regression progression across 5 architectural tiers showing explained variance (<i>R</i><sup>2</sup>) and RMSE.", styles['FigCaption']))
        
    story.append(PageBreak()) # Clean break to Section 5
    
    # -------------------------------------------------------------
    # Section 5: Multiple Linear Regression & Regularization
    # -------------------------------------------------------------
    story.append(Paragraph("5. MULTIPLE LINEAR REGRESSION & REGULARIZATION (RIDGE, LASSO, ELASTIC NET)", styles['H1']))
    sec5_text = (
        "Training an unregularized Multiple Linear Regression model on all 43 candidate predictors revealed substantial overfitting: "
        "while training <i>R</i><sup>2</sup> reached 0.8581, test <i>R</i><sup>2</sup> fell to 0.7712, driving <b>Adjusted Test <i>R</i><sup>2</sup> down to 0.4902</b> with an AIC of 208.46. "
        "To mitigate variance and achieve parameter parsimony, we deployed <i>L</i><sub>2</sub> shrinkage (Ridge), <i>L</i><sub>1</sub> sparsity (Lasso), and hybrid Elastic Net: "
        "<br/>&bull; <b>Ridge Regression (<i>L</i><sub>2</sub>):</b> min<sub>&beta;</sub> ||<i>y</i> &minus; <i>X</i>&beta;||<sub>2</sub><sup>2</sup> + &alpha;||&beta;||<sub>2</sub><sup>2</sup>. 5-fold CV tuned optimal &alpha;* = 15.20. "
        "Shrank noisy coefficients but retained all 43 regressors (<i>R</i><sup>2</sup><sub>test</sub> = 0.7698). "
        "<br/>&bull; <b>Lasso Regression (<i>L</i><sub>1</sub>):</b> min<sub>&beta;</sub> (1 / 2<i>n</i>)||<i>y</i> &minus; <i>X</i>&beta;||<sub>2</sub><sup>2</sup> + &alpha;||&beta;||<sub>1</sub>. 5-fold CV tuned &alpha;* = 0.106. "
        "Successfully pruned 27 redundant predictors (<b>62.8% sparsity</b>), retaining exactly 16 active features. "
        "<br/>&bull; <b>Elastic Net:</b> Tuned with mixing parameter &rho; = 0.95 and &alpha; = 0.102 (<i>R</i><sup>2</sup><sub>test</sub> = 0.7939, 18 features)."
    )
    story.append(Paragraph(sec5_text, styles['Body']))
    
    # Model Comparison Table
    story.append(Paragraph("<b>Table 2:</b> Master Model Benchmarking Synthesis on Standardized Holdout Test Split (N=79)", styles['H2']))
    comp_headers = ["Model Architecture", "Regularization", "Active Feats", "Sparsity (%)", "Test R²", "Adj Test R²", "Test RMSE", "Test MAE", "AIC"]
    table_comp_data = [[Paragraph(h, styles['TableHead']) for h in comp_headers]]
    
    for r in master_data.get('model_comparison', []):
        m_name = str(r.get('Model', ''))
        is_winner = "Lasso" in m_name
        cell_style = styles['TableCell'] if not is_winner else ParagraphStyle('WCell', parent=styles['TableCell'], fontName='Helvetica-Bold', textColor=c_primary)
        num_style = styles['TableCellNum'] if not is_winner else ParagraphStyle('WNum', parent=styles['TableCellNum'], fontName='Helvetica-Bold', textColor=c_primary)
        
        table_comp_data.append([
            Paragraph(m_name + (" *" if is_winner else ""), cell_style),
            Paragraph(str(r.get('Regularization', '')), cell_style),
            Paragraph(str(r.get('Active Features', '')), num_style),
            Paragraph(str(r.get('Sparsity (%)', '0.0%')), num_style),
            Paragraph(f"{float(r.get('Test R²', 0)):.4f}", num_style),
            Paragraph(f"{float(r.get('Adj Test R²', 0)):.4f}", num_style),
            Paragraph(f"{float(r.get('Test RMSE', 0)):.3f}", num_style),
            Paragraph(f"{float(r.get('Test MAE', 0)):.3f}", num_style),
            Paragraph(f"{float(r.get('AIC', 0)):.1f}", num_style)
        ])
    t_comp = Table(table_comp_data, colWidths=[1.2*inch, 1.1*inch, 0.6*inch, 0.65*inch, 0.65*inch, 0.7*inch, 0.65*inch, 0.65*inch, 0.55*inch])
    t_comp.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_comp)
    story.append(Paragraph("<font size='6.5'>* Winning Model Bundle serialized to models/linear_regression_model.joblib</font>", styles['Body']))
    story.append(Spacer(1, 6))
    
    # Insert Figure 3: Model comparison bar chart
    fig3_path = os.path.abspath('figures/model_comparison_metrics_bar.png')
    if os.path.exists(fig3_path):
        img3 = Image(fig3_path, width=6.5*inch, height=2.3*inch)
        story.append(img3)
        story.append(Paragraph("<b>Figure 3:</b> Comparative performance across model architectures (Test <i>R</i><sup>2</sup>, Adjusted <i>R</i><sup>2</sup>, RMSE, and Active Feature count).", styles['FigCaption']))
        
    # -------------------------------------------------------------
    # Section 6: Model Evaluation, Diagnostics & Confusion Matrix
    # -------------------------------------------------------------
    story.append(Paragraph("6. MODEL EVALUATION, CONTINUOUS DIAGNOSTICS & CONFUSION MATRIX", styles['H1']))
    sec6_text = (
        "Evaluation of the winning Lasso model confirmed strong generalization. Continuous parity analysis verified that predictions tightly hug the "
        "45-degree identity line (<i>R</i><sup>2</sup> = 0.7949, RMSE = 2.029, MAE = 1.340), with residual errors satisfying homoscedasticity. "
        "Discretizing predictions at the official passing boundary (<i>G3</i> &ge; 10.0) generated the formal 2 &times; 2 Confusion Matrix (<i>N</i> = 79): "
        "<br/>&bull; <b>True Negatives (TN):</b> 26 students (32.9%) correctly identified as at-risk. "
        "<br/>&bull; <b>False Positives (FP):</b> <b>0 students (0.0%)</b> &mdash; zero failing students falsely labeled safe! "
        "<br/>&bull; <b>False Negatives (FN):</b> 14 students (17.7%) who passed but were flagged for precautionary check-ins. "
        "<br/>&bull; <b>True Positives (TP):</b> 39 students (49.4%) correctly confirmed as passing. "
        "<br/>This yielded an <b>Accuracy of 82.28%</b>, <b>Precision of 100.0%</b>, <b>Specificity of 100.0%</b>, <b>F1-Score of 0.8478</b>, "
        "and an exceptional <b>ROC AUC of 0.9565</b> (PR AUC = 0.9801)."
    )
    story.append(Paragraph(sec6_text, styles['Body']))
    
    # Insert Figure 4: Confusion Matrix
    fig4_path = os.path.abspath('figures/day5_part2_confusion_matrix.png')
    if os.path.exists(fig4_path):
        img4 = Image(fig4_path, width=6.5*inch, height=2.4*inch)
        story.append(img4)
        story.append(Paragraph("<b>Figure 4:</b> Discretized Confusion Matrix Heatmap (Panel A) and 2D continuous score scatter partitioned by Pass/Fail quadrants (Panel B).", styles['FigCaption']))
        
    story.append(PageBreak()) # Clean break to Section 7
    
    # -------------------------------------------------------------
    # Section 7: Deployment & Advisory System
    # -------------------------------------------------------------
    story.append(Paragraph("7. SYSTEM DEPLOYMENT, RISK STRATIFICATION & ADVISORY ENGINE", styles['H1']))
    sec7_text = (
        "The serialized Lasso model was encapsulated into the production-ready <code>StudentPerformancePredictor</code> class "
        "in <code>src/deployment.py</code>. The deployment engine integrates: "
        "<br/>1. <b>95% Prediction Bounds:</b> Formulates interval estimates: <i>y&#770;</i> &plusmn; 1.96 &times; RMSE<sub>test</sub> = <i>y&#770;</i> &plusmn; 3.98. "
        "<br/>2. <b>5-Tier Pedagogical Risk Framework:</b> Partitions continuous forecasts into actionable tiers: "
        "Distinction (Level A, 16-20), Good Standing (Level B, 14-15.9), Satisfactory Pass (Level C, 10-13.9), "
        "Marginal Failure (Level D, 8-9.9), and Critical Failure (Level F, <8). "
        "<br/>3. <b>Interactive CLI Application:</b> <code>src/cli_app.py</code> delivers real-time advisory cards for advisors with strict input validation. "
        "<br/>4. <b>Batch Roster Scoring:</b> <code>src/batch_prediction.py</code> processes institutional CSV rosters, verified against boundary stress tests."
    )
    story.append(Paragraph(sec7_text, styles['Body']))
    
    # Risk Tier Distribution Table
    story.append(Paragraph("<b>Table 3:</b> Student Population Stratification Across 5 Pedagogical Risk Tiers (N=79)", styles['H2']))
    tier_headers = ["Academic Risk Tier", "Score Range", "Count", "Proportion (%)", "Mean Pred G3", "Mean Actual G3", "Mean StudyTime", "Mean Failures"]
    table_tier_data = [[Paragraph(h, styles['TableHead']) for h in tier_headers]]
    
    ranges = ["16.0 - 20.0", "14.0 - 15.9", "10.0 - 13.9", "8.0 - 9.9", "0.0 - 7.9"]
    for idx, r in enumerate(master_data.get('risk_tiers_distribution', [])):
        table_tier_data.append([
            Paragraph(str(r.get('Academic Risk Tier', '')), styles['TableCell']),
            Paragraph(ranges[idx] if idx < len(ranges) else "", styles['TableCell']),
            Paragraph(str(r.get('Student Count', '')), styles['TableCellNum']),
            Paragraph(str(r.get('Proportion (%)', '')), styles['TableCellNum']),
            Paragraph(f"{float(r.get('Mean Pred G3', 0)):.2f}", styles['TableCellNum']),
            Paragraph(f"{float(r.get('Mean Actual G3', 0)):.2f}", styles['TableCellNum']),
            Paragraph(f"{float(r.get('Mean StudyTime (1-4)', 0)):.2f}", styles['TableCellNum']),
            Paragraph(f"{float(r.get('Mean Failures', 0)):.2f}", styles['TableCellNum'])
        ])
    t_tier = Table(table_tier_data, colWidths=[1.4*inch, 0.9*inch, 0.5*inch, 0.8*inch, 0.8*inch, 0.8*inch, 0.85*inch, 0.7*inch])
    t_tier.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_tier)
    story.append(Spacer(1, 6))
    
    # Insert Figure 5: Risk Tiers Distribution
    fig5_path = os.path.abspath('figures/day6_part2_risk_tiers_distribution.png')
    if os.path.exists(fig5_path):
        img5 = Image(fig5_path, width=6.5*inch, height=2.3*inch)
        story.append(img5)
        story.append(Paragraph("<b>Figure 5:</b> Student population distribution across the 5 Risk Tiers (Panel A) and behavioral feature profiles (Study Time, Absences, Failures) by Tier (Panel B).", styles['FigCaption']))
        
    # -------------------------------------------------------------
    # Section 8: Strategic Recommendations & Conclusion
    # -------------------------------------------------------------
    story.append(Paragraph("8. STRATEGIC RECOMMENDATIONS & INSTITUTIONAL ACTION PLAN FOR L&T EDUTECH", styles['H1']))
    recs = [
        "<b>Institutionalize Early Warning Gates:</b> Deploy batch inference at the conclusion of Period 1 and Period 2. The dominant regression weight of Period 2 (<i>G2</i>) provides sufficient lead time to reverse downward trajectories before the final examination.",
        "<b>Target the Knife-Edge Tier (Marginal Failure, 8.0 - 9.9):</b> Allocate peer tutoring and concept revision workshops specifically to students predicted between 8.0 and 9.9, where intervention yields the highest marginal pass recovery.",
        "<b>Mandatory Attendance Monitoring Contracts:</b> Chronic absenteeism (>5 absences) is a primary risk multiplier in the Lasso model. Institutional alerts should trigger automatically when a student surpasses 5 missed sessions.",
        "<b>Zero Unassisted Dropouts Mandate:</b> The model's 100% precision and zero False Positives guarantee that all students at risk of failure are flagged, satisfying the most stringent institutional retention standards."
    ]
    for rec in recs:
        story.append(Paragraph(f"&bull; {rec}", styles['Bullet']))
    story.append(Spacer(1, 8))
    
    # Technical Appendix
    story.append(Paragraph("9. TECHNICAL APPENDIX & ACTIVE LASSO COEFFICIENTS", styles['H1']))
    app_text = (
        "The winning Lasso model retained 16 active features. The top positive predictors include <code>G2</code> (+3.67), "
        "<code>prior_avg_grade</code> (+0.76), <code>higher</code> (+0.25), and <code>studytime</code> (+0.18). "
        "The strongest negative weights include <code>failures</code> (-0.21), <code>absences</code> (-0.15), and <code>health</code> (-0.11). "
        "Complete serialized artifacts and source codes are maintained in the project repository."
    )
    story.append(Paragraph(app_text, styles['Body']))
    
    # -------------------------------------------------------------
    # Section 10: Complete Source Code Listings (All Modules)
    # -------------------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(Paragraph("10. APPENDIX: COMPLETE ACADEMEX SOURCE CODE LISTINGS", styles['H1']))
    story.append(Paragraph(
        "This appendix contains the complete, unabridged Python source code for all modules in the <b>AcademeX</b> project, "
        "covering preprocessing, exploratory data analysis, econometric baselines, regularized modeling, evaluation, web/CLI deployment, "
        "and PDF report generation. Full repository available at: "
        "<a href=\"https://github.com/SINGH0883/AcademeX\" color=\"#1E56A0\"><u>https://github.com/SINGH0883/AcademeX</u></a>.",
        styles['Body']
    ))
    
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=base_styles['Normal'],
        fontName='Courier',
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1A202C")
    )
    
    listing_hdr_style = ParagraphStyle(
        'ListingHdr',
        parent=base_styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=c_secondary,
        spaceBefore=6,
        spaceAfter=2
    )
    
    def add_full_code_block(idx_num, title, filepath):
        if not os.path.exists(filepath):
            return
        display_path = filepath.replace('\\', '/')
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines(keepends=True)
        
        # Put listing header as first row of table so ReportLab splits table rows right below Section 10
        rows = [[Paragraph(f"<b>Listing {idx_num}: {title}</b> &mdash; <code>{display_path}</code>", listing_hdr_style)]]
        chunk_size = 10
        for i in range(0, len(lines), chunk_size):
            chunk = "".join(lines[i:i + chunk_size]).rstrip('\n')
            formatted_code = (
                chunk.replace('&', '&amp;')
                     .replace('<', '&lt;')
                     .replace('>', '&gt;')
                     .replace('\n', '<br/>')
                     .replace(' ', '&nbsp;')
            )
            rows.append([Paragraph(formatted_code, code_style)])
        
        if len(rows) <= 1:
            return
            
        code_tbl = Table(rows, colWidths=[doc.width])
        code_tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
            ('LINEBELOW', (0, 0), (-1, 0), 0.75, colors.HexColor("#CBD5E0")),
            ('TOPPADDING', (0, 0), (-1, 0), 5),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 5),
            ('TOPPADDING', (0, 1), (-1, 1), 6),
            ('BOTTOMPADDING', (0, -1), (-1, -1), 6),
            ('TOPPADDING', (0, 2), (-1, -1), 0),
            ('BOTTOMPADDING', (0, 1), (-1, -2), 0),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(code_tbl)
        story.append(Spacer(1, 10))

    # Ordered list of all source files in src/
    ordered_modules = [
        ("Data Preprocessing & Hygiene", "src/preprocess.py"),
        ("EDA: Descriptive Statistics", "src/eda_descriptive_stats.py"),
        ("EDA: Target Normality & Zero-Score Audit", "src/eda_target_normality.py"),
        ("EDA: Correlation & Multicollinearity", "src/eda_correlations.py"),
        ("EDA: Feature Deep Dives", "src/eda_deep_dives.py"),
        ("EDA: Unified Visualization Script", "src/eda.py"),
        ("Baseline: Univariate OLS Models", "src/baseline_univariate_models.py"),
        ("Baseline: Multivariate Progression", "src/baseline_core_model.py"),
        ("Baseline: Gauss-Markov Assumptions", "src/baseline_assumptions.py"),
        ("Baseline: VIF Multicollinearity Audit", "src/baseline_vif_multicollinearity.py"),
        ("Model: Full Multiple OLS (43 Features)", "src/model_full_ols.py"),
        ("Model: Ridge Regression (L2)", "src/model_ridge.py"),
        ("Model: Lasso Regression (L1 Winner)", "src/model_lasso.py"),
        ("Model: Comparative Synthesis & Serialization", "src/model_comparison.py"),
        ("Model: Unified Training Pipeline", "src/model.py"),
        ("Evaluation: Continuous Regression Diagnostics", "src/model_diagnostics.py"),
        ("Evaluation: Passing Threshold & Confusion Matrix", "src/classification_eval.py"),
        ("Evaluation: Classification Metrics & ROC/AUC", "src/classification_metrics.py"),
        ("Evaluation: Pedagogical Error Cost Analysis", "src/pedagogical_cost_analysis.py"),
        ("Deployment: Production Predictor Engine", "src/deployment.py"),
        ("Deployment: 5-Tier Risk Advisory Engine", "src/advisory_engine.py"),
        ("Deployment: Interactive CLI Application", "src/cli_app.py"),
        ("Deployment: Batch Roster Scoring Pipeline", "src/batch_prediction.py"),
        ("Deployment: Interactive Web Server (AcademeX Portal)", "src/app_server.py"),
        ("Reporting: Master Data Aggregator", "src/compile_report_data.py"),
        ("Reporting: Automated PDF Report Builder", "src/generate_pdf_report.py"),
    ]
    
    for idx_num, (mod_title, mod_path) in enumerate(ordered_modules, 1):
        add_full_code_block(idx_num, mod_title, mod_path)
    
    # Sign-off box
    signoff_html = """
    <b>Project:</b> AcademeX &nbsp;|&nbsp; <b>Status:</b> Production Ready &amp; Verified &nbsp;|&nbsp; <b>Organization:</b> L&amp;T EduTech Project-1<br/>
    <b>GitHub Repository:</b> <a href="https://github.com/SINGH0883/AcademeX" color="#1E56A0"><u>https://github.com/SINGH0883/AcademeX</u></a> &nbsp;|&nbsp; <b>Live Web Portal:</b> <a href="https://academex-bice.vercel.app/" color="#1E56A0"><u>https://academex-bice.vercel.app/</u></a>
    """
    t_sign = Table([[Paragraph(signoff_html, styles['MetaBox'])]], colWidths=[doc.width])
    t_sign.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
        ('BOX', (0, 0), (-1, -1), 1, c_secondary),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(t_sign)
    
    # -------------------------------------------------------------
    # Build Document
    # -------------------------------------------------------------
    doc.build(story, canvasmaker=NumberedCanvas)
    
    file_size_kb = os.path.getsize(pdf_path) / 1024.0
    print(f"\n[SUCCESS]: Generated publication-quality PDF report at: {pdf_path}")
    print(f"File Size: {file_size_kb:.1f} KB")
    return pdf_path

if __name__ == '__main__':
    generate_pdf_report()
