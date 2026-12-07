"""
Interactive Web Application Server for L&T EduTech Project-1
AcademeX: Student Exam Performance & Early-Warning Risk Portal
Uses Python's built-in http.server (Zero external dependencies).
"""

import os
import sys
import json
import csv
import io
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

# Ensure module path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.deployment import StudentPerformancePredictor

SAMPLE_COHORT = [
    {'StudentID': 'LT-2026-001', 'Name': 'Aarav Sharma', 'G1': 15, 'G2': 16, 'studytime': 3, 'absences': 2, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1},
    {'StudentID': 'LT-2026-002', 'Name': 'Diya Patel', 'G1': 9, 'G2': 10, 'studytime': 2, 'absences': 6, 'failures': 0, 'higher': 1, 'schoolsup': 1, 'famsup': 1},
    {'StudentID': 'LT-2026-003', 'Name': 'Rohan Gupta', 'G1': 5, 'G2': 6, 'studytime': 1, 'absences': 14, 'failures': 2, 'higher': 0, 'schoolsup': 0, 'famsup': 0},
    {'StudentID': 'LT-2026-004', 'Name': 'Ananya Reddy', 'G1': 18, 'G2': 19, 'studytime': 4, 'absences': 0, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1},
    {'StudentID': 'LT-2026-005', 'Name': 'Vikram Malhotra', 'G1': 11, 'G2': 11, 'studytime': 2, 'absences': 4, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1},
    {'StudentID': 'LT-2026-006', 'Name': 'Neha Joshi', 'G1': 7, 'G2': 8, 'studytime': 2, 'absences': 10, 'failures': 1, 'higher': 1, 'schoolsup': 1, 'famsup': 0},
    {'StudentID': 'LT-2026-007', 'Name': 'Kabir Nair', 'G1': 13, 'G2': 14, 'studytime': 3, 'absences': 3, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1},
    {'StudentID': 'LT-2026-008', 'Name': 'Pooja Iyer', 'G1': 10, 'G2': 9, 'studytime': 1, 'absences': 8, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1},
    {'StudentID': 'LT-2026-009', 'Name': 'Aditya Verma', 'G1': 4, 'G2': 3, 'studytime': 1, 'absences': 22, 'failures': 3, 'higher': 0, 'schoolsup': 0, 'famsup': 0},
    {'StudentID': 'LT-2026-010', 'Name': 'Sanya Kapoor', 'G1': 16, 'G2': 15, 'studytime': 3, 'absences': 1, 'failures': 0, 'higher': 1, 'schoolsup': 0, 'famsup': 1}
]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AcademeX | Early-Warning Student Performance Portal</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #0F294A;
            --primary-light: #1E56A0;
            --accent: #D69E2E;
            --success: #059669;
            --success-bg: #D1FAE5;
            --danger: #DC2626;
            --danger-bg: #FEE2E2;
            --warning: #D97706;
            --warning-bg: #FEF3C7;
            --info: #2563EB;
            --info-bg: #DBEAFE;
            --bg: #F1F5F9;
            --card: #FFFFFF;
            --text: #1E293B;
            --text-muted: #64748B;
            --border: #E2E8F0;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        body { background: var(--bg); color: var(--text); padding: 18px; line-height: 1.5; }
        .container { max-width: 1220px; margin: 0 auto; }

        /* Hero Header */
        .hero {
            background: linear-gradient(135deg, #0F294A 0%, #1E4E8C 100%);
            color: white;
            padding: 24px 28px;
            border-radius: 14px;
            margin-bottom: 18px;
            box-shadow: 0 10px 25px -5px rgba(15, 41, 74, 0.25);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255,255,255,0.15);
            border: 1px solid rgba(255,255,255,0.28);
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.6px;
            text-transform: uppercase;
            margin-bottom: 8px;
            color: #FDE68A;
        }
        .hero h1 { font-size: 24px; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 6px; }
        .hero p { font-size: 13.5px; color: #E2E8F0; max-width: 680px; }
        .hero-actions { display: flex; gap: 10px; flex-wrap: wrap; }
        .btn-outline {
            background: rgba(255,255,255,0.12);
            color: white;
            border: 1px solid rgba(255,255,255,0.35);
            padding: 9px 14px;
            border-radius: 8px;
            font-size: 12.5px;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            transition: 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .btn-outline:hover { background: rgba(255,255,255,0.24); }
        .icon { width: 15px; height: 15px; flex-shrink: 0; }

        /* Purpose / Workflow Strip */
        .workflow-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 18px;
        }
        @media (max-width: 820px) { .workflow-strip { grid-template-columns: 1fr; } }
        .wf-step {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 16px;
            display: flex;
            align-items: center;
            gap: 12px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.04);
        }
        .wf-num {
            width: 30px; height: 30px;
            border-radius: 8px;
            background: var(--info-bg);
            color: var(--primary-light);
            font-weight: 800;
            font-size: 14px;
            display: flex; align-items: center; justify-content: center;
            flex-shrink: 0;
        }
        .wf-title { font-size: 12.5px; font-weight: 700; color: var(--primary); }
        .wf-desc { font-size: 11.5px; color: var(--text-muted); }

        /* Navigation Tabs */
        .tabs {
            display: flex;
            gap: 8px;
            margin-bottom: 18px;
            border-bottom: 2px solid var(--border);
            padding-bottom: 8px;
            flex-wrap: wrap;
        }
        .tab-btn {
            background: transparent;
            border: none;
            padding: 9px 16px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            transition: 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }
        .tab-btn:hover { background: #E2E8F0; color: var(--primary); }
        .tab-btn.active { background: var(--primary); color: white; }
        .tab-pane { display: none; }
        .tab-pane.active { display: block; }

        /* Main Grid */
        .grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr); gap: 20px; }
        @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
        .card {
            background: var(--card);
            border-radius: 12px;
            padding: 20px 22px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.05);
            border: 1px solid var(--border);
            min-width: 0;
            overflow: hidden;
        }
        .card-title {
            font-size: 15px; font-weight: 700; color: var(--primary);
            margin-bottom: 14px; padding-bottom: 8px;
            border-bottom: 1px solid var(--border);
            display: flex; justify-content: space-between; align-items: center;
            flex-wrap: wrap; gap: 8px;
        }

        /* Persona Presets */
        .persona-bar { margin-bottom: 16px; }
        .persona-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--text-muted); margin-bottom: 6px; letter-spacing: 0.4px; }
        .persona-btns { display: flex; gap: 6px; flex-wrap: wrap; }
        .persona-btn {
            background: #F8FAFC;
            border: 1px solid var(--border);
            padding: 6px 11px;
            border-radius: 6px;
            font-size: 11.5px;
            font-weight: 600;
            cursor: pointer;
            color: var(--text);
            transition: 0.15s;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .persona-btn:hover { background: var(--info-bg); border-color: var(--primary-light); color: var(--primary); }

        /* Form Sections */
        .form-section-hdr {
            font-size: 11px; font-weight: 700; text-transform: uppercase;
            color: var(--primary-light); margin: 14px 0 8px 0;
            letter-spacing: 0.5px;
        }
        .form-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
        .form-group { margin-bottom: 12px; }
        label { display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; margin-bottom: 4px; color: #334155; }
        .hint { font-weight: 400; color: var(--text-muted); font-size: 11px; }
        .range-wrap { display: flex; align-items: center; gap: 10px; }
        input[type="range"] { flex: 1; accent-color: var(--primary-light); cursor: pointer; }
        .val-badge {
            background: #EFF6FF; color: var(--primary-light);
            border: 1px solid #BFDBFE;
            padding: 2px 8px; border-radius: 6px;
            font-weight: 700; font-size: 12px; min-width: 44px; text-align: center;
        }
        select, input[type="text"], input[type="number"] {
            width: 100%; padding: 8px 10px; border-radius: 7px;
            border: 1px solid var(--border); font-size: 12.5px; outline: none; background: #FFF;
        }
        select:focus, input[type="text"]:focus { border-color: var(--primary-light); }
        .btn-predict {
            background: var(--primary-light); color: white; border: none;
            padding: 11px 18px; font-size: 13.5px; font-weight: 700;
            border-radius: 8px; width: 100%; cursor: pointer; transition: 0.2s; margin-top: 6px;
        }
        .btn-predict:hover { background: var(--primary); }

        /* Output Dashboard */
        .dash-top {
            display: grid; grid-template-columns: minmax(150px, 175px) minmax(0, 1fr); gap: 16px;
            align-items: center;
            background: #F8FAFC;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        @media (max-width: 680px) { .dash-top { grid-template-columns: 1fr; text-align: center; } }
        .gauge-wrap { text-align: center; min-width: 0; }
        .score-big { font-size: 28px; font-weight: 800; color: var(--primary); line-height: 1.1; margin-top: 2px; }
        .score-sub { font-size: 12px; color: var(--text-muted); font-weight: 600; margin-top: 2px; }
        .status-badges { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
        .badge-pill {
            padding: 8px 12px; border-radius: 8px; font-size: 12px; font-weight: 700;
            display: flex; justify-content: space-between; align-items: center;
            flex-wrap: wrap; gap: 6px;
        }
        .pill-pass { background: var(--success-bg); color: #065F46; }
        .pill-fail { background: var(--danger-bg); color: #991B1B; }
        .pill-tier { background: var(--info-bg); color: #1E40AF; }
        .pill-ci { background: var(--warning-bg); color: #92400E; font-weight: 600; font-size: 11.5px; }

        /* Trajectory Strip */
        .trajectory-box {
            display: flex; align-items: center; justify-content: space-between;
            background: #FFFFFF; border: 1px solid var(--border);
            border-radius: 8px; padding: 10px 14px; margin-bottom: 14px;
            font-size: 12px;
        }
        .traj-node { text-align: center; }
        .traj-lbl { font-size: 10.5px; color: var(--text-muted); font-weight: 600; }
        .traj-val { font-size: 15px; font-weight: 800; color: var(--primary); }
        .traj-arrow { color: var(--text-muted); font-weight: 700; font-size: 16px; }

        /* Factor Impact Bars */
        .factors-box { margin-bottom: 14px; }
        .factor-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; }
        .factor-name { width: 150px; font-weight: 600; color: #334155; flex-shrink: 0; }
        .factor-bar-bg { flex: 1; height: 8px; background: #E2E8F0; border-radius: 4px; overflow: hidden; }
        .factor-bar-fill { height: 100%; border-radius: 4px; transition: width 0.3s ease; }
        .factor-tag { width: 85px; text-align: right; font-size: 11px; font-weight: 700; }

        /* Recommendations */
        .recs-box {
            background: #F8FAFC; border-left: 4px solid var(--primary-light);
            border-radius: 6px; padding: 12px 14px;
        }
        .recs-list { list-style: none; margin-top: 6px; }
        .recs-list li {
            position: relative; padding-left: 18px; margin-bottom: 6px;
            font-size: 12.5px; color: #334155;
        }
        .recs-list li::before {
            content: "✓"; position: absolute; left: 0;
            color: var(--primary-light); font-weight: 800;
        }

        /* What-If Box */
        .whatif-box {
            margin-top: 12px; background: #ECFDF5; border: 1px solid #A7F3D0;
            border-radius: 8px; padding: 10px 14px; font-size: 12px; color: #065F46;
            display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
        }
        .btn-whatif {
            background: var(--success); color: white; border: none;
            padding: 6px 11px; border-radius: 6px; font-size: 11.5px; font-weight: 700; cursor: pointer;
        }
        .btn-whatif:hover { background: #047857; }

        /* Tab 2: Cohort Table & KPIs */
        .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
        @media (max-width: 800px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
        .kpi-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
        .kpi-lbl { font-size: 11.5px; color: var(--text-muted); font-weight: 600; }
        .kpi-val { font-size: 24px; font-weight: 800; color: var(--primary); margin-top: 4px; }
        table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
        th { background: var(--primary); color: white; text-align: left; padding: 10px 12px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.4px; }
        td { padding: 10px 12px; border-bottom: 1px solid var(--border); }
        tr:hover td { background: #F8FAFC; }
        .tag { padding: 3px 8px; border-radius: 12px; font-size: 11px; font-weight: 700; display: inline-block; }
        .tag-pass { background: var(--success-bg); color: #065F46; }
        .tag-fail { background: var(--danger-bg); color: #991B1B; }
        .btn-inspect {
            background: var(--info-bg); color: var(--primary-light);
            border: 1px solid #BFDBFE; padding: 4px 10px; border-radius: 6px;
            font-size: 11.5px; font-weight: 700; cursor: pointer;
        }
        .btn-inspect:hover { background: var(--primary-light); color: white; }

        /* Tab 3: Info Grid */
        .info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
        @media (max-width: 850px) { .info-grid { grid-template-columns: 1fr; } }

        footer { margin-top: 22px; text-align: center; font-size: 12px; color: var(--text-muted); }

        @media print {
            .tabs, .workflow-strip, .persona-bar, .btn-predict, .btn-whatif, .hero-actions { display: none !important; }
            body { background: white; padding: 0; }
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Hero Banner -->
        <div class="hero">
            <div>
                <div class="hero-badge">AcademeX &bull; Early-Warning Academic Analytics</div>
                <h1>AcademeX: Student Exam Performance &amp; Risk Portal</h1>
                <p>Built for <b>Educators, Advisors &amp; Institutions</b> to forecast a student's Final Exam Score (G3) before finals, catch at-risk students early (zero false passes), and prescribe targeted study interventions.</p>
            </div>
            <div class="hero-actions">
                <a href="https://github.com/sudo-yuvi/AcademeX" target="_blank" class="btn-outline">
                    <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"/></svg>
                    GitHub Repo
                </a>
                <a href="Report.pdf" target="_blank" class="btn-outline">
                    <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
                    Download PDF Report
                </a>
                <button onclick="window.print()" class="btn-outline">
                    <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
                    Print Advisory Card
                </button>
            </div>
        </div>

        <!-- 3-Step Purpose Strip -->
        <div class="workflow-strip">
            <div class="wf-step">
                <div class="wf-num">1</div>
                <div>
                    <div class="wf-title">Input Mid-Term Grades &amp; Habits</div>
                    <div class="wf-desc">Enter Period 1 (G1), Period 2 (G2), study hours, absences &amp; past failures.</div>
                </div>
            </div>
            <div class="wf-step">
                <div class="wf-num">2</div>
                <div>
                    <div class="wf-title">Lasso ML Forecasts Final Score (G3)</div>
                    <div class="wf-desc">16-feature sparse model (Test R&sup2; = 79.5%, ROC AUC = 0.957, 0 False Passes).</div>
                </div>
            </div>
            <div class="wf-step">
                <div class="wf-num">3</div>
                <div>
                    <div class="wf-title">Act Early on Risk &amp; Recommendations</div>
                    <div class="wf-desc">Assigns 1 of 5 Risk Tiers &amp; generates personalized counseling actions.</div>
                </div>
            </div>
        </div>

        <!-- Tabs -->
        <div class="tabs">
            <button class="tab-btn active" onclick="switchTab('tab-single', this)">
                <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>
                Single Student Simulator
            </button>
            <button class="tab-btn" onclick="switchTab('tab-cohort', this)">
                <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
                Class / Batch Risk Scanner (10 Students)
            </button>
            <button class="tab-btn" onclick="switchTab('tab-about', this)">
                <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>
                How It Works &amp; Model Accuracy
            </button>
        </div>

        <!-- TAB 1: Single Student Predictor -->
        <div id="tab-single" class="tab-pane active">
            <div class="grid">
                <!-- Left Panel: Inputs -->
                <div class="card">
                    <div class="card-title">
                        <span>Student Profile &amp; Academic Inputs</span>
                        <span style="font-size: 11px; color: var(--text-muted); font-weight: 500;">Live Auto-Prediction</span>
                    </div>

                    <!-- Quick Presets -->
                    <div class="persona-bar">
                        <div class="persona-label">Quick-Load Demo Student Profiles:</div>
                        <div class="persona-btns">
                            <button class="persona-btn" onclick="loadPreset('honors')">
                                <svg class="icon" style="color:#059669;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>
                                Honors Student
                            </button>
                            <button class="persona-btn" onclick="loadPreset('average')">
                                <svg class="icon" style="color:#2563EB;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>
                                Steady Average
                            </button>
                            <button class="persona-btn" onclick="loadPreset('borderline')">
                                <svg class="icon" style="color:#D97706;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                                Borderline At-Risk
                            </button>
                            <button class="persona-btn" onclick="loadPreset('critical')">
                                <svg class="icon" style="color:#DC2626;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                                Critical Dropout Risk
                            </button>
                        </div>
                    </div>

                    <div class="form-group">
                        <label>Student Name / ID <span class="hint">(for advisory report)</span></label>
                        <input type="text" id="student_name" value="Riya Deshmukh (LT-2026-104)" oninput="document.getElementById('card_student_name').innerText = this.value || 'Student Profile'">
                    </div>

                    <div class="form-section-hdr">1. Prior Exam Scores (0 to 20 Scale)</div>
                    <div class="form-group">
                        <label>Period 1 Grade (G1) <span class="hint">First term exam</span></label>
                        <div class="range-wrap">
                            <input type="range" id="g1" min="0" max="20" value="12" step="0.5" oninput="updateVal('g1')">
                            <span class="val-badge" id="g1_val">12.0</span>
                        </div>
                    </div>
                    <div class="form-group">
                        <label>Period 2 Grade (G2) <span class="hint">Strongest predictor of G3</span></label>
                        <div class="range-wrap">
                            <input type="range" id="g2" min="0" max="20" value="13" step="0.5" oninput="updateVal('g2')">
                            <span class="val-badge" id="g2_val">13.0</span>
                        </div>
                    </div>

                    <div class="form-section-hdr">2. Study Habits &amp; Attendance</div>
                    <div class="form-row-2">
                        <div class="form-group">
                            <label>Weekly Study Time</label>
                            <select id="studytime" onchange="triggerPredict()">
                                <option value="1">1: &lt; 2 hrs / week</option>
                                <option value="2" selected>2: 2–5 hrs / week</option>
                                <option value="3">3: 5–10 hrs / week</option>
                                <option value="4">4: &gt; 10 hrs / week</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Past Class Failures</label>
                            <select id="failures" onchange="triggerPredict()">
                                <option value="0" selected>0 failures</option>
                                <option value="1">1 past failure</option>
                                <option value="2">2 past failures</option>
                                <option value="3">3 past failures</option>
                            </select>
                        </div>
                    </div>

                    <div class="form-group">
                        <label>School Absences <span class="hint">Total missed classes</span></label>
                        <div class="range-wrap">
                            <input type="range" id="absences" min="0" max="40" value="3" oninput="updateVal('absences')">
                            <span class="val-badge" id="absences_val">3</span>
                        </div>
                    </div>

                    <div class="form-section-hdr">3. Support &amp; Aspirations</div>
                    <div class="form-row-2">
                        <div class="form-group">
                            <label>Higher Education Goal</label>
                            <select id="higher" onchange="triggerPredict()">
                                <option value="1" selected>Yes (College / Univ)</option>
                                <option value="0">No plans</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Extra School Support</label>
                            <select id="schoolsup" onchange="triggerPredict()">
                                <option value="0" selected>No</option>
                                <option value="1">Yes (Remedial)</option>
                            </select>
                        </div>
                    </div>

                    <button class="btn-predict" onclick="triggerPredict()">Recalculate Forecast &amp; Advisory</button>
                </div>

                <!-- Right Panel: Results Dashboard -->
                <div class="card">
                    <div class="card-title">
                        <span>Counseling Forecast: <span id="card_student_name" style="color: var(--primary-light);">Riya Deshmukh (LT-2026-104)</span></span>
                        <span style="font-size: 11px; color: var(--success); font-weight: 700;">● Lasso Model Active</span>
                    </div>

                    <!-- Gauge + Key Status -->
                    <div class="dash-top">
                        <div class="gauge-wrap">
                            <svg width="165" height="108" viewBox="0 0 170 112" style="overflow: visible;">
                                <!-- Pass: 10 label cleanly above the arc -->
                                <text x="85" y="13" font-size="10.5" fill="#DC2626" font-weight="700" text-anchor="middle">Pass: 10</text>
                                <line x1="85" y1="17" x2="85" y2="25" stroke="#DC2626" stroke-width="1.5"/>
                                <!-- Semi-circle arc: center (85, 88), r=56, circumference pi*56 = 175.9 -->
                                <path d="M 29 88 A 56 56 0 0 1 141 88" fill="none" stroke="#E2E8F0" stroke-width="13" stroke-linecap="round"/>
                                <path id="gauge_arc" d="M 29 88 A 56 56 0 0 1 141 88" fill="none" stroke="#1E56A0" stroke-width="13" stroke-linecap="round" stroke-dasharray="176" stroke-dashoffset="88"/>
                                <text x="29" y="106" font-size="10" fill="#64748B" font-weight="600" text-anchor="middle">0</text>
                                <text x="141" y="106" font-size="10" fill="#64748B" font-weight="600" text-anchor="middle">20</text>
                            </svg>
                            <div class="score-big" id="res_score">--</div>
                            <div class="score-sub" id="res_pct">Final Score (G3)</div>
                        </div>

                        <div class="status-badges">
                            <div class="badge-pill pill-pass" id="res_status_pill">
                                <span>Exam Outcome</span><span id="res_status_txt">--</span>
                            </div>
                            <div class="badge-pill pill-tier">
                                <span>Risk Tier</span><span id="res_tier_txt">--</span>
                            </div>
                            <div class="badge-pill pill-ci">
                                <span>95% Confidence Range</span><span id="res_ci_txt">--</span>
                            </div>
                        </div>
                    </div>

                    <!-- Grade Trajectory -->
                    <div class="trajectory-box">
                        <div class="traj-node">
                            <div class="traj-lbl">PERIOD 1 (G1)</div>
                            <div class="traj-val" id="traj_g1">12.0</div>
                        </div>
                        <div class="traj-arrow">&rarr;</div>
                        <div class="traj-node">
                            <div class="traj-lbl">PERIOD 2 (G2)</div>
                            <div class="traj-val" id="traj_g2">13.0</div>
                        </div>
                        <div class="traj-arrow">&rarr;</div>
                        <div class="traj-node">
                            <div class="traj-lbl">FORECAST FINAL (G3)</div>
                            <div class="traj-val" id="traj_g3" style="color: var(--primary-light);">--</div>
                        </div>
                        <div class="traj-node" style="border-left: 1px solid var(--border); padding-left: 12px;">
                            <div class="traj-lbl">TRAJECTORY</div>
                            <div class="traj-val" id="traj_delta" style="font-size: 13px;">--</div>
                        </div>
                    </div>

                    <!-- Factor Breakdown -->
                    <div class="factors-box">
                        <div class="form-section-hdr" style="margin-top: 4px;">Why This Prediction? (Key Drivers)</div>
                        <div id="factors_container"></div>
                    </div>

                    <!-- Personalized Recommendations -->
                    <div class="recs-box">
                        <div style="font-size: 12.5px; font-weight: 700; color: var(--primary);">Actionable Counseling &amp; Study Plan:</div>
                        <ul class="recs-list" id="res_recs"></ul>
                    </div>

                    <!-- What-If Simulator -->
                    <div class="whatif-box">
                        <div>
                            <b>"What-If" Intervention Simulator:</b> See how increasing study time to Level 4 (&gt;10h/wk) and reducing absences to 0 impacts this student's final grade.
                        </div>
                        <button class="btn-whatif" onclick="simulateImprovement()">Simulate Improvement</button>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 2: Batch Cohort Risk Scanner -->
        <div id="tab-cohort" class="tab-pane">
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-lbl">Total Cohort Evaluated</div>
                    <div class="kpi-val" id="kpi_total">--</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Predicted Pass Rate (&ge;10)</div>
                    <div class="kpi-val" id="kpi_pass_rate" style="color: var(--success);">--</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">At-Risk Students Flagged</div>
                    <div class="kpi-val" id="kpi_at_risk" style="color: var(--danger);">--</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Cohort Mean Predicted G3</div>
                    <div class="kpi-val" id="kpi_mean_g3">--</div>
                </div>
            </div>

            <div class="card">
                <div class="card-title">
                    <span>Departmental Cohort Risk Screening Roster</span>
                    <div style="display: flex; gap: 8px; align-items: center;">
                        <label style="margin:0; font-size: 11.5px; background: var(--info-bg); color: var(--primary-light); padding: 5px 10px; border-radius: 6px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px;">
                            <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                            Upload Custom CSV
                            <input type="file" id="csv_upload" accept=".csv" style="display:none;" onchange="handleCSVUpload(event)">
                        </label>
                        <button class="btn-inspect" onclick="loadCohort()">Reset Sample Cohort</button>
                    </div>
                </div>
                <p style="font-size: 12px; color: var(--text-muted); margin-bottom: 12px;">
                    Administrators can scan an entire class at once to prioritize tutoring budgets. Click <b>Inspect</b> on any student to load their profile into the Single Student Simulator.
                </p>
                <div style="overflow-x: auto;">
                    <table>
                        <thead>
                            <tr>
                                <th>Student ID</th>
                                <th>Name</th>
                                <th>G1 / G2</th>
                                <th>Study / Abs</th>
                                <th>Predicted G3</th>
                                <th>Status</th>
                                <th>Risk Tier</th>
                                <th>Action</th>
                            </tr>
                        </thead>
                        <tbody id="cohort_tbody"></tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- TAB 3: Purpose & Model Insights -->
        <div id="tab-about" class="tab-pane">
            <div class="info-grid">
                <div class="card">
                    <div class="card-title"><span>What Is This System For? (Project Purpose)</span></div>
                    <p style="font-size: 13px; color: #334155; margin-bottom: 10px;">
                        In secondary schools and ed-tech platforms like <b>L&amp;T EduTech</b>, waiting until final exam results come out is too late to help struggling learners. <b>AcademeX</b> solves this by acting as an <b>Early-Warning Decision Support System</b>.
                    </p>
                    <ul class="recs-list">
                        <li><b>Target Variable (G3):</b> Final exam score on a 0–20 scale. A score of <b>&ge; 10.0</b> is required to pass.</li>
                        <li><b>Dataset:</b> UCI Student Performance Dataset (395 students, 43 encoded features).</li>
                        <li><b>Winning Algorithm:</b> Lasso ($L_1$) Regularized Linear Regression ($\alpha = 0.106$), which automatically pruned 27 noisy variables down to <b>16 high-signal predictors</b>.</li>
                        <li><b>Zero False Positives Guarantee:</b> On the holdout test set ($N=79$), the model achieved <b>100% Precision</b> and <b>100% Specificity</b>—meaning <i>zero failing students were falsely predicted to pass</i>.</li>
                    </ul>
                </div>

                <div class="card">
                    <div class="card-title"><span>Verified Model Benchmarks &amp; 5-Tier Risk Taxonomy</span></div>
                    <table style="margin-bottom: 14px;">
                        <thead>
                            <tr><th>Metric</th><th>Value</th><th>Meaning</th></tr>
                        </thead>
                        <tbody>
                            <tr><td><b>Test R&sup2;</b></td><td><b>0.7949</b></td><td>Explains 79.5% of final grade variance</td></tr>
                            <tr><td><b>Test RMSE / MAE</b></td><td><b>2.029 / 1.340</b></td><td>Average prediction error is only &plusmn;1.34 pts</td></tr>
                            <tr><td><b>Pass/Fail Accuracy</b></td><td><b>82.28%</b></td><td>ROC AUC = 0.9565, PR AUC = 0.9801</td></tr>
                            <tr><td><b>False Positives (FP)</b></td><td><b>0 (0.0%)</b></td><td>No at-risk student left unassisted</td></tr>
                        </tbody>
                    </table>
                    <div style="font-size: 12px; color: var(--text-muted);">
                        <b>5 Pedagogical Tiers:</b> Level A Distinction (16–20) &bull; Level B Good (14–15.9) &bull; Level C Pass (10–13.9) &bull; Level D Marginal Risk (8–9.9) &bull; Level F Critical Dropout Risk (&lt;8).
                    </div>
                </div>
            </div>
        </div>

        <footer>
            <b>AcademeX</b> &bull; Predictive Analytics Suite &bull; <a href="https://github.com/sudo-yuvi/AcademeX" target="_blank" style="color: var(--primary-light); text-decoration: underline;">GitHub: sudo-yuvi/AcademeX</a> &bull; L&amp;T EduTech Project-1
        </footer>
    </div>

    <script>
        const PRESETS = {
            honors:     { name: "Ananya Reddy (Honors)", g1: 17, g2: 18, studytime: 4, absences: 0, failures: 0, higher: 1, schoolsup: 0 },
            average:    { name: "Vikram Malhotra (Average)", g1: 11.5, g2: 12, studytime: 2, absences: 4, failures: 0, higher: 1, schoolsup: 0 },
            borderline: { name: "Diya Patel (Borderline)", g1: 9.5, g2: 9.5, studytime: 2, absences: 7, failures: 0, higher: 1, schoolsup: 1 },
            critical:   { name: "Rohan Gupta (Critical Risk)", g1: 5.5, g2: 5.0, studytime: 1, absences: 16, failures: 2, higher: 0, schoolsup: 0 }
        };

        function switchTab(tabId, btn) {
            document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            btn.classList.add('active');
        }

        function loadPreset(key) {
            const p = PRESETS[key];
            document.getElementById('student_name').value = p.name;
            document.getElementById('card_student_name').innerText = p.name;
            document.getElementById('g1').value = p.g1;
            document.getElementById('g1_val').innerText = p.g1.toFixed(1);
            document.getElementById('g2').value = p.g2;
            document.getElementById('g2_val').innerText = p.g2.toFixed(1);
            document.getElementById('studytime').value = p.studytime;
            document.getElementById('absences').value = p.absences;
            document.getElementById('absences_val').innerText = p.absences;
            document.getElementById('failures').value = p.failures;
            document.getElementById('higher').value = p.higher;
            document.getElementById('schoolsup').value = p.schoolsup;
            triggerPredict();
        }

        function updateVal(id) {
            const el = document.getElementById(id);
            document.getElementById(id + '_val').innerText = id === 'absences' ? el.value : parseFloat(el.value).toFixed(1);
            triggerPredict();
        }

        function getPayload() {
            return {
                G1: parseFloat(document.getElementById('g1').value),
                G2: parseFloat(document.getElementById('g2').value),
                studytime: parseInt(document.getElementById('studytime').value),
                absences: parseInt(document.getElementById('absences').value),
                failures: parseInt(document.getElementById('failures').value),
                higher: parseInt(document.getElementById('higher').value),
                schoolsup: parseInt(document.getElementById('schoolsup').value)
            };
        }

        function renderFactors(payload) {
            const factors = [
                {
                    name: 'Period 2 Grade (G2)',
                    pct: (payload.G2 / 20) * 100,
                    good: payload.G2 >= 10,
                    label: payload.G2 >= 14 ? 'Strong (+)' : (payload.G2 >= 10 ? 'Moderate (+)' : 'Low (-)')
                },
                {
                    name: 'Weekly Study Time',
                    pct: (payload.studytime / 4) * 100,
                    good: payload.studytime >= 3,
                    label: payload.studytime >= 3 ? 'High Effort' : (payload.studytime === 2 ? 'Average' : 'Insufficient')
                },
                {
                    name: 'Attendance Health',
                    pct: Math.max(5, 100 - (payload.absences * 3)),
                    good: payload.absences <= 5,
                    label: payload.absences <= 5 ? 'Good' : 'High Absences'
                },
                {
                    name: 'Past Failures Penalty',
                    pct: Math.max(8, 100 - (payload.failures * 33)),
                    good: payload.failures === 0,
                    label: payload.failures === 0 ? 'Clean Record' : payload.failures + ' Failure(s)'
                }
            ];

            const container = document.getElementById('factors_container');
            container.innerHTML = factors.map(f => `
                <div class="factor-row">
                    <div class="factor-name">${f.name}</div>
                    <div class="factor-bar-bg">
                        <div class="factor-bar-fill" style="width:${f.pct}%; background:${f.good ? '#059669' : '#DC2626'};"></div>
                    </div>
                    <div class="factor-tag" style="color:${f.good ? '#059669' : '#DC2626'};">${f.label}</div>
                </div>
            `).join('');
        }

        async function triggerPredict() {
            const payload = getPayload();
            renderFactors(payload);

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                const g3 = data.predicted_grade;
                document.getElementById('res_score').innerText = g3.toFixed(2) + ' / 20';
                document.getElementById('res_pct').innerText = 'Score: ' + data.percentage.toFixed(1) + '%';

                // Gauge update (arc length ~176)
                const arc = document.getElementById('gauge_arc');
                const offset = 176 - (176 * Math.min(20, Math.max(0, g3)) / 20);
                arc.setAttribute('stroke-dashoffset', offset.toFixed(1));
                arc.setAttribute('stroke', g3 >= 16 ? '#059669' : (g3 >= 10 ? '#1E56A0' : '#DC2626'));

                const statusPill = document.getElementById('res_status_pill');
                const statusTxt = document.getElementById('res_status_txt');
                if (data.status === 'PASS') {
                    statusPill.className = 'badge-pill pill-pass';
                    statusTxt.innerText = 'PASS (≥ 10/20)';
                } else {
                    statusPill.className = 'badge-pill pill-fail';
                    statusTxt.innerText = 'AT-RISK (< 10/20)';
                }

                document.getElementById('res_tier_txt').innerText = data.academic_tier;
                document.getElementById('res_ci_txt').innerText = `[${data.ci_lower_95.toFixed(2)} – ${data.ci_upper_95.toFixed(2)}]`;

                // Trajectory
                document.getElementById('traj_g1').innerText = payload.G1.toFixed(1);
                document.getElementById('traj_g2').innerText = payload.G2.toFixed(1);
                document.getElementById('traj_g3').innerText = g3.toFixed(2);
                const delta = g3 - payload.G2;
                const deltaEl = document.getElementById('traj_delta');
                deltaEl.innerText = (delta >= 0 ? '+' : '') + delta.toFixed(2) + ' pts';
                deltaEl.style.color = delta >= 0 ? '#059669' : '#DC2626';

                const recsUl = document.getElementById('res_recs');
                recsUl.innerHTML = data.recommendations.map(r => `<li>${r}</li>`).join('');
            } catch (err) {
                console.error("Prediction error:", err);
            }
        }

        function simulateImprovement() {
            document.getElementById('studytime').value = 4;
            document.getElementById('absences').value = 0;
            document.getElementById('absences_val').innerText = '0';
            document.getElementById('higher').value = 1;
            triggerPredict();
        }

        let currentCohort = [];
        async function loadCohort() {
            const res = await fetch('/api/cohort');
            const data = await res.json();
            renderCohortTable(data.students);
        }

        function renderCohortTable(students) {
            currentCohort = students;
            const total = students.length;
            const passed = students.filter(s => s.status === 'PASS').length;
            const atRisk = total - passed;
            const meanG3 = total ? (students.reduce((a, b) => a + b.predicted_grade, 0) / total) : 0;

            document.getElementById('kpi_total').innerText = total;
            document.getElementById('kpi_pass_rate').innerText = total ? ((passed / total) * 100).toFixed(1) + '%' : '0%';
            document.getElementById('kpi_at_risk').innerText = atRisk;
            document.getElementById('kpi_mean_g3').innerText = meanG3.toFixed(2) + ' / 20';

            const tbody = document.getElementById('cohort_tbody');
            tbody.innerHTML = students.map((s, idx) => `
                <tr>
                    <td><b>${s.StudentID}</b></td>
                    <td>${s.Name}</td>
                    <td>${s.G1} / ${s.G2}</td>
                    <td>Lvl ${s.studytime} / ${s.absences}d</td>
                    <td><b>${s.predicted_grade.toFixed(2)}</b></td>
                    <td><span class="tag ${s.status === 'PASS' ? 'tag-pass' : 'tag-fail'}">${s.status}</span></td>
                    <td>${s.academic_tier}</td>
                    <td><button class="btn-inspect" onclick="inspectStudent(${idx})">Inspect &rarr;</button></td>
                </tr>
            `).join('');
        }

        function inspectStudent(idx) {
            const s = currentCohort[idx];
            document.getElementById('student_name').value = `${s.Name} (${s.StudentID})`;
            document.getElementById('card_student_name').innerText = `${s.Name} (${s.StudentID})`;
            document.getElementById('g1').value = s.G1;
            document.getElementById('g1_val').innerText = parseFloat(s.G1).toFixed(1);
            document.getElementById('g2').value = s.G2;
            document.getElementById('g2_val').innerText = parseFloat(s.G2).toFixed(1);
            document.getElementById('studytime').value = s.studytime;
            document.getElementById('absences').value = s.absences;
            document.getElementById('absences_val').innerText = s.absences;
            document.getElementById('failures').value = s.failures;
            document.getElementById('higher').value = s.higher !== undefined ? s.higher : 1;
            document.getElementById('schoolsup').value = s.schoolsup !== undefined ? s.schoolsup : 0;

            const singleTabBtn = document.querySelectorAll('.tab-btn')[0];
            switchTab('tab-single', singleTabBtn);
            triggerPredict();
        }

        async function handleCSVUpload(event) {
            const file = event.target.files[0];
            if (!file) return;
            const text = await file.text();
            const res = await fetch('/api/batch_csv', {
                method: 'POST',
                headers: { 'Content-Type': 'text/csv' },
                body: text
            });
            const data = await res.json();
            if (data.students) renderCohortTable(data.students);
        }

        window.onload = function() {
            triggerPredict();
            loadCohort();
        };
    </script>
</body>
</html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    predictor = None

    def _get_predictor(self):
        if RequestHandler.predictor is None:
            RequestHandler.predictor = StudentPerformancePredictor()
        return RequestHandler.predictor

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ['/', '/index.html']:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode('utf-8'))
        elif parsed.path == '/api/cohort':
            pred = self._get_predictor()
            scored = []
            for s in SAMPLE_COHORT:
                res = pred.predict(s)
                scored.append({**s, **res})
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'students': scored}).encode('utf-8'))
        elif parsed.path == '/Report.pdf':
            pdf_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Report.pdf'))
            if os.path.exists(pdf_path):
                self.send_response(200)
                self.send_header('Content-Type', 'application/pdf')
                self.send_header('Content-Length', str(os.path.getsize(pdf_path)))
                self.end_headers()
                with open(pdf_path, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "PDF not found")
        else:
            self.send_error(404, "Page Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)

        if parsed.path == '/api/predict':
            try:
                data = json.loads(body.decode('utf-8'))
                result = self._get_predictor().predict(data)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))
        elif parsed.path == '/api/batch_csv':
            try:
                text = body.decode('utf-8')
                reader = csv.DictReader(io.StringIO(text))
                pred = self._get_predictor()
                scored = []
                for idx, row in enumerate(reader, 1):
                    student = {
                        'StudentID': row.get('StudentID', f'CSV-{idx:03d}'),
                        'Name': row.get('Name', row.get('Student Name', f'Student {idx}')),
                        'G1': float(row.get('G1', 10)),
                        'G2': float(row.get('G2', 10)),
                        'studytime': int(float(row.get('studytime', row.get('StudyTime', 2)))),
                        'absences': int(float(row.get('absences', row.get('Absences', 3)))),
                        'failures': int(float(row.get('failures', row.get('Failures', 0)))),
                        'higher': int(float(row.get('higher', 1))),
                        'schoolsup': int(float(row.get('schoolsup', 0)))
                    }
                    res = pred.predict(student)
                    scored.append({**student, **res})
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'students': scored}).encode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))
        else:
            self.send_error(404)

def run_server(port=8501):
    RequestHandler.predictor = StudentPerformancePredictor()
    server_address = ('', port)
    httpd = HTTPServer(server_address, RequestHandler)
    print(f"\n=======================================================")
    print(f" AcademeX Web Application Server Live at:")
    print(f" http://localhost:{port}")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
        httpd.server_close()

if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8501
    run_server(port)
