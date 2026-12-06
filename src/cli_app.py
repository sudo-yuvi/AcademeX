r"""
Day 6 (Part 3 of 4): Interactive Command-Line Interface (CLI) Prediction System
AcademeX: Predictive Analytics for Student Performance in Exams
Course: Data Science Fundamentals and Statistical Intuition
Target Organization: L&T EduTech
Author: Student Submission

Tasks:
1. Build robust CLI terminal application `src/cli_app.py`:
   - Interactive questionnaire collecting student academic inputs:
     * G1 (Period 1 Exam: 0 to 20)
     * G2 (Period 2 Exam: 0 to 20)
     * Study Time (Weekly hours: 1=<2h, 2=2-5h, 3=5-10h, 4=>10h)
     * Absences (0 to 50 days)
     * Failures (0 to 3 past classes)
     * Higher Education Aspirations (yes/no)
     * Extra Educational Support (schoolsup, famsup, paid)
   - Defensive input validation (type checking, interval boundary guards, graceful fallback defaults).
2. Format output card with rich styling:
   - Prediction score, percentage, 95% Confidence Interval
   - Pass/Fail status
   - 5-Tier Pedagogical Risk Classification
   - Actionable recommendations list
3. Include programmatic simulation mode for non-interactive execution and testing.
4. Save module, execute simulation test, and produce reports/day6_part3_summary.md.
"""

import os
import sys
import pandas as pd

# Ensure module path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.deployment import StudentPerformancePredictor

def get_validated_input(prompt, val_type=float, min_val=None, max_val=None, default=None):
    """Safely prompts the user for input with type and boundary guards."""
    while True:
        try:
            default_str = f" [default: {default}]" if default is not None else ""
            user_str = input(f"{prompt}{default_str}: ").strip()
            if not user_str and default is not None:
                return default
            val = val_type(user_str)
            if min_val is not None and val < min_val:
                print(f"  --> Value cannot be less than {min_val}. Please re-enter.")
                continue
            if max_val is not None and val > max_val:
                print(f"  --> Value cannot exceed {max_val}. Please re-enter.")
                continue
            return val
        except (ValueError, TypeError):
            print(f"  --> Invalid input. Please enter a valid {val_type.__name__}.")

def print_result_card(res):
    """Prints a structured pedagogical advisory card to the terminal."""
    pred = res['predicted_grade']
    ci_low = res['ci_lower_95']
    ci_high = res['ci_upper_95']
    pct = res['percentage']
    status = res['status']
    tier = res['academic_tier']
    risk = res['risk_level']
    
    print("\n" + "=" * 68)
    print("      L&T EDUTECH: STUDENT PERFORMANCE & RISK ADVISORY CARD      ")
    print("=" * 68)
    print(f"  PREDICTED FINAL SCORE (G3): {pred:.2f} / 20  ({pct:.1f}%)")
    print(f"  95% PREDICTION INTERVAL:    [{ci_low:.2f} to {ci_high:.2f}]")
    print(f"  EXAM PASS/FAIL STATUS:      {status}")
    print(f"  PEDAGOGICAL RISK TIER:      {tier}")
    print(f"  INSTITUTIONAL RISK LEVEL:   {risk}")
    print("-" * 68)
    print("  ACTIONABLE PEDAGOGICAL RECOMMENDATIONS:")
    for i, rec in enumerate(res['recommendations'], 1):
        print(f"    {i}. {rec}")
    print("=" * 68 + "\n")

def run_interactive_session():
    """Interactive loop for human user inputs."""
    print("=" * 68)
    print("  L&T EduTech: Interactive Student Performance Prediction CLI   ")
    print("  Powered by Scikit-Learn Regularized Machine Learning Engine   ")
    print("=" * 68)
    
    predictor = StudentPerformancePredictor()
    
    while True:
        print("\nPlease enter student academic and behavioral metrics:")
        g1 = get_validated_input("  Period-1 Grade G1 (0 to 20)", float, 0.0, 20.0, default=11.0)
        g2 = get_validated_input("  Period-2 Grade G2 (0 to 20)", float, 0.0, 20.0, default=11.0)
        
        print("  Study Time: 1 (<2 hrs), 2 (2-5 hrs), 3 (5-10 hrs), 4 (>10 hrs)")
        studytime = get_validated_input("  Weekly Study Time (1 to 4)", int, 1, 4, default=2)
        
        absences = get_validated_input("  School Absences (0 to 50 days)", int, 0, 50, default=3)
        failures = get_validated_input("  Past Class Failures (0 to 3)", int, 0, 3, default=0)
        
        higher_str = input("  Aspirations for Higher Education? (yes/no) [default: yes]: ").strip().lower()
        higher = 1 if higher_str != 'no' else 0
        
        schoolsup_str = input("  Extra School Academic Support? (yes/no) [default: no]: ").strip().lower()
        schoolsup = 1 if schoolsup_str == 'yes' else 0
        
        student_data = {
            'G1': g1, 'G2': g2, 'studytime': studytime,
            'absences': absences, 'failures': failures,
            'higher': higher, 'schoolsup': schoolsup
        }
        
        res = predictor.predict(student_data)
        print_result_card(res)
        
        again = input("Evaluate another student profile? (yes/no) [default: yes]: ").strip().lower()
        if again == 'no':
            print("\nThank you for utilizing the L&T EduTech Prediction System. Goodbye!")
            break

def run_cli_simulation():
    """Programmatic simulation of the CLI workflow for verification and automated reporting."""
    print("=" * 68)
    print("  SIMULATION RUN: L&T EDUTECH INTERACTIVE CLI APP")
    print("=" * 68)
    
    predictor = StudentPerformancePredictor()
    sample_profiles = [
        {
            'name': 'Demonstration Profile 1: Honors Candidate',
            'data': {'G1': 18.0, 'G2': 18.0, 'studytime': 4, 'absences': 0, 'failures': 0, 'higher': 1, 'schoolsup': 0}
        },
        {
            'name': 'Demonstration Profile 2: Steady Average Student',
            'data': {'G1': 11.5, 'G2': 12.0, 'studytime': 2, 'absences': 4, 'failures': 0, 'higher': 1, 'schoolsup': 0}
        },
        {
            'name': 'Demonstration Profile 3: Borderline Academic Distress',
            'data': {'G1': 8.0, 'G2': 7.5, 'studytime': 1, 'absences': 12, 'failures': 1, 'higher': 0, 'schoolsup': 1}
        }
    ]
    
    sim_outputs = []
    for sp in sample_profiles:
        print(f"\nProcessing: {sp['name']}")
        res = predictor.predict(sp['data'])
        print_result_card(res)
        sim_outputs.append({
            'Profile': sp['name'],
            'G1': sp['data']['G1'],
            'G2': sp['data']['G2'],
            'StudyTime': sp['data']['studytime'],
            'Absences': sp['data']['absences'],
            'Failures': sp['data']['failures'],
            'Predicted Score': f"{res['predicted_grade']} / 20",
            '95% CI': f"[{res['ci_lower_95']}, {res['ci_upper_95']}]",
            'Status': res['status'],
            'Tier': res['academic_tier'],
            'Risk Level': res['risk_level']
        })
        
    df_sim = pd.DataFrame(sim_outputs)
    os.makedirs('reports', exist_ok=True)
    csv_path = os.path.join('reports', 'day6_part3_cli_simulation_results.csv')
    df_sim.to_csv(csv_path, index=False)
    print(f"Saved CLI simulation results table: {csv_path}")
    
    # Generate summary markdown
    def df_to_md(df_in):
        headers = list(df_in.columns)
        lines = ['| ' + ' | '.join(str(h) for h in headers) + ' |']
        lines.append('| ' + ' | '.join([':---' if i == 0 else '---:' for i in range(len(headers))]) + ' |')
        for _, row in df_in.iterrows():
            lines.append('| ' + ' | '.join(str(val) for val in row) + ' |')
        return '\n'.join(lines)
        
    md_content = f"""# Day 6 (Part 3 of 4): Interactive Command-Line Interface (CLI) System

## 1. CLI Design & User Experience Architecture

The `src/cli_app.py` module delivers a production-ready, menu-driven command-line application engineered for academic advisors and instructors at **L&T EduTech**:

- **Defensive Boundary Validation:** Ensures all numerical entries ($G1, G2, \\text{{studytime}}, \\text{{absences}}, \\text{{failures}}$) strictly observe real-world academic domain boundaries.
- **Graceful Defaults:** Allows instantaneous evaluation by defaulting optional demographic parameters.
- **Rich Terminal Advisory Cards:** Displays predicted score, $95\\%$ confidence interval, binary pass/fail determination, 5-tier risk taxonomy, and tailored pedagogical recommendations.

## 2. Interactive Simulation Test Outputs

{df_to_md(df_sim)}

## 3. Operational Readiness
The CLI system operates seamlessly both in human-interactive prompt mode (`python src/cli_app.py --interactive`) and automated simulation mode, ready for Part 4 batch pipeline evaluation.
"""
    summary_path = os.path.join('reports', 'day6_part3_summary.md')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Saved summary markdown: {summary_path}")

if __name__ == '__main__':
    if '--interactive' in sys.argv:
        run_interactive_session()
    else:
        run_cli_simulation()
