"""
ui/user_interface.py
--------------------
Interactive Command-Line Interface (CLI) for the Student Placement Prediction System.
Uses ONLY standard Python capabilities.

Features:
1. Interactive single student input & prediction mode.
2. Preset demo profile testing.
3. Viewing Dataset Exploratory Data Analysis & Statistics.
4. Viewing Machine Learning Model Evaluation Report.
5. Generating & displaying Matplotlib student performance dashboards.
"""

import sys
import os
import pandas as pd

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prediction.prediction_system import PlacementPredictor, format_prediction_card, FEATURE_RANGES
from visualization.dashboard import render_student_dashboard


def get_float_input(prompt: str, min_val: float, max_val: float, default: float = None) -> float:
    """Helper function to prompt and validate float input within numerical range."""
    while True:
        try:
            default_str = f" [{default}]" if default is not None else ""
            user_val = input(f"  > {prompt} ({min_val} - {max_val}){default_str}: ").strip()
            if not user_val and default is not None:
                return float(default)
            val = float(user_val)
            if min_val <= val <= max_val:
                return val
            else:
                print(f"    [!] Value out of bounds! Must be between {min_val} and {max_val}.")
        except ValueError:
            print("    [!] Invalid numeric input. Please enter a valid number.")


def get_int_input(prompt: str, min_val: int, max_val: int, default: int = None) -> int:
    """Helper function to prompt and validate integer input within numerical range."""
    while True:
        try:
            default_str = f" [{default}]" if default is not None else ""
            user_val = input(f"  > {prompt} ({min_val} - {max_val}){default_str}: ").strip()
            if not user_val and default is not None:
                return int(default)
            val = int(user_val)
            if min_val <= val <= max_val:
                return val
            else:
                print(f"    [!] Value out of bounds! Must be between {min_val} and {max_val}.")
        except ValueError:
            print("    [!] Invalid integer input. Please enter a valid integer.")


def prompt_student_input() -> dict:
    """Interactively collects and validates student features from user."""
    print("\n--------------------------------------------------")
    print("      ENTER STUDENT ACADEMIC & SKILL PROFILE      ")
    print("--------------------------------------------------")

    cgpa = get_float_input("CGPA", 0.0, 10.0, 8.2)
    tenth = get_float_input("10th Percentage", 0.0, 100.0, 85.0)
    twelfth = get_float_input("12th Percentage", 0.0, 100.0, 82.0)
    backlogs = get_int_input("Number of Backlogs", 0, 10, 0)
    coding = get_float_input("Coding Skill Score", 0.0, 100.0, 75.0)
    comm = get_float_input("Communication Skill Score", 0.0, 100.0, 70.0)
    internship = get_int_input("Internship Experience (1=Yes, 0=No)", 0, 1, 1)
    projects = get_int_input("Number of Projects", 0, 10, 3)
    certs = get_int_input("Number of Certifications", 0, 10, 2)
    aptitude = get_float_input("Aptitude Score", 0.0, 100.0, 78.0)
    attendance = get_float_input("Attendance Percentage", 0.0, 100.0, 88.0)

    return {
        "CGPA": cgpa,
        "10th_Percentage": tenth,
        "12th_Percentage": twelfth,
        "Backlogs": backlogs,
        "Coding_Skill_Score": coding,
        "Communication_Skill_Score": comm,
        "Internship_Experience": internship,
        "Projects": projects,
        "Certifications": certs,
        "Aptitude_Score": aptitude,
        "Attendance": attendance
    }


def run_cli_menu(predictor: PlacementPredictor = None):
    """Main terminal menu execution loop."""
    if predictor is None:
        try:
            predictor = PlacementPredictor()
        except FileNotFoundError as err:
            print(f"[!] {err}")
            print("[!] Please run 'python main.py' first to train models.")
            return

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    while True:
        print("\n==================================================")
        print("  STUDENT PLACEMENT PREDICTION & CAREER SYSTEM    ")
        print("==================================================")
        print("  1. Predict Placement Probability for New Student")
        print("  2. Run Preset Demo Test Profiles")
        print("  3. View Exploratory Data Analysis (EDA) Summary")
        print("  4. View Machine Learning Model Evaluation Report")
        print("  5. Exit")
        print("==================================================")

        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            student_data = prompt_student_input()
            result = predictor.predict(student_data)
            print(format_prediction_card(result))

            dashboard_save = os.path.join(base_dir, "results", "student_dashboard.png")
            render_student_dashboard(student_data, result, show_fig=False, save_path=dashboard_save)
            print(f"[+] Student visual dashboard saved to: {dashboard_save}")

        elif choice == "2":
            print("\n[*] Running Preset Demo Profiles...")
            demo_profiles = [
                ("High Achiever Student", {
                    "CGPA": 9.1, "10th_Percentage": 92.0, "12th_Percentage": 90.0,
                    "Backlogs": 0, "Coding_Skill_Score": 88.0, "Communication_Skill_Score": 85.0,
                    "Internship_Experience": 1, "Projects": 5, "Certifications": 4,
                    "Aptitude_Score": 90.0, "Attendance": 95.0
                }),
                ("Average Student", {
                    "CGPA": 7.4, "10th_Percentage": 75.0, "12th_Percentage": 72.0,
                    "Backlogs": 0, "Coding_Skill_Score": 65.0, "Communication_Skill_Score": 68.0,
                    "Internship_Experience": 0, "Projects": 2, "Certifications": 1,
                    "Aptitude_Score": 70.0, "Attendance": 80.0
                }),
                ("Vulnerable Student (Needs Improvement)", {
                    "CGPA": 5.8, "10th_Percentage": 60.0, "12th_Percentage": 58.0,
                    "Backlogs": 2, "Coding_Skill_Score": 45.0, "Communication_Skill_Score": 50.0,
                    "Internship_Experience": 0, "Projects": 1, "Certifications": 0,
                    "Aptitude_Score": 52.0, "Attendance": 68.0
                })
            ]

            for name, profile in demo_profiles:
                print(f"\n--- PROFILE: {name} ---")
                res = predictor.predict(profile)
                print(format_prediction_card(res))

        elif choice == "3":
            report_path = os.path.join(base_dir, "results", "analysis_summary.txt")
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    print(f.read())
            else:
                print("[!] Analysis report not found. Run main.py first.")

        elif choice == "4":
            meta_path = os.path.join(base_dir, "results", "saved_models", "model_metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    print("\n--- MODEL METADATA & BENCHMARKS ---")
                    print(f.read())
            else:
                print("[!] Model metadata not found. Run main.py first.")

        elif choice == "5":
            print("\n[+] Exiting Placement Prediction System. Thank you!")
            break
        else:
            print("[!] Invalid option. Please select between 1 and 5.")


if __name__ == "__main__":
    run_cli_menu()
