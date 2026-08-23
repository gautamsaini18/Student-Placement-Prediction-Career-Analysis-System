"""
data_processing/data_analysis.py
--------------------------------
Performs Exploratory Data Analysis (EDA) on student placement data using Pandas, NumPy.
- Calculates descriptive statistics (mean, median, std, min, max).
- Analyzes feature distribution grouped by Placement outcome (Placed vs. Not Placed).
- Exports summary metrics report for academic documentation.
"""

import os
import pandas as pd
import numpy as np


def analyze_placement_data(df: pd.DataFrame, verbose: bool = True) -> dict:
    """
    Performs comprehensive exploratory statistical analysis on student placement data.

    Parameters:
        df (pd.DataFrame): Cleaned student placement DataFrame.
        verbose (bool): Whether to print detailed analysis to console.

    Returns:
        dict: Analytical summary metrics dictionary.
    """
    if verbose:
        print("==================================================")
        print("           EXPLORATORY DATA ANALYSIS              ")
        print("==================================================")

    num_records = len(df)
    placed_count = int(df["Placement"].sum())
    unplaced_count = num_records - placed_count
    placement_rate = (placed_count / num_records) * 100.0

    numerical_cols = [
        "CGPA", "10th_Percentage", "12th_Percentage", "Backlogs",
        "Coding_Skill_Score", "Communication_Skill_Score",
        "Projects", "Certifications", "Aptitude_Score", "Attendance"
    ]

    # Calculate overall descriptive statistics table
    stats_df = df[numerical_cols].agg(["mean", "median", "std", "min", "max"]).T
    stats_df.columns = ["Mean", "Median", "Std Dev", "Min", "Max"]

    # Grouped analysis: Placed vs Not Placed
    grouped_means = df.groupby("Placement")[numerical_cols + ["Internship_Experience"]].mean().T
    grouped_means.columns = ["Not Placed (Mean)", "Placed (Mean)"]
    grouped_means["Difference"] = grouped_means["Placed (Mean)"] - grouped_means["Not Placed (Mean)"]

    if verbose:
        print(f"[*] Total Records Analyzed: {num_records}")
        print(f"[*] Placement Outcome Distribution:")
        print(f"    - Placed Students    : {placed_count} ({placement_rate:.2f}%)")
        print(f"    - Unplaced Students  : {unplaced_count} ({100.0 - placement_rate:.2f}%)")
        print("\n--- Overall Descriptive Statistics ---")
        print(stats_df.round(2).to_string())

        print("\n--- Feature Comparison: Placed vs. Not Placed Students ---")
        print(grouped_means.round(2).to_string())
        print("==================================================\n")

    summary_metrics = {
        "num_records": num_records,
        "placed_count": placed_count,
        "unplaced_count": unplaced_count,
        "placement_rate": placement_rate,
        "descriptive_stats": stats_df.round(2).to_dict(),
        "grouped_means": grouped_means.round(2).to_dict()
    }

    return summary_metrics


def export_analysis_report(df: pd.DataFrame, output_file: str):
    """Exports structured EDA summary text report to specified file path."""
    metrics = analyze_placement_data(df, verbose=False)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("    STUDENT PLACEMENT DATA ANALYSIS REPORT        \n")
        f.write("==================================================\n\n")
        f.write(f"Total Student Records : {metrics['num_records']}\n")
        f.write(f"Placed Students       : {metrics['placed_count']} ({metrics['placement_rate']:.2f}%)\n")
        f.write(f"Unplaced Students     : {metrics['unplaced_count']} ({100.0 - metrics['placement_rate']:.2f}%)\n\n")
        
        f.write("--- Overall Descriptive Statistics ---\n")
        numerical_cols = [
            "CGPA", "10th_Percentage", "12th_Percentage", "Backlogs",
            "Coding_Skill_Score", "Communication_Skill_Score",
            "Projects", "Certifications", "Aptitude_Score", "Attendance"
        ]
        stats = df[numerical_cols].describe().T[["mean", "50%", "std", "min", "max"]]
        stats.columns = ["Mean", "Median", "Std Dev", "Min", "Max"]
        f.write(stats.round(2).to_string())
        f.write("\n\n--- Feature Means by Placement Outcome ---\n")
        grouped = df.groupby("Placement")[numerical_cols + ["Internship_Experience"]].mean().T
        grouped.columns = ["Not Placed", "Placed"]
        f.write(grouped.round(2).to_string())
        f.write("\n\n==================================================\n")

    print(f"[+] EDA Summary report exported to: {output_file}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    
    if os.path.exists(cleaned_path):
        df = pd.read_csv(cleaned_path)
    else:
        from data_cleaning import clean_placement_data
        raw_path = os.path.join(base_dir, "dataset", "student_placement.csv")
        df = clean_placement_data(raw_path)

    analyze_placement_data(df)
    report_path = os.path.join(base_dir, "results", "analysis_summary.txt")
    export_analysis_report(df, report_path)
