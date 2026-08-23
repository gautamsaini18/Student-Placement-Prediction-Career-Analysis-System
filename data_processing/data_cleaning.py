"""
data_processing/data_cleaning.py
--------------------------------
Implements a robust data cleaning pipeline using Pandas and NumPy.
- Checks dataset shape, data types, null counts, and duplicates.
- Handles missing values via median imputation.
- Removes duplicate rows.
- Validates numerical boundary constraints.
- Exports clean data for downstream analysis and ML training.
"""

import os
import pandas as pd
import numpy as np


FEATURE_RANGES = {
    "CGPA": (0.0, 10.0),
    "10th_Percentage": (0.0, 100.0),
    "12th_Percentage": (0.0, 100.0),
    "Backlogs": (0, 15),
    "Coding_Skill_Score": (0.0, 100.0),
    "Communication_Skill_Score": (0.0, 100.0),
    "Internship_Experience": (0, 1),
    "Projects": (0, 20),
    "Certifications": (0, 20),
    "Aptitude_Score": (0.0, 100.0),
    "Attendance": (0.0, 100.0),
    "Placement": (0, 1)
}


def clean_placement_data(file_path: str, verbose: bool = True) -> pd.DataFrame:
    """
    Loads, inspects, cleans, and validates the student placement dataset.

    Parameters:
        file_path (str): Path to raw dataset CSV file.
        verbose (bool): Whether to print detailed inspection logs.

    Returns:
        pd.DataFrame: Cleaned pandas DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    if verbose:
        print("==================================================")
        print("           DATA CLEANING PIPELINE                 ")
        print("==================================================")

    # 1. Load Dataset
    df = pd.read_csv(file_path)
    initial_shape = df.shape
    if verbose:
        print(f"[*] Raw Dataset Loaded: {initial_shape[0]} rows, {initial_shape[1]} columns")
        print("\n--- Initial Missing Values ---")
        print(df.isnull().sum())

    # 2. Check and Remove Duplicate Records
    num_duplicates = df.duplicated().sum()
    if verbose:
        print(f"\n[*] Duplicate rows detected: {num_duplicates}")
    
    if num_duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        if verbose:
            print(f"[+] Removed {num_duplicates} duplicate rows. New shape: {df.shape}")

    # 3. Handle Missing Values using Median Imputation
    cols_with_missing = df.columns[df.isnull().any()].tolist()
    if cols_with_missing:
        if verbose:
            print(f"\n[*] Handling missing values for columns: {cols_with_missing}")
        for col in cols_with_missing:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            if verbose:
                print(f"    -> Imputed missing values in '{col}' using median: {median_val:.2f}")
    else:
        if verbose:
            print("\n[*] No missing values detected in dataset.")

    # 4. Correct Data Types & Enforce Boundary Constraints
    if verbose:
        print("\n[*] Enforcing Data Types and Numerical Boundary Constraints...")

    # Integer columns
    int_cols = ["Backlogs", "Internship_Experience", "Projects", "Certifications", "Placement"]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Float columns
    float_cols = ["CGPA", "10th_Percentage", "12th_Percentage", "Coding_Skill_Score",
                  "Communication_Skill_Score", "Aptitude_Score", "Attendance"]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)

    # Range clip verification
    for col, (min_val, max_val) in FEATURE_RANGES.items():
        if col in df.columns:
            out_of_bounds = ((df[col] < min_val) | (df[col] > max_val)).sum()
            if out_of_bounds > 0:
                if verbose:
                    print(f"    -> Warning: Clipping {out_of_bounds} values in '{col}' to range [{min_val}, {max_val}]")
                df[col] = df[col].clip(lower=min_val, upper=max_val)

    final_shape = df.shape
    if verbose:
        print("\n--------------------------------------------------")
        print(f"[+] CLEANING COMPLETED!")
        print(f"    Initial Shape: {initial_shape}")
        print(f"    Final Cleaned Shape: {final_shape}")
        print(f"    Total Missing Values Remaining: {df.isnull().sum().sum()}")
        print(f"    Total Duplicate Rows Remaining: {df.duplicated().sum()}")
        print("==================================================\n")

    return df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(base_dir, "dataset", "student_placement.csv")
    cleaned_df = clean_placement_data(raw_path)

    # Save cleaned output
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "cleaned_student_placement.csv")
    cleaned_df.to_csv(out_path, index=False)
    print(f"[+] Saved cleaned dataset to: {out_path}")
