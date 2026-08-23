"""
data_processing/feature_engineering.py
--------------------------------------
Implements feature processing and train/test dataset preparation.
- Separates input features (X) and binary target variable (y).
- Splits data into 80% Training and 20% Testing sets using stratified sampling.
- Applies StandardScaler to normalize numerical features.
- Prevents Data Leakage by fitting the scaler strictly on X_train.
- Saves the fitted scaler object for model serialization and inference.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "CGPA",
    "10th_Percentage",
    "12th_Percentage",
    "Backlogs",
    "Coding_Skill_Score",
    "Communication_Skill_Score",
    "Internship_Experience",
    "Projects",
    "Certifications",
    "Aptitude_Score",
    "Attendance"
]

TARGET_COLUMN = "Placement"


def prepare_features(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42, verbose: bool = True):
    """
    Prepares train/test datasets and fits StandardScaler on input features.

    Parameters:
        df (pd.DataFrame): Cleaned student placement DataFrame.
        test_size (float): Proportion of data allocated for testing (default: 0.20).
        random_state (int): Seed for random number generation.
        verbose (bool): Whether to log pipeline progress.

    Returns:
        tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler, FEATURE_COLUMNS)
    """
    if verbose:
        print("==================================================")
        print("           FEATURE ENGINEERING PIPELINE           ")
        print("==================================================")

    # 1. Feature Selection & Input/Target Separation
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    if verbose:
        print(f"[*] Total Input Features: {len(FEATURE_COLUMNS)}")
        print(f"[*] Target Variable: '{TARGET_COLUMN}' (Classes: {np.unique(y)})")

    # 2. Stratified Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if verbose:
        print(f"[*] Train/Test Split Ratio: {int((1-test_size)*100)}/{int(test_size*100)}")
        print(f"    - Training Records : {len(X_train)} (Placed: {y_train.sum()})")
        print(f"    - Testing Records  : {len(X_test)} (Placed: {y_test.sum()})")

    # 3. Standard Feature Scaling (Z-score Normalization)
    # Fit ONLY on X_train to prevent Data Leakage!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if verbose:
        print("[+] StandardScaler fitted on X_train (Data Leakage avoided).")
        print("==================================================\n")

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler, FEATURE_COLUMNS, X_train, X_test


def save_scaler(scaler, output_path: str):
    """Saves fitted StandardScaler artifact via joblib."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(scaler, output_path)
    print(f"[+] Fitted StandardScaler saved to: {output_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    df = pd.read_csv(cleaned_path)

    X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(df)
    scaler_save_path = os.path.join(base_dir, "results", "saved_models", "scaler.pkl")
    save_scaler(scaler, scaler_save_path)
