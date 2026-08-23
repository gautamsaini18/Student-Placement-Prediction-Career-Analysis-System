"""
models/feature_importance.py
-----------------------------
Extracts feature importance / influence scores from trained machine learning models.
- For Tree-based models (Random Forest / Decision Tree): Uses Gini importance / MDI.
- For Linear models (Logistic Regression): Uses absolute coefficient weights.
- Generates ASCII terminal bar visualizations.
- Plots Matplotlib horizontal feature importance bar chart.
"""

import os
import sys
import numpy as np
import pandas as pd
from visualization.visualizations import plot_feature_importance


def extract_feature_importance(model, feature_names: list, verbose: bool = True) -> dict:
    """
    Extracts feature importance scores dynamically from trained model.

    Parameters:
        model: Trained Scikit-learn model object.
        feature_names (list): List of feature column strings.
        verbose (bool): Whether to output formatted ASCII visualization to terminal.

    Returns:
        dict: Mapping from feature name to importance score (sorted descending).
    """
    importance_scores = None

    # Tree-based feature importance
    if hasattr(model, "feature_importances_"):
        importance_scores = model.feature_importances_
    # Linear model coefficients
    elif hasattr(model, "coef_"):
        importance_scores = np.abs(model.coef_[0])
        importance_scores = importance_scores / np.sum(importance_scores)  # Normalize
    else:
        # Fallback uniform weights for models without native importance (e.g., KNN)
        importance_scores = np.ones(len(feature_names)) / len(feature_names)

    # Map features to scores
    importance_dict = dict(zip(feature_names, importance_scores))
    
    # Sort descending
    sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))

    if verbose:
        print("==================================================")
        print("         FEATURE IMPORTANCE ANALYSIS              ")
        print("==================================================")
        max_len = max(len(f) for f in feature_names)
        max_val = max(sorted_importance.values())

        for feat, val in sorted_importance.items():
            # Render ASCII bar chart (max 20 blocks) using safe ASCII hash '#' for Windows CMD compatibility
            bar_len = int((val / max_val) * 20) if max_val > 0 else 0
            bar = "#" * bar_len
            print(f"{feat:{max_len}s} | {val:.4f} | {bar}")

        print("==================================================\n")

    return sorted_importance


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    df = pd.read_csv(cleaned_path)

    from data_processing.feature_engineering import prepare_features
    from models.train_models import get_model_dictionary

    X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(df, verbose=False)
    
    # Train Random Forest to demonstrate feature importance extraction
    rf = get_model_dictionary()["Random Forest"]
    rf.fit(X_tr_s, y_tr)

    importance_dict = extract_feature_importance(rf, feat_cols)
    chart_path = os.path.join(base_dir, "results", "visualizations", "feature_importance.png")
    plot_feature_importance(importance_dict, chart_path)
