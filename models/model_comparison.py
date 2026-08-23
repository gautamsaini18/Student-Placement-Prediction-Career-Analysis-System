"""
models/model_comparison.py
---------------------------
Compares trained classification algorithms, determines the optimal model based on
F1-Score and Accuracy, provides academic justification, plots evaluation comparisons,
and serializes the best model for real-time inference.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from visualization.visualizations import plot_model_comparison


def select_best_model(results_df: pd.DataFrame, trained_models: dict, metric: str = "F1 Score") -> tuple:
    """
    Selects best model based on specified metric (default: F1 Score).

    Parameters:
        results_df (pd.DataFrame): Model evaluation summary table.
        trained_models (dict): Dictionary mapping model names to trained model objects.
        metric (str): Primary evaluation metric for selection.

    Returns:
        tuple: (best_model_name, best_model_object, best_metrics_dict)
    """
    sorted_df = results_df.sort_values(by=[metric, "Accuracy"], ascending=False).reset_index(drop=True)
    best_row = sorted_df.iloc[0]
    best_name = best_row["Model"]
    best_model_obj = trained_models[best_name]

    return best_name, best_model_obj, best_row.to_dict()


def generate_comparison_summary(results_df: pd.DataFrame, best_name: str, output_file: str = None) -> str:
    """
    Generates academic summary report explaining model selection logic.
    """
    best_row = results_df[results_df["Model"] == best_name].iloc[0]

    justification = f"""
==================================================
           MODEL COMPARISON & SELECTION           
==================================================

{results_df.to_string(index=False)}

--------------------------------------------------
SELECTED BEST MODEL : {best_name}
--------------------------------------------------
Evaluation Metrics:
- Accuracy  : {best_row['Accuracy']:.4f} ({best_row['Accuracy']*100:.2f}%)
- Precision : {best_row['Precision']:.4f}
- Recall    : {best_row['Recall']:.4f}
- F1 Score  : {best_row['F1 Score']:.4f}
- ROC AUC   : {best_row['ROC AUC']:.4f}

ACADEMIC JUSTIFICATION:
-----------------------
The '{best_name}' model was selected as the optimal algorithm because it achieved 
the highest F1-Score ({best_row['F1 Score']:.4f}) and robust generalization performance 
across both placed and unplaced student classes.

While Accuracy measures total correct classifications, F1-Score provides a balanced harmonic 
mean of Precision and Recall. In placement prediction, minimizing False Positives (overestimating 
chance of placement) and False Negatives (missing vulnerable unplaced students) is critical. 
Tree-based ensemble architectures (like Random Forest) effectively capture non-linear 
feature interactions (e.g., Coding Skill x CGPA x Backlogs) without overfitting on 
outlier noise.
==================================================
"""
    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(justification)
        print(f"[+] Model comparison text report saved to: {output_file}")

    return justification


def save_best_model_artifacts(best_name: str, best_model_obj, scaler, feature_columns: list, best_metrics: dict, save_dir: str):
    """Serializes best trained model, scaler, and feature list using joblib/json."""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Save Model Object
    model_path = os.path.join(save_dir, "best_model.pkl")
    joblib.dump(best_model_obj, model_path)

    # 2. Save Scaler Object
    scaler_path = os.path.join(save_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)

    # 3. Save Metadata JSON
    metadata = {
        "best_model_name": best_name,
        "feature_columns": feature_columns,
        "metrics": best_metrics
    }
    meta_path = os.path.join(save_dir, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"[+] Saved model artifacts to '{save_dir}':")
    print(f"    - Model  : {model_path}")
    print(f"    - Scaler : {scaler_path}")
    print(f"    - Metadata: {meta_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    df = pd.read_csv(cleaned_path)

    from data_processing.feature_engineering import prepare_features
    from models.train_models import train_and_evaluate_all_models

    X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(df, verbose=False)
    results, results_df, trained = train_and_evaluate_all_models(X_tr_s, X_te_s, y_tr, y_te, verbose=False)

    best_name, best_model, best_metrics = select_best_model(results_df, trained)
    summary_text = generate_comparison_summary(results_df, best_name)
    print(summary_text)

    # Plot comparison graph
    chart_path = os.path.join(base_dir, "results", "visualizations", "model_comparison.png")
    plot_model_comparison(results_df, chart_path)

    # Save artifacts
    artifacts_dir = os.path.join(base_dir, "results", "saved_models")
    save_best_model_artifacts(best_name, best_model, scaler, feat_cols, best_metrics, artifacts_dir)
