"""
main.py
-------
Main Execution Orchestrator for the Student Placement Prediction & Career Analysis System.

Executes the complete Machine Learning project workflow in sequence:
1. Dataset Check / Generation (`dataset/generate_dataset.py`)
2. Data Cleaning (`data_processing/data_cleaning.py`)
3. Data Analysis & EDA Report (`data_processing/data_analysis.py`)
4. Visualization Generation (`visualization/visualizations.py`)
5. Feature Engineering & Scaling (`data_processing/feature_engineering.py`)
6. ML Model Training & Evaluation (`models/train_models.py`)
7. Model Comparison & Selection (`models/model_comparison.py`)
8. Feature Importance Analysis (`models/feature_importance.py`)
9. Artifact Serialization (`joblib`)
10. Launch Interactive User Interface (CLI, Tkinter GUI, or Local Web Server)
"""

import sys
import os
import argparse
import webbrowser
import pandas as pd

# Append workspace path to system module search path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.generate_dataset import main as generate_dataset_main
from data_processing.data_cleaning import clean_placement_data
from data_processing.data_analysis import analyze_placement_data, export_analysis_report
from data_processing.feature_engineering import prepare_features, save_scaler
from visualization.visualizations import create_all_visualizations, plot_feature_importance, plot_model_comparison
from models.train_models import train_and_evaluate_all_models
from models.model_comparison import select_best_model, generate_comparison_summary, save_best_model_artifacts
from models.feature_importance import extract_feature_importance
from prediction.prediction_system import PlacementPredictor, format_prediction_card
from ui.user_interface import run_cli_menu
from ui.gui_app import launch_gui
from web_server import start_web_server


def run_pipeline(verbose: bool = True):
    """Executes full end-to-end Machine Learning pipeline."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    csv_path = os.path.join(dataset_dir, "student_placement.csv")

    # STAGE 1: DATASET GENERATION
    if not os.path.exists(csv_path):
        if verbose:
            print("[*] Dataset CSV not found. Generating realistic synthetic dataset...")
        generate_dataset_main()

    # STAGE 2: DATA CLEANING
    cleaned_df = clean_placement_data(csv_path, verbose=verbose)
    results_dir = os.path.join(base_dir, "results")
    cleaned_csv_path = os.path.join(results_dir, "cleaned_student_placement.csv")
    os.makedirs(results_dir, exist_ok=True)
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    # STAGE 3: DATA ANALYSIS & EDA REPORT
    analyze_placement_data(cleaned_df, verbose=verbose)
    report_path = os.path.join(results_dir, "analysis_summary.txt")
    export_analysis_report(cleaned_df, report_path)

    # STAGE 4: VISUALIZATIONS
    viz_dir = os.path.join(results_dir, "visualizations")
    create_all_visualizations(cleaned_df, output_dir=viz_dir)

    # STAGE 5: FEATURE ENGINEERING & SCALING
    X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(cleaned_df, verbose=verbose)

    # STAGE 6: ML MODEL TRAINING
    results, results_df, trained_models = train_and_evaluate_all_models(
        X_tr_s, X_te_s, y_tr, y_te, verbose=verbose
    )

    # STAGE 7: MODEL COMPARISON & SELECTION
    best_name, best_model, best_metrics = select_best_model(results_df, trained_models, metric="F1 Score")
    summary_text = generate_comparison_summary(results_df, best_name, output_file=os.path.join(results_dir, "model_comparison_report.txt"))
    if verbose:
        print(summary_text)

    # Plot Model Comparison Bar Chart
    model_cmp_chart = os.path.join(viz_dir, "11_model_comparison.png")
    plot_model_comparison(results_df, model_cmp_chart)

    # STAGE 8: FEATURE IMPORTANCE ANALYSIS
    importance_dict = extract_feature_importance(best_model, feat_cols, verbose=verbose)
    feat_chart = os.path.join(viz_dir, "10_feature_importance.png")
    plot_feature_importance(importance_dict, feat_chart)

    # STAGE 9: MODEL SAVING & SERIALIZATION
    artifacts_dir = os.path.join(results_dir, "saved_models")
    save_best_model_artifacts(best_name, best_model, scaler, feat_cols, best_metrics, artifacts_dir)

    if verbose:
        print("\n[+] ML PIPELINE COMPLETED SUCCESSFULLY!\n")

    return best_name, best_metrics, artifacts_dir


def main():
    parser = argparse.ArgumentParser(description="Student Placement Prediction & Career Analysis System")
    parser.add_argument("--mode", type=str, choices=["cli", "gui", "web", "pipeline_only"], default="web",
                        help="Execution mode: 'web' (Local Web App URL), 'cli' (Terminal UI), 'gui' (Tkinter Desktop), 'pipeline_only' (ML training only)")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    args = parser.parse_args()

    # Step 1: Run complete ML training pipeline
    best_name, best_metrics, artifacts_dir = run_pipeline(verbose=True)

    # Step 2: Launch selected interface mode
    if args.mode == "web":
        httpd, url = start_web_server(args.port)
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[*] Web server stopped cleanly.")
    elif args.mode == "gui":
        print("[*] Launching Tkinter Graphical User Interface...")
        launch_gui()
    elif args.mode == "cli":
        print("[*] Launching Interactive Terminal User Interface...")
        predictor = PlacementPredictor(model_dir=artifacts_dir)
        run_cli_menu(predictor)
    elif args.mode == "pipeline_only":
        print("[+] Pipeline execution finished. Exiting without launching UI.")


if __name__ == "__main__":
    main()
