"""
models/train_models.py
----------------------
Trains multiple classification models available in Scikit-learn:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM with probability=True)

Computes standard academic evaluation metrics:
Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)


def get_model_dictionary(random_state: int = 42) -> dict:
    """Returns initialized dictionary of Scikit-learn classification models."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, kernel='rbf', random_state=random_state)
    }


def train_and_evaluate_all_models(X_train_scaled, X_test_scaled, y_train, y_test, verbose: bool = True) -> tuple:
    """
    Trains all 5 Scikit-learn models and calculates performance metrics.

    Parameters:
        X_train_scaled (array-like): Standardized training features.
        X_test_scaled (array-like): Standardized testing features.
        y_train (array-like): Training target binary labels.
        y_test (array-like): Testing target binary labels.
        verbose (bool): Whether to log detailed evaluation results.

    Returns:
        tuple: (results_dict, results_dataframe, trained_models_dict)
    """
    if verbose:
        print("==================================================")
        print("       MACHINE LEARNING MODEL TRAINING            ")
        print("==================================================")

    models = get_model_dictionary()
    results = {}
    table_data = []
    trained_models = {}

    for name, model in models.items():
        # 1. Fit Model
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model

        # 2. Predict Classes & Probabilities
        y_pred = model.predict(X_test_scaled)
        
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_proba = y_pred

        # 3. Calculate Performance Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "roc_auc": roc_auc
        }

        table_data.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC AUC": round(roc_auc, 4)
        })

        if verbose:
            print(f"[*] Model: {name:20s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

    results_df = pd.DataFrame(table_data)
    if verbose:
        print("==================================================\n")

    return results, results_df, trained_models


if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    df = pd.read_csv(cleaned_path)
    
    from data_processing.feature_engineering import prepare_features
    X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(df, verbose=False)
    
    res, res_df, trained = train_and_evaluate_all_models(X_tr_s, X_te_s, y_tr, y_te)
    print(res_df.to_string(index=False))
