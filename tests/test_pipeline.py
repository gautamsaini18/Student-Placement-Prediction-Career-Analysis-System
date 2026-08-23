"""
tests/test_pipeline.py
----------------------
Automated Unit Test Suite for Student Placement Prediction & Career Analysis System.
Built using standard Python library 'unittest'.

Tests:
1. Dataset Generation & Shape Verification
2. Data Cleaning Pipeline (Imputation, Duplicate Removal, Bounds Clipping)
3. Feature Engineering & Scaling (Train/Test ratio, Data Leakage check)
4. Scikit-learn Model Training & Metric Calculations
5. Input Validation & Edge Case Bounds Constraints
6. Prediction System & Model Probability Inference
7. Rule-based Recommendation Engine Output
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Append workspace root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.generate_dataset import generate_placement_data
from data_processing.data_cleaning import clean_placement_data
from data_processing.feature_engineering import prepare_features
from models.train_models import train_and_evaluate_all_models
from prediction.prediction_system import PlacementPredictor, FEATURE_RANGES
from prediction.recommendation_engine import generate_recommendations


class TestPlacementSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Sets up test dataset and cleans it once for pipeline test suite."""
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.raw_csv = os.path.join(cls.base_dir, "dataset", "test_student_placement.csv")
        
        df = generate_placement_data(num_samples=200, random_seed=42)
        df.to_csv(cls.raw_csv, index=False)
        cls.cleaned_df = clean_placement_data(cls.raw_csv, verbose=False)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary test CSV file."""
        if os.path.exists(cls.raw_csv):
            os.remove(cls.raw_csv)

    def test_dataset_generation(self):
        """Verifies synthetic dataset shape and required feature columns."""
        self.assertGreaterEqual(len(self.cleaned_df), 200)
        required_cols = [
            "CGPA", "10th_Percentage", "12th_Percentage", "Backlogs",
            "Coding_Skill_Score", "Communication_Skill_Score",
            "Internship_Experience", "Projects", "Certifications",
            "Aptitude_Score", "Attendance", "Placement"
        ]
        for col in required_cols:
            self.assertIn(col, self.cleaned_df.columns)

    def test_data_cleaning(self):
        """Ensures zero missing values and zero duplicate rows after cleaning."""
        self.assertEqual(self.cleaned_df.isnull().sum().sum(), 0)
        self.assertEqual(self.cleaned_df.duplicated().sum(), 0)
        
        # Verify numerical boundary constraints
        self.assertTrue((self.cleaned_df["CGPA"] >= 0.0).all() and (self.cleaned_df["CGPA"] <= 10.0).all())
        self.assertTrue((self.cleaned_df["Backlogs"] >= 0).all())
        self.assertTrue((self.cleaned_df["Attendance"] >= 0.0).all() and (self.cleaned_df["Attendance"] <= 100.0).all())

    def test_feature_engineering_no_leakage(self):
        """Tests train/test split ratio and StandardScaler properties."""
        X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(self.cleaned_df, test_size=0.20, verbose=False)
        
        self.assertEqual(len(X_tr_s), int(len(self.cleaned_df) * 0.8))
        self.assertEqual(len(X_te_s), len(self.cleaned_df) - len(X_tr_s))
        
        # Verify scaler mean is close to 0 for training set
        np.testing.assert_almost_equal(scaler.mean_, X_tr.mean().values, decimal=4)

    def test_model_training(self):
        """Verifies all 5 models train and output metrics in valid range [0, 1]."""
        X_tr_s, X_te_s, y_tr, y_te, scaler, feat_cols, X_tr, X_te = prepare_features(self.cleaned_df, verbose=False)
        results, results_df, trained_models = train_and_evaluate_all_models(X_tr_s, X_te_s, y_tr, y_te, verbose=False)

        self.assertEqual(len(results), 5)
        for model_name, metrics in results.items():
            self.assertGreaterEqual(metrics["accuracy"], 0.50)
            self.assertLessEqual(metrics["accuracy"], 1.00)
            self.assertGreaterEqual(metrics["f1_score"], 0.50)

    def test_prediction_input_validation(self):
        """Tests range validation for valid and invalid inputs."""
        valid_student = {
            "CGPA": 8.0, "10th_Percentage": 80.0, "12th_Percentage": 75.0,
            "Backlogs": 0, "Coding_Skill_Score": 70.0, "Communication_Skill_Score": 70.0,
            "Internship_Experience": 1, "Projects": 3, "Certifications": 2,
            "Aptitude_Score": 75.0, "Attendance": 85.0
        }
        is_valid, errors = PlacementPredictor.validate_inputs(valid_student)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)

        # Invalid out-of-range CGPA (15.0) and negative backlogs (-2)
        invalid_student = valid_student.copy()
        invalid_student["CGPA"] = 15.0
        invalid_student["Backlogs"] = -2
        is_valid_inv, errors_inv = PlacementPredictor.validate_inputs(invalid_student)
        self.assertFalse(is_valid_inv)
        self.assertGreaterEqual(len(errors_inv), 2)

    def test_recommendation_engine(self):
        """Verifies recommendation generation for weak scores."""
        weak_student = {
            "CGPA": 6.0, "Coding_Skill_Score": 45.0, "Communication_Skill_Score": 50.0,
            "Backlogs": 1, "Projects": 1, "Certifications": 0, "Attendance": 65.0,
            "Aptitude_Score": 55.0, "Internship_Experience": 0
        }
        recs = generate_recommendations(weak_student)
        self.assertGreater(len(recs), 3)
        self.assertTrue(any("coding" in r.lower() for r in recs))
        self.assertTrue(any("backlog" in r.lower() for r in recs))


if __name__ == "__main__":
    unittest.main()
