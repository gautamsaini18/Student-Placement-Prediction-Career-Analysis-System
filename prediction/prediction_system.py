"""
prediction/prediction_system.py
--------------------------------
Implements real-time inference and input validation for student placement prediction.
- Validates student input parameters against numeric boundary constraints.
- Loads trained model & scaler artifacts.
- Transforms user features using StandardScaler.
- Predicts placement outcome label & model estimated placement probability.
- Integrates rule-based recommendations, package tiers, and job role matching.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prediction.recommendation_engine import (
    generate_recommendations,
    classify_placement_tier,
    recommend_job_roles,
    calculate_peer_benchmarks
)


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
    "Attendance": (0.0, 100.0)
}

FEATURE_ORDER = [
    "CGPA", "10th_Percentage", "12th_Percentage", "Backlogs",
    "Coding_Skill_Score", "Communication_Skill_Score",
    "Internship_Experience", "Projects", "Certifications",
    "Aptitude_Score", "Attendance"
]


class PlacementPredictor:
    """Placement Prediction System class that wraps model inference and validation."""

    def __init__(self, model_dir: str = None):
        if model_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_dir = os.path.join(base_dir, "results", "saved_models")

        self.model_path = os.path.join(model_dir, "best_model.pkl")
        self.scaler_path = os.path.join(model_dir, "scaler.pkl")

        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Model or Scaler not found in '{model_dir}'. Run main training pipeline first.")

        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    @staticmethod
    def validate_inputs(student_data: dict) -> tuple:
        """
        Validates student dictionary against feature boundary ranges.

        Returns:
            tuple: (is_valid: bool, error_messages: list)
        """
        errors = []
        for feat, (min_val, max_val) in FEATURE_RANGES.items():
            if feat not in student_data:
                errors.append(f"Missing feature field: '{feat}'")
                continue
            
            val = student_data[feat]
            try:
                val_float = float(val)
                if val_float < min_val or val_float > max_val:
                    errors.append(f"'{feat}' value {val_float} out of valid range [{min_val}, {max_val}]")
            except (ValueError, TypeError):
                errors.append(f"Invalid numeric input for '{feat}': {val}")

        return (len(errors) == 0, errors)

    def predict(self, student_data: dict) -> dict:
        """
        Predicts placement probability and outcome for a single student.

        Parameters:
            student_data (dict): Student raw attributes.

        Returns:
            dict: Comprehensive prediction output including tiers & role matching.
        """
        is_valid, errors = self.validate_inputs(student_data)
        if not is_valid:
            raise ValueError("Input Validation Failed:\n" + "\n".join(errors))

        # Create DataFrame with exact column names to match pre-fitted StandardScaler
        input_df = pd.DataFrame([{col: float(student_data[col]) for col in FEATURE_ORDER}])

        # Scale features using pre-fitted scaler
        scaled_array = self.scaler.transform(input_df)

        # Predict binary class (1 / 0)
        prediction_class = int(self.model.predict(scaled_array)[0])

        # Predict placement probability (%)
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(scaled_array)[0]
            placement_prob = float(probabilities[1]) * 100.0
        else:
            placement_prob = 100.0 if prediction_class == 1 else 0.0

        # Determine prediction category label
        if placement_prob >= 75.0:
            prediction_label = "HIGH PLACEMENT CHANCE"
        elif placement_prob >= 50.0:
            prediction_label = "MODERATE PLACEMENT CHANCE"
        else:
            prediction_label = "LOW PLACEMENT CHANCE - NEEDS IMPROVEMENT"

        # Key driving factors
        important_factors = [
            "Coding Skill Score",
            "CGPA",
            "Aptitude Score",
            "Communication Skill Score",
            "Internship Experience"
        ]

        # Advanced Analysis
        recommendations = generate_recommendations(student_data)
        tier_info = classify_placement_tier(student_data, placement_prob)
        matched_roles = recommend_job_roles(student_data)
        peer_benchmarks = calculate_peer_benchmarks(student_data)

        return {
            "placement_class": prediction_class,
            "placement_probability": round(placement_prob, 2),
            "prediction_label": prediction_label,
            "placement_tier": tier_info,
            "recommended_roles": matched_roles,
            "peer_benchmarks": peer_benchmarks,
            "important_factors": important_factors,
            "recommendations": recommendations,
            "student_inputs": student_data
        }


def format_prediction_card(result: dict) -> str:
    """Formats prediction output dictionary into a clean terminal report card."""
    prob = result["placement_probability"]
    label = result["prediction_label"]
    inputs = result["student_inputs"]
    factors = result["important_factors"]
    recs = result["recommendations"]
    tier = result["placement_tier"]
    roles = result.get("recommended_roles", [])

    card = f"""
==================================================
        STUDENT PLACEMENT ANALYZER RESULT         
==================================================

Student Information:
  - CGPA                    : {inputs['CGPA']}
  - 10th Percentage         : {inputs['10th_Percentage']}%
  - 12th Percentage         : {inputs['12th_Percentage']}%
  - Backlogs                : {inputs['Backlogs']}
  - Coding Skill Score      : {inputs['Coding_Skill_Score']}/100
  - Communication Skill Score: {inputs['Communication_Skill_Score']}/100
  - Internship Experience   : {'Yes' if inputs['Internship_Experience'] == 1 else 'No'}
  - Projects                : {inputs['Projects']}
  - Certifications          : {inputs['Certifications']}
  - Aptitude Score          : {inputs['Aptitude_Score']}/100
  - Attendance              : {inputs['Attendance']}%

--------------------------------------------------
                 PREDICTION RESULT                
--------------------------------------------------
Model Estimated Placement Probability: {prob:.1f}%

Prediction Outcome:
  >>> {label} <<<

Career Placement Tier:
  >>> {tier['tier_name']} ({tier['salary_range']}) <<<
  Goal: {tier['next_goal']}

--------------------------------------------------
              MATCHED CSE JOB ROLES               
--------------------------------------------------
"""
    for role in roles:
        card += f"  - {role['title']} ({role['match_score']}% Match): {role['description']}\n"

    card += """
--------------------------------------------------
             IMPORTANT DRIVING FACTORS            
--------------------------------------------------
"""
    for idx, factor in enumerate(factors, 1):
        card += f"  {idx}. {factor}\n"

    card += """
--------------------------------------------------
               IMPROVEMENT AREAS                  
--------------------------------------------------
"""
    for rec in recs:
        card += f"  [+] {rec}\n"

    card += "==================================================\n"
    return card


if __name__ == "__main__":
    predictor = PlacementPredictor()
    test_input = {
        "CGPA": 8.2,
        "10th_Percentage": 82.0,
        "12th_Percentage": 79.0,
        "Backlogs": 0,
        "Coding_Skill_Score": 75.0,
        "Communication_Skill_Score": 72.0,
        "Internship_Experience": 1,
        "Projects": 4,
        "Certifications": 3,
        "Aptitude_Score": 81.0,
        "Attendance": 88.0
    }
    res = predictor.predict(test_input)
    print(format_prediction_card(res))
