"""
visualization/dashboard.py
--------------------------
Renders a custom Matplotlib Visual Performance Summary Dashboard for individual student predictions.
Displays:
1. Placement Probability Gauge / Horizontal Bar
2. Student Attributes vs Placed Student Benchmark Average
3. Top Driving Factors (Feature Importance)
4. Actionable Improvement Recommendations
"""

import os
import matplotlib.pyplot as plt
import numpy as np


def render_student_dashboard(student_data: dict, prediction_result: dict, show_fig: bool = False, save_path: str = None):
    """
    Renders a 4-panel visual summary dashboard card for a student prediction result.

    Parameters:
        student_data (dict): Student raw input features.
        prediction_result (dict): Output from prediction system (probability, class, factors, tips).
        show_fig (bool): Whether to trigger interactive plt.show().
        save_path (str): File path to save output dashboard PNG.
    """
    fig = plt.figure(figsize=(13, 8))
    fig.suptitle("STUDENT PLACEMENT ANALYZER & CAREER DASHBOARD", fontsize=16, fontweight='bold', y=0.98, color='#2C3E50')

    # Panel 1: Placement Probability Gauge Bar
    ax1 = fig.add_subplot(2, 2, 1)
    prob = prediction_result["placement_probability"]
    status = prediction_result["prediction_label"]
    color = "#2ECC71" if prediction_result["placement_class"] == 1 else "#E74C3C"

    ax1.barh([0], [prob], color=color, height=0.5, edgecolor='black', linewidth=1)
    ax1.barh([0], [100 - prob], left=[prob], color='#ECF0F1', height=0.5, edgecolor='black', linewidth=0.5)
    ax1.set_xlim(0, 100)
    ax1.set_yticks([])
    ax1.set_xlabel("Model Estimated Placement Probability (%)", fontsize=11, fontweight='bold')
    ax1.set_title(f"Prediction: {status}\nProbability: {prob:.1f}%", fontsize=13, fontweight='bold', color=color, pad=10)
    ax1.grid(axis='x', linestyle='--', alpha=0.5)
    ax1.text(prob/2 if prob > 20 else 5, 0, f"{prob:.1f}%", va='center', ha='center', fontweight='bold', color='white' if prob > 20 else 'black', fontsize=12)

    # Panel 2: Student Score Profile vs Placed Student Averages
    ax2 = fig.add_subplot(2, 2, 2)
    categories = ['CGPA (x10)', 'Coding', 'Comm.', 'Aptitude', 'Attendance']
    student_scores = [
        student_data["CGPA"] * 10,
        student_data["Coding_Skill_Score"],
        student_data["Communication_Skill_Score"],
        student_data["Aptitude_Score"],
        student_data["Attendance"]
    ]
    benchmark_scores = [78.0, 72.0, 70.0, 68.0, 84.0]  # Placed average benchmarks

    x = np.arange(len(categories))
    w = 0.35
    ax2.bar(x - w/2, student_scores, w, label='Student Score', color='#3498DB', edgecolor='black')
    ax2.bar(x + w/2, benchmark_scores, w, label='Placed Benchmark', color='#BDC3C7', edgecolor='black', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontweight='bold', fontsize=9)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Score / Percentage", fontweight='bold')
    ax2.set_title("Performance Profile vs Placed Benchmarks", fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    # Panel 3: Key Driving Factors
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.axis('off')
    ax3.set_title("Key Placement Driving Factors", fontsize=12, fontweight='bold', pad=10)
    top_factors = prediction_result.get("important_factors", ["Coding Skill", "CGPA", "Aptitude Score", "Communication"])
    
    text_content = "\n".join([f"  {idx+1}. {factor}" for idx, factor in enumerate(top_factors[:5])])
    ax3.text(0.05, 0.75, text_content, fontsize=11, fontweight='bold', va='top',
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#EBF5FB", edgecolor="#3498DB", linewidth=1.5))

    # Panel 4: Actionable Recommendations
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    ax4.set_title("Actionable Improvement Recommendations", fontsize=12, fontweight='bold', pad=10)
    recommendations = prediction_result.get("recommendations", ["Focus on maintaining consistent performance."])
    
    rec_text = "\n".join([f"• {rec}" for rec in recommendations[:5]])
    ax4.text(0.05, 0.85, rec_text, fontsize=10, va='top', wrap=True,
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#FEF9E7", edgecolor="#F1C40F", linewidth=1.5))

    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[+] Student Dashboard saved to: {save_path}")

    if show_fig:
        plt.show()
    else:
        plt.close()

    return save_path
