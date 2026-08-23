"""
visualization/visualizations.py
-------------------------------
Generates high-quality academic visualization graphs using ONLY Matplotlib.
Includes 11 distinct plots visualizing student features, placement distribution,
feature importances, and machine learning model metrics.

All charts include proper titles, axis labels, legends, grid lines, and visual styling.
Saved to results/visualizations/
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Set global Matplotlib aesthetic style
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 0.8


def create_all_visualizations(df: pd.DataFrame, output_dir: str = None) -> list:
    """
    Generates and saves all 11 required Matplotlib visualization charts.

    Parameters:
        df (pd.DataFrame): Cleaned placement dataset.
        output_dir (str): Folder path where image PNG files will be saved.

    Returns:
        list: List of generated chart image file paths.
    """
    if output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(base_dir, "results", "visualizations")

    os.makedirs(output_dir, exist_ok=True)
    generated_files = []

    # ---------------------------------------------------------
    # 1. Placement Distribution (Pie Chart & Bar Chart)
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    counts = df["Placement"].value_counts()
    labels = ["Not Placed (0)", "Placed (1)"]
    colors = ["#E74C3C", "#2ECC71"]

    ax1.pie(counts, labels=labels, autopct='%1.1f%%', colors=colors, startangle=140,
            explode=(0.05, 0), shadow=True, textprops={'fontsize': 11, 'weight': 'bold'})
    ax1.set_title("Student Placement Percentage", fontsize=13, fontweight='bold', pad=15)

    bars = ax2.bar(labels, counts, color=colors, width=0.5, edgecolor='black', linewidth=0.7)
    ax2.set_ylabel("Number of Students", fontsize=11, fontweight='bold')
    ax2.set_title("Student Placement Count", fontsize=13, fontweight='bold', pad=15)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 10, f'{height}',
                 ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.tight_layout()
    p1 = os.path.join(output_dir, "1_placement_distribution.png")
    plt.savefig(p1, dpi=300, bbox_inches='tight')
    plt.close()
    generated_files.append(p1)

    # Helper function for split histograms / boxplots
    def plot_feature_vs_placement(feature_col, title, xlabel, filename):
        fig, ax = plt.subplots(figsize=(8, 5))
        placed = df[df["Placement"] == 1][feature_col]
        not_placed = df[df["Placement"] == 0][feature_col]

        bp = ax.boxplot([not_placed, placed], tick_labels=["Not Placed", "Placed"],
                        patch_artist=True, medianprops=dict(color="black", linewidth=1.5))
        
        colors = ['#FF7675', '#55E6C1']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)

        ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        ax.set_xlabel("Placement Status", fontsize=11, fontweight='bold')
        ax.set_ylabel(xlabel, fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        plt.tight_layout()
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return filepath

    # ---------------------------------------------------------
    # 2. CGPA vs Placement
    # ---------------------------------------------------------
    generated_files.append(plot_feature_vs_placement(
        "CGPA", "CGPA Distribution by Placement Outcome", "CGPA (0 - 10)", "2_cgpa_vs_placement.png"
    ))

    # ---------------------------------------------------------
    # 3. Coding Skill vs Placement
    # ---------------------------------------------------------
    generated_files.append(plot_feature_vs_placement(
        "Coding_Skill_Score", "Coding Skill Score by Placement Outcome", "Coding Score (0 - 100)", "3_coding_vs_placement.png"
    ))

    # ---------------------------------------------------------
    # 4. Communication Skill vs Placement
    # ---------------------------------------------------------
    generated_files.append(plot_feature_vs_placement(
        "Communication_Skill_Score", "Communication Skill Score by Placement Outcome", "Communication Score (0 - 100)", "4_communication_vs_placement.png"
    ))

    # ---------------------------------------------------------
    # 5. Aptitude Score vs Placement
    # ---------------------------------------------------------
    generated_files.append(plot_feature_vs_placement(
        "Aptitude_Score", "Aptitude Score by Placement Outcome", "Aptitude Score (0 - 100)", "5_aptitude_vs_placement.png"
    ))

    # ---------------------------------------------------------
    # 6. Attendance vs Placement
    # ---------------------------------------------------------
    generated_files.append(plot_feature_vs_placement(
        "Attendance", "Attendance Percentage by Placement Outcome", "Attendance (%)", "6_attendance_vs_placement.png"
    ))

    # ---------------------------------------------------------
    # 7. Projects vs Placement
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    proj_data = df.groupby(["Projects", "Placement"]).size().unstack(fill_value=0)
    proj_data.plot(kind="bar", stacked=False, color=['#E74C3C', '#2ECC71'], ax=ax, edgecolor='black', width=0.7)
    ax.set_title("Number of Projects vs Placement Outcome", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Number of Projects Completed", fontsize=11, fontweight='bold')
    ax.set_ylabel("Student Count", fontsize=11, fontweight='bold')
    ax.legend(["Not Placed", "Placed"], loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p7 = os.path.join(output_dir, "7_projects_vs_placement.png")
    plt.savefig(p7, dpi=300, bbox_inches='tight')
    plt.close()
    generated_files.append(p7)

    # ---------------------------------------------------------
    # 8. Certifications vs Placement
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    cert_data = df.groupby(["Certifications", "Placement"]).size().unstack(fill_value=0)
    cert_data.plot(kind="bar", stacked=False, color=['#E74C3C', '#2ECC71'], ax=ax, edgecolor='black', width=0.7)
    ax.set_title("Certifications vs Placement Outcome", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Number of Certifications Earned", fontsize=11, fontweight='bold')
    ax.set_ylabel("Student Count", fontsize=11, fontweight='bold')
    ax.legend(["Not Placed", "Placed"], loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p8 = os.path.join(output_dir, "8_certifications_vs_placement.png")
    plt.savefig(p8, dpi=300, bbox_inches='tight')
    plt.close()
    generated_files.append(p8)

    # ---------------------------------------------------------
    # 9. Internship Experience vs Placement
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    intern_data = df.groupby(["Internship_Experience", "Placement"]).size().unstack(fill_value=0)
    intern_data.plot(kind="bar", stacked=False, color=['#E74C3C', '#2ECC71'], ax=ax, edgecolor='black', width=0.4)
    ax.set_title("Internship Experience vs Placement Outcome", fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Internship (0)", "Has Internship (1)"], rotation=0, fontweight='bold')
    ax.set_xlabel("Internship Experience", fontsize=11, fontweight='bold')
    ax.set_ylabel("Student Count", fontsize=11, fontweight='bold')
    ax.legend(["Not Placed", "Placed"], loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p9 = os.path.join(output_dir, "9_internship_vs_placement.png")
    plt.savefig(p9, dpi=300, bbox_inches='tight')
    plt.close()
    generated_files.append(p9)

    print(f"[+] Successfully generated baseline data graphs in: {output_dir}")
    return generated_files


def plot_feature_importance(importance_dict: dict, output_file: str):
    """Plots horizontal bar chart of feature importances derived from trained ML model."""
    features = list(importance_dict.keys())
    scores = list(importance_dict.values())

    # Sort ascending for horizontal bar chart
    sorted_pairs = sorted(zip(scores, features))
    scores_sorted, features_sorted = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(features_sorted, scores_sorted, color="#3498DB", edgecolor="black", height=0.6)
    
    # Highlight top 3 features
    for i in range(1, 4):
        bars[-i].set_facecolor("#2ECC71")

    ax.set_title("Feature Importance Analysis (Random Forest Model)", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Relative Importance Score", fontsize=11, fontweight='bold')
    ax.set_ylabel("Student Attributes", fontsize=11, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2., f'{width:.3f}',
                ha='left', va='center', fontweight='bold', fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved Feature Importance chart to: {output_file}")


def plot_model_comparison(comparison_df: pd.DataFrame, output_file: str):
    """Plots Matplotlib bar chart comparing Accuracy, Precision, Recall, F1-Score across models."""
    fig, ax = plt.subplots(figsize=(11, 6))

    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.18

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    colors = ["#3498DB", "#9B59B6", "#E67E22", "#2ECC71"]

    for i, metric in enumerate(metrics):
        values = comparison_df[metric].tolist()
        rects = ax.bar(x + i*width, values, width, label=metric, color=colors[i], edgecolor='black', linewidth=0.5)
        for rect in rects:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2., height + 0.01, f'{height:.2f}',
                    ha='center', va='bottom', fontsize=8, rotation=90)

    ax.set_title("Classification Model Evaluation Comparison", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Machine Learning Algorithms", fontsize=11, fontweight='bold')
    ax.set_ylabel("Evaluation Score (0.0 - 1.0)", fontsize=11, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved Model Comparison chart to: {output_file}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_path = os.path.join(base_dir, "results", "cleaned_student_placement.csv")
    df = pd.read_csv(cleaned_path)
    create_all_visualizations(df)
