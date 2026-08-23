"""
dataset/generate_dataset.py
---------------------------
Generates a realistic student placement dataset for academic ML demonstration.
Contains 1,200 student records with academic scores, technical skills, soft skills,
project experience, and placement outcomes.

Dataset is synthetic and generated specifically for academic research & demonstration.
"""

import os
import numpy as np
import pandas as pd


def generate_placement_data(num_samples: int = 1200, random_seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic student placement data.

    Parameters:
        num_samples (int): Number of student records to generate.
        random_seed (int): Random seed for reproducibility.

    Returns:
        pd.DataFrame: Synthetic student placement dataset.
    """
    np.random.seed(random_seed)

    # 1. CGPA: Normal distribution centered around 7.5 (range 5.0 to 9.8)
    cgpa = np.random.normal(loc=7.5, scale=1.1, size=num_samples)
    cgpa = np.clip(cgpa, 4.5, 9.9).round(2)

    # 2. 10th Percentage: Correlated with CGPA
    tenth_pct = cgpa * 8.5 + np.random.normal(loc=12, scale=5, size=num_samples)
    tenth_pct = np.clip(tenth_pct, 50.0, 98.5).round(2)

    # 3. 12th Percentage: Correlated with 10th percentage
    twelfth_pct = tenth_pct * 0.9 + np.random.normal(loc=7, scale=6, size=num_samples)
    twelfth_pct = np.clip(twelfth_pct, 48.0, 97.5).round(2)

    # 4. Backlogs: Poisson distribution (mostly 0, few with 1-4)
    backlogs = np.random.poisson(lam=0.4, size=num_samples)
    backlogs = np.clip(backlogs, 0, 8)

    # 5. Coding Skill Score: Correlated with CGPA + individual practice variance
    coding_score = cgpa * 7.5 + np.random.normal(loc=15, scale=12, size=num_samples)
    coding_score = np.clip(coding_score, 25.0, 99.0).round(2)

    # 6. Communication Skill Score: Independent normal distribution
    comm_score = np.random.normal(loc=68, scale=14, size=num_samples)
    comm_score = np.clip(comm_score, 30.0, 98.0).round(2)

    # 7. Internship Experience: Bernoulli trial influenced by CGPA & Coding
    internship_prob = 1 / (1 + np.exp(-(cgpa - 7.2 + (coding_score - 65) / 25)))
    internship = (np.random.rand(num_samples) < internship_prob).astype(int)

    # 8. Projects: 0 to 8 projects
    projects = np.random.poisson(lam=2.8, size=num_samples)
    projects = np.clip(projects, 0, 8)

    # 9. Certifications: 0 to 6 certifications
    certifications = np.random.poisson(lam=1.8, size=num_samples)
    certifications = np.clip(certifications, 0, 6)

    # 10. Aptitude Score: Normal distribution
    aptitude_score = np.random.normal(loc=66, scale=13, size=num_samples)
    aptitude_score = np.clip(aptitude_score, 30.0, 98.0).round(2)

    # 11. Attendance: High mean (82%) with variance
    attendance = np.random.normal(loc=82, scale=9, size=num_samples)
    attendance = np.clip(attendance, 55.0, 99.0).round(2)

    # Calculate placement log-odds (logit) based on realistic weights
    # Weighted influence of factors on placement chance
    z = (
        0.55 * (cgpa - 7.0) +
        0.045 * (coding_score - 60.0) +
        0.035 * (comm_score - 60.0) +
        0.030 * (aptitude_score - 60.0) +
        0.015 * (tenth_pct - 70.0) +
        0.015 * (twelfth_pct - 70.0) +
        0.020 * (attendance - 75.0) +
        0.35 * (projects - 2) +
        0.25 * (certifications - 1) +
        0.75 * internship -
        0.85 * backlogs -
        0.4  # baseline bias
    )

    # Add realistic noise for natural variance
    noise = np.random.normal(loc=0, scale=0.8, size=num_samples)
    prob_placed = 1 / (1 + np.exp(-(z + noise)))

    # Assign binary placement outcome
    placement = (prob_placed >= 0.50).astype(int)

    # Assemble DataFrame
    df = pd.DataFrame({
        "CGPA": cgpa,
        "10th_Percentage": tenth_pct,
        "12th_Percentage": twelfth_pct,
        "Backlogs": backlogs,
        "Coding_Skill_Score": coding_score,
        "Communication_Skill_Score": comm_score,
        "Internship_Experience": internship,
        "Projects": projects,
        "Certifications": certifications,
        "Aptitude_Score": aptitude_score,
        "Attendance": attendance,
        "Placement": placement
    })

    # Introduce intentional small anomalies for Data Cleaning demonstration:
    # 1. Missing values (~1.5% in Coding_Skill_Score and Attendance)
    missing_idx_coding = np.random.choice(num_samples, size=int(num_samples * 0.015), replace=False)
    missing_idx_att = np.random.choice(num_samples, size=int(num_samples * 0.015), replace=False)
    df.loc[missing_idx_coding, "Coding_Skill_Score"] = np.nan
    df.loc[missing_idx_att, "Attendance"] = np.nan

    # 2. Duplicate rows (~1%)
    dup_rows = df.iloc[:12].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "student_placement.csv")

    df = generate_placement_data(num_samples=1200)
    df.to_csv(file_path, index=False)
    print(f"[+] Dataset successfully created at: {file_path}")
    print(f"[+] Dataset shape: {df.shape}")
    print(f"[+] Total Placed: {df['Placement'].sum()} / {len(df)} ({df['Placement'].mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
