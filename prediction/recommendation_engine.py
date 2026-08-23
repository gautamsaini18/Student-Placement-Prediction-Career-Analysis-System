"""
prediction/recommendation_engine.py
-----------------------------------
Implements an advanced rule-based Career Recommendation & Analysis Engine.
Features:
1. Rule-based actionable improvement advice generation.
2. Placement Package Tier Classification (Tier 1: 12+ LPA, Tier 2: 6-12 LPA, Tier 3: 3.5-6 LPA).
3. CSE Job Role Matching (SDE, Data Analyst, Cloud/DevOps, Tech Consultant).
4. Peer Benchmark & Target Gap Analysis (comparing vs placed averages).
"""


BENCHMARKS = {
    "CGPA": 7.5,
    "Coding_Skill_Score": 70.0,
    "Communication_Skill_Score": 70.0,
    "Aptitude_Score": 70.0,
    "Projects": 3,
    "Certifications": 2,
    "Attendance": 75.0,
    "Backlogs": 0
}

PLACED_AVERAGES = {
    "CGPA": 7.78,
    "Coding_Skill_Score": 74.16,
    "Communication_Skill_Score": 68.66,
    "Aptitude_Score": 66.89,
    "Projects": 2.92,
    "Certifications": 1.92,
    "Attendance": 82.51,
    "Backlogs": 0.33
}

TOP_10_BENCHMARKS = {
    "CGPA": 8.80,
    "Coding_Skill_Score": 88.00,
    "Communication_Skill_Score": 85.00,
    "Aptitude_Score": 85.00,
    "Projects": 4.5,
    "Certifications": 3.5,
    "Attendance": 90.00,
    "Backlogs": 0
}


def classify_placement_tier(student_data: dict, placement_prob: float) -> dict:
    """
    Classifies student placement into realistic industry package tiers based on scores.

    Tiers:
    - Tier 1 (Product Companies / Core Tech | 12+ LPA)
    - Tier 2 (Enterprise IT / Mid-Market | 6 - 12 LPA)
    - Tier 3 (Mass Recruiters / IT Services | 3.5 - 6 LPA)
    """
    cgpa = student_data.get("CGPA", 0)
    coding = student_data.get("Coding_Skill_Score", 0)
    projects = student_data.get("Projects", 0)
    backlogs = student_data.get("Backlogs", 0)

    if placement_prob >= 75.0 and cgpa >= 8.2 and coding >= 78.0 and backlogs == 0 and projects >= 3:
        return {
            "tier_name": "Tier 1: Product & Core Tech Companies",
            "salary_range": "12.0 - 24.0 LPA",
            "tier_level": 1,
            "badge_color": "#22c55e",
            "next_goal": "Maintain current high standards and target competitive programming contests."
        }
    elif placement_prob >= 50.0 and cgpa >= 7.0 and coding >= 62.0 and backlogs <= 1:
        return {
            "tier_name": "Tier 2: Enterprise IT & Technology Solutions",
            "salary_range": "6.0 - 12.0 LPA",
            "tier_level": 2,
            "badge_color": "#38bdf8",
            "next_goal": f"Raise Coding Score by +{(78.0 - coding):.1f} pts & build 1 more project to unlock Tier 1 (12+ LPA)."
        }
    else:
        return {
            "tier_name": "Tier 3: Mass Recruiters & IT Services",
            "salary_range": "3.5 - 6.0 LPA",
            "tier_level": 3,
            "badge_color": "#f59e0b",
            "next_goal": f"Clear backlogs and increase Coding Score by +{(62.0 - coding):.1f} pts to reach Tier 2 (6+ LPA)."
        }


def recommend_job_roles(student_data: dict) -> list:
    """Matches student profile strengths to specific CSE job roles."""
    roles = []
    coding = student_data.get("Coding_Skill_Score", 0)
    comm = student_data.get("Communication_Skill_Score", 0)
    aptitude = student_data.get("Aptitude_Score", 0)
    projects = student_data.get("Projects", 0)
    cgpa = student_data.get("CGPA", 0)

    if coding >= 75.0 and projects >= 3:
        roles.append({
            "title": "Software Development Engineer (SDE)",
            "match_score": 95,
            "description": "Strong fit for Data Structures, Algorithms, and Core Software Engineering roles."
        })

    if aptitude >= 75.0 and cgpa >= 7.8:
        roles.append({
            "title": "Data Analyst / ML Trainee",
            "match_score": 88,
            "description": "Excellent analytical aptitude and solid academic consistency."
        })

    if comm >= 75.0 and projects >= 2:
        roles.append({
            "title": "Technical Solutions / Product Specialist",
            "match_score": 85,
            "description": "Great combination of soft skills, communication, and practical technical foundation."
        })

    if coding >= 65.0 and projects >= 2:
        roles.append({
            "title": "Full-Stack Web / Mobile Developer",
            "match_score": 82,
            "description": "Well suited for application development and web software projects."
        })

    if not roles:
        roles.append({
            "title": "Junior Associate Software Engineer",
            "match_score": 70,
            "description": "Entry-level software engineering foundation across core IT roles."
        })

    return roles


def calculate_peer_benchmarks(student_data: dict) -> dict:
    """Computes gap analysis between student metrics, placed average, and top 10% benchmark."""
    gaps = {}
    metrics = ["CGPA", "Coding_Skill_Score", "Communication_Skill_Score", "Aptitude_Score", "Projects", "Attendance"]

    for m in metrics:
        val = student_data.get(m, 0)
        avg = PLACED_AVERAGES[m]
        top = TOP_10_BENCHMARKS[m]

        gaps[m] = {
            "student_val": val,
            "placed_avg": avg,
            "top_10_avg": top,
            "gap_to_avg": round(val - avg, 2),
            "gap_to_top": round(val - top, 2)
        }

    return gaps


def generate_recommendations(student_data: dict) -> list:
    """
    Analyzes student metrics and generates personalized improvement recommendations.

    Parameters:
        student_data (dict): Student raw attribute dictionary.

    Returns:
        list: List of actionable recommendation strings.
    """
    recommendations = []

    # 1. Technical Coding Skill
    coding = student_data.get("Coding_Skill_Score", 0)
    if coding < BENCHMARKS["Coding_Skill_Score"]:
        recommendations.append(
            f"Improve coding skills (Current: {coding:.1f}/100, Target: 70+). Practice DSA and problem solving daily on LeetCode/HackerRank."
        )

    # 2. Academic CGPA
    cgpa = student_data.get("CGPA", 0)
    if cgpa < BENCHMARKS["CGPA"]:
        recommendations.append(
            f"Focus on improving academic CGPA (Current: {cgpa:.2f}, Target: 7.5+). High CGPA satisfies top company eligibility cutoffs."
        )

    # 3. Active Backlogs
    backlogs = student_data.get("Backlogs", 0)
    if backlogs > BENCHMARKS["Backlogs"]:
        recommendations.append(
            f"Prioritize clearing {backlogs} active backlog(s). Most recruiters require 0 active backlogs during placement drives."
        )

    # 4. Soft Skills & Communication
    comm = student_data.get("Communication_Skill_Score", 0)
    if comm < BENCHMARKS["Communication_Skill_Score"]:
        recommendations.append(
            f"Enhance communication & interview speaking skills (Current: {comm:.1f}/100, Target: 70+). Participate in mock interviews and GDs."
        )

    # 5. Practical Projects
    projects = student_data.get("Projects", 0)
    if projects < BENCHMARKS["Projects"]:
        recommendations.append(
            f"Build more practical projects (Current: {projects}, Target: 3+). Develop end-to-end full-stack or ML applications."
        )

    # 6. Aptitude & Reasoning
    aptitude = student_data.get("Aptitude_Score", 0)
    if aptitude < BENCHMARKS["Aptitude_Score"]:
        recommendations.append(
            f"Practice quantitative aptitude and logical reasoning (Current: {aptitude:.1f}/100, Target: 70+). Critical for round-1 online tests."
        )

    # 7. Industry Certifications
    certs = student_data.get("Certifications", 0)
    if certs < BENCHMARKS["Certifications"]:
        recommendations.append(
            f"Earn relevant technical industry certifications (Current: {certs}, Target: 2+). Validates domain proficiency."
        )

    # 8. Internship Experience
    internship = student_data.get("Internship_Experience", 0)
    if internship == 0:
        recommendations.append(
            "Gain practical internship experience or work on industry-sponsored open-source projects to strengthen your resume."
        )

    # 9. Academic Attendance
    attendance = student_data.get("Attendance", 0)
    if attendance < BENCHMARKS["Attendance"]:
        recommendations.append(
            f"Improve academic attendance (Current: {attendance:.1f}%, Target: 75%+). Maintain mandatory attendance threshold."
        )

    if not recommendations:
        recommendations.append("Excellent student profile! Keep honing your advanced problem-solving skills and mock interview practice.")

    return recommendations


if __name__ == "__main__":
    sample_student = {
        "CGPA": 8.4,
        "10th_Percentage": 85.0,
        "12th_Percentage": 82.0,
        "Backlogs": 0,
        "Coding_Skill_Score": 80.0,
        "Communication_Skill_Score": 75.0,
        "Internship_Experience": 1,
        "Projects": 4,
        "Certifications": 2,
        "Aptitude_Score": 82.0,
        "Attendance": 88.0
    }
    tier = classify_placement_tier(sample_student, 92.5)
    roles = recommend_job_roles(sample_student)
    benchmarks = calculate_peer_benchmarks(sample_student)
    
    print("--- Placement Tier ---")
    print(tier)
    print("\n--- Recommended Job Roles ---")
    for r in roles:
        print(f"• {r['title']} ({r['match_score']}% match)")
