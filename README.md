# Student Placement Prediction & Career Analysis System

A complete Machine Learning academic project for 7th-Semester B.Tech Computer Science and Engineering (CSE) students. 

The system uses supervised machine learning algorithms to predict a student's placement outcome and model-estimated placement probability percentage based on academic achievements, technical competencies, soft skills, and practical experience. Additionally, it features a rule-based career recommendation engine and visual analytical dashboards.

---

## 📌 Project Objective

To build an end-to-end Machine Learning solution that:
1. Preprocesses and cleans raw student dataset records.
2. Performs Exploratory Data Analysis (EDA) to uncover key placement drivers.
3. Evaluates and compares 5 distinct Scikit-learn classification algorithms.
4. Identifies feature importances and key influence factors.
5. Deploys real-time inference via an interactive UI (Terminal CLI & Tkinter Desktop GUI).
6. Provides actionable rule-based career improvement guidance for students.

---

## 💻 Allowed Technologies Used

* **Programming Language**: Python (v3.10+)
* **Data Processing & Analysis**: NumPy, Pandas
* **Data Visualization**: Matplotlib (ONLY standard Matplotlib used)
* **Machine Learning Framework**: Scikit-learn (`sklearn`)
* **Model Serialization**: `joblib`
* **User Interface**: Python Standard Library (`sys`, `os`, `argparse`, `tkinter`)

> ⛔ **Strict Constraints Followed**: No TensorFlow, PyTorch, Keras, XGBoost, LightGBM, OpenAI/LLM APIs, Seaborn, Plotly, Streamlit, Flask, FastAPI, Django, React, or External Databases were used.

---

## 📊 Dataset Description

* **Source**: Synthetic dataset generated for academic demonstration & research (`dataset/student_placement.csv`).
* **Records**: 1,200 unique student entries.
* **Missing & Duplicate Handling**: Contains ~1.5% intentional missing values and ~1% duplicate records to demonstrate data cleaning pipelines.

### Input Features (11 Attributes)
1. **CGPA**: Cumulative Grade Point Average (0.0 – 10.0)
2. **10th Percentage**: Secondary examination score percentage (0.0 – 100.0)
3. **12th Percentage**: Higher secondary examination score percentage (0.0 – 100.0)
4. **Backlogs**: Count of active/uncleared subject backlogs (0 – 10)
5. **Coding Skill Score**: Data Structures, Algorithms & Problem-solving score (0 – 100)
6. **Communication Skill Score**: Soft skills, spoken English, and mock interview score (0 – 100)
7. **Internship Experience**: Binary flag (1 = Has Internship, 0 = No Internship)
8. **Projects**: Number of practical software/hardware projects completed (0 – 10)
9. **Certifications**: Number of domain industry certifications earned (0 – 10)
10. **Aptitude Score**: Quantitative aptitude, logical reasoning, and verbal score (0 – 100)
11. **Attendance**: Academic course attendance percentage (0.0 – 100.0)

### Target Variable
* **Placement**: Binary Outcome (`1` = Placed, `0` = Not Placed)

---

## ⚙️ Project Architecture & Pipeline Stages

```
Student_Placement_Prediction/
│
├── dataset/
│   ├── generate_dataset.py       # Realistic synthetic dataset generator
│   └── student_placement.csv     # Raw dataset CSV file
│
├── data_processing/
│   ├── data_cleaning.py          # Missing value imputation, duplicate removal & bounds validation
│   ├── data_analysis.py         # EDA summary statistics & group comparison
│   └── feature_engineering.py    # Stratified train/test split & StandardScaler normalization
│
├── visualization/
│   ├── visualizations.py        # Matplotlib visualization generator (11 plots)
│   └── dashboard.py             # Student visual performance summary dashboard
│
├── models/
│   ├── train_models.py           # Trains 5 Scikit-learn classifiers
│   ├── model_comparison.py       # Metrics comparison, optimal model selection & saving
│   └── feature_importance.py     # Gini/coefficient feature importance extraction
│
├── prediction/
│   ├── prediction_system.py      # Input validation, scaling & probability prediction
│   └── recommendation_engine.py  # Rule-based career guidance advice generator
│
├── ui/
│   ├── user_interface.py         # Interactive terminal CLI menu interface
│   └── gui_app.py                # Desktop GUI application built using Python Tkinter
│
├── results/                      # Output directory for saved plots, reports & models
│   ├── saved_models/             # Serialized best model (.pkl) & scaler (.pkl)
│   ├── visualizations/           # 11 PNG chart artifacts
│   ├── analysis_summary.txt      # Text summary of EDA statistics
│   └── model_comparison_report.txt # Evaluation comparison report
│
├── main.py                       # Master orchestrator script
├── requirements.txt              # Core project dependencies
└── README.md                     # Academic project documentation
```

---

## 🛠️ Data Cleaning & Preprocessing

1. **Missing Value Imputation**: Median imputation is used for numerical features to preserve column variance without being skewed by extreme outliers.
2. **Duplicate Removal**: Scans for exact duplicate rows and purges them.
3. **Range Validation**: Enforces numerical constraints (CGPA in [0, 10], scores in [0, 100], non-negative backlogs/projects).
4. **Data Leakage Prevention**: `StandardScaler` is fitted **strictly on the training dataset (`X_train`)** and then applied to transform both `X_train` and `X_test`.

---

## 🤖 Machine Learning Algorithms & Model Comparison

5 Scikit-learn classification algorithms are trained on an 80/20 stratified split:

1. **Logistic Regression** (Linear baseline model with logit link function)
2. **Decision Tree Classifier** (Tree-based recursive binary splitting)
3. **Random Forest Classifier** (Ensemble bagging of decision trees)
4. **K-Nearest Neighbors (KNN)** (Distance-based instance classification)
5. **Support Vector Machine (SVM)** (Hyperplane classification with RBF kernel)

### Model Comparison Table (Sample Output)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9042** | **0.9171** | **0.9691** | **0.9424** | **0.9474** |
| **SVM** | 0.9000 | 0.9087 | 0.9742 | 0.9403 | 0.9390 |
| **Random Forest** | 0.8917 | 0.9038 | 0.9691 | 0.9353 | 0.9089 |
| **KNN** | 0.8667 | 0.8894 | 0.9536 | 0.9204 | 0.8597 |
| **Decision Tree** | 0.8333 | 0.8850 | 0.9124 | 0.8985 | 0.7339 |

### Best Model Selection Rationale
The model with the highest **F1-Score** is selected automatically. F1-Score represents the harmonic mean of Precision and Recall, making it ideal for placement datasets where minimizing both False Positives (misleading weak students) and False Negatives (missing vulnerable candidates) is critical.

---

## 📈 Feature Importance Analysis

Feature importances are computed dynamically from the trained model:
1. **CGPA**: Most significant academic eligibility filter.
2. **Coding Skill Score**: Primary technical evaluation driver for CSE roles.
3. **Backlogs**: Critical elimination factor during initial recruiter screening.
4. **Aptitude Score**: Key determinant for clearing Round-1 online assessment tests.
5. **Communication Skill Score**: Essential for technical & HR interview performance.

---

## 💡 Recommendation System Logic

The recommendation engine evaluates student scores against established benchmarks:
* `Coding Skill Score < 70` → Recommends daily DSA & problem-solving practice on LeetCode/HackerRank.
* `CGPA < 7.5` → Advises academic focus to clear top-tier company eligibility cutoffs.
* `Backlogs > 0` → Urges immediate clearing of active backlogs before placement season.
* `Communication Score < 70` → Recommends participation in mock interviews and group discussions.
* `Projects < 3` → Suggests building end-to-end full-stack or ML applications.

---

## 🚀 Installation & How to Run

### 1. Prerequisites
Ensure Python 3.10+ is installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Complete ML Pipeline & Terminal CLI Interface
```bash
python main.py
```

### 4. Run Tkinter Graphical User Interface (GUI)
```bash
python main.py --mode gui
```

### 5. Run ML Training Pipeline Only (Non-interactive mode)
```bash
python main.py --mode pipeline_only
```

---

## 🖥️ Example Console Output

```text
==================================================
        STUDENT PLACEMENT ANALYZER RESULT         
==================================================

Student Information:
  - CGPA                    : 8.2
  - 10th Percentage         : 82.0%
  - 12th Percentage         : 79.0%
  - Backlogs                : 0
  - Coding Skill Score      : 75.0/100
  - Communication Skill Score: 72.0/100
  - Internship Experience   : Yes
  - Projects                : 4
  - Certifications          : 3
  - Aptitude Score          : 81.0/100
  - Attendance              : 88.0%

--------------------------------------------------
                 PREDICTION RESULT                
--------------------------------------------------
Model Estimated Placement Probability: 91.5%

Prediction Outcome:
  >>> HIGH PLACEMENT CHANCE <<<

--------------------------------------------------
             IMPORTANT DRIVING FACTORS            
--------------------------------------------------
  1. CGPA
  2. Backlogs
  3. Coding Skill Score
  4. Projects
  5. Communication Skill Score

--------------------------------------------------
               IMPROVEMENT AREAS                  
--------------------------------------------------
  [+] Excellent student profile! Keep honing your advanced problem-solving skills.
==================================================
```

---

## 🎓 Academic Disclaimer & Limitations

1. **Academic Demonstration**: This project is developed solely for academic research and demonstration purposes for B.Tech CSE curriculum.
2. **Model Estimated Probability**: The reported placement probability is an estimated statistical output from the trained Scikit-learn model, **not a guaranteed real-world job offer guarantee**. Real-world placement depends on dynamic market hiring trends and company-specific interview performance.

---

## 🔮 Future Scope & Improvements

* Integration of real historical college campus placement data.
* Branch-wise and domain-specific placement prediction (e.g., Data Science, Web Dev, Cyber Security roles).
* Time-series tracking of student progress across semesters.
