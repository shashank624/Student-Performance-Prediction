# 🎓 AI/ML-Based Student Performance Prediction System

An interactive Machine Learning web application built with **Python**, **Streamlit**, and **Scikit-learn (Linear Regression)** for the **IBM SkillsBuild & BharatCares Winter PBL 2026** program.

## 👤 Student & Academic Details
- **Name:** Shashank Shukla
- **University:** Silver Oak University
- **Course:** BCA Semester 6
- **Program:** IBM SkillsBuild & BharatCares Winter PBL 2026

---

## ✨ Key Features
- **Interactive Prediction Dashboard:** Accepts student name, daily study hours, attendance percentage, previous exam marks, daily sleep hours, and assignment completion percentage.
- **Real-Time ML Prediction:** Uses a trained Scikit-learn `Pipeline` (`StandardScaler` + `LinearRegression`)—no hardcoded outputs and no paid APIs/keys required.
- **Performance Grade & Percentage:** Displays predicted marks out of 100, predicted percentage, grade badge (`A+` to `F`), and an interactive Plotly gauge chart.
- **Personalized Improvement Suggestions:** Dynamically generates actionable academic and lifestyle recommendations tailored to the student's inputs.
- **Exploratory Data Analysis (EDA):** Interactive Plotly scatter/histogram visualizations, Matplotlib correlation heatmap, summary statistics, and searchable student records table (`student_data.csv`, 1,000 synthetic records).
- **Model Evaluation & Leakage Prevention:** Strict 80/20 train-test split before fitting, with live test-set **R² Score**, **MAE**, **RMSE**, residuals histogram, and standardized feature coefficients.
- **Input Validation & Reset:** Backend validation for all inputs (including a 24-hour study + sleep sanity check) and a one-click **Reset Prediction** button.

---

## 🛠️ Technology Stack
- **Language:** Python 3.10+
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`LinearRegression`, `StandardScaler`, `Pipeline`, `train_test_split`)
- **Visualization:** Plotly, Matplotlib
- **Reporting:** ReportLab, Pillow

---

## 📁 Project Structure
```text
Student-Performance-Prediction/
├── app.py                # Main Streamlit application & ML pipeline
├── student_data.csv      # 1,000 clearly labeled synthetic student records
├── requirements.txt      # Python library dependencies
├── Project_Report.pdf    # Full academic project report with UI & output screenshots
├── README.md             # Setup, usage, and architecture guide
└── .gitignore            # Git ignore rules for clean repository submission
```

---

## ⚙️ Installation & Running Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/Student-Performance-Prediction.git
   cd Student-Performance-Prediction
   ```

2. **Create and activate a virtual environment (recommended)**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application**
   ```bash
   streamlit run app.py
   ```
   Open the local URL displayed in the terminal (typically `http://localhost:8501`) in your browser.

---

## 🧠 Machine Learning Workflow
1. **Data Loading:** Reads `student_data.csv` (1,000 records) and excludes non-predictive identifier columns (`Student_ID`, `Student_Name`).
2. **Train-Test Split:** Splits features (`X`) and target (`Final_Exam_Marks`) into 80% training (800 rows) and 20% testing (200 rows) using `random_state=42`.
3. **Leakage-Free Pipeline:** Wraps `StandardScaler` and `LinearRegression` inside `sklearn.pipeline.Pipeline` so feature scaling parameters are learned exclusively from `X_train`.
4. **Evaluation:** Computes **R² Score**, **MAE**, and **RMSE** on the held-out test set.
5. **Inference:** Validates incoming student parameters, runs `pipeline.predict(...)`, clips output to `[0, 100]`, assigns a grade, and generates tailored recommendations.
