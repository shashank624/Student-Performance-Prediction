"""
================================================================================
AI/ML-Based Student Performance Prediction System
================================================================================
Author      : Shashank Shukla
University  : Silver Oak University
Course      : BCA Semester 6
Program     : IBM SkillsBuild & BharatCares Winter PBL 2026

Description :
    A complete, end-to-end Machine Learning web application built with Streamlit
    and Scikit-learn (Linear Regression) to predict a student's final examination
    marks and percentage from academic and lifestyle habits.

Key ML Practices Demonstrated (for Viva Preparation):
    1. Strict Train-Test Split (80% training / 20% testing) before any fitting.
    2. Data Leakage Prevention using sklearn.pipeline.Pipeline (StandardScaler
       is fit ONLY on X_train, never on X_test or the full dataset).
    3. Explicit Input Validation on both UI widgets and backend Python logic.
    4. Evaluation using R² Score, MAE, and RMSE on the unseen test set.
    5. Dynamic, rule-informed personalized improvement suggestions (no hardcoded
       prediction outputs).
================================================================================
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & GLOBAL CONSTANTS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System | Shashank Shukla",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolve dataset path relative to app.py so the app works from any working directory
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_data.csv"

# Feature columns used as model inputs (Student_ID and Student_Name are excluded
# because identifiers must never be fed into predictive ML models)
FEATURE_COLUMNS: list[str] = [
    "Daily_Study_Hours",
    "Attendance_Percentage",
    "Previous_Exam_Marks",
    "Daily_Sleep_Hours",
    "Assignment_Completion_Percentage",
]
TARGET_COLUMN: str = "Final_Exam_Marks"

FEATURE_LABELS: dict[str, str] = {
    "Daily_Study_Hours": "Daily Study Hours (hrs)",
    "Attendance_Percentage": "Attendance (%)",
    "Previous_Exam_Marks": "Previous Exam Marks (%)",
    "Daily_Sleep_Hours": "Daily Sleep Hours (hrs)",
    "Assignment_Completion_Percentage": "Assignment Completion (%)",
}

# Default values used both on initial load and when clicking "Reset Prediction"
DEFAULT_INPUTS: dict[str, Any] = {
    "student_name": "",
    "daily_study_hours": 4.5,
    "attendance_pct": 80.0,
    "previous_exam_marks": 70.0,
    "daily_sleep_hours": 7.0,
    "assignment_completion_pct": 80.0,
}

# ------------------------------------------------------------------------------
# 2. CUSTOM RESPONSIVE STYLING
# ------------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Clean responsive container spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f2942 0%, #1b4d7e 55%, #2563eb 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 41, 66, 0.16);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-subtitle {
        margin: 0;
        font-size: 0.98rem;
        color: #dbeafe;
        line-height: 1.5;
    }
    .hero-badges {
        margin-top: 0.85rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* KPI / Result cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.25rem;
    }

    /* Grade pill */
    .grade-pill {
        display: inline-block;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        color: #ffffff;
        margin-top: 0.25rem;
    }

    /* Suggestion cards */
    .suggestion-item {
        background: #f8fafc;
        border-left: 4px solid #2563eb;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        color: #1e293b;
        font-size: 0.93rem;
        line-height: 1.45;
    }
    .suggestion-warn {
        border-left-color: #d97706;
        background: #fffbeb;
    }
    .suggestion-good {
        border-left-color: #059669;
        background: #ecfdf5;
    }

    /* Sidebar profile box */
    .sidebar-card {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        font-size: 0.88rem;
        color: #1e293b;
        line-height: 1.55;
    }
</style>
"""


# ------------------------------------------------------------------------------
# 3. DATA LOADING & MACHINE LEARNING PIPELINE
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load the student dataset from CSV and validate required columns.
    Cached via @st.cache_data so disk I/O runs only once per session.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{csv_path}'. "
            "Please ensure student_data.csv is in the same folder as app.py."
        )

    df = pd.read_csv(csv_path)
    required_cols = {"Student_ID", "Student_Name", *FEATURE_COLUMNS, TARGET_COLUMN}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Drop any unexpected null rows cleanly if external edits introduced them
    df = df.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN]).reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def train_and_evaluate_model(df: pd.DataFrame) -> dict[str, Any]:
    """
    Split the dataset into training (80%) and testing (20%) sets, train a
    StandardScaler + LinearRegression Pipeline strictly on the training set
    (preventing data leakage), and compute evaluation metrics on the test set.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Step 1: Split BEFORE any preprocessing or model fitting to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Step 2: Encapsulate scaling + regression inside a Pipeline.
    # Calling pipeline.fit(X_train, y_train) fits StandardScaler ONLY on X_train.
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Step 3: Evaluate on the unseen 20% test split
    raw_test_preds = pipeline.predict(X_test)
    # Final exam marks naturally lie in [0, 100]
    y_test_pred = np.clip(raw_test_preds, 0.0, 100.0)

    r2 = float(r2_score(y_test, y_test_pred))
    mae = float(mean_absolute_error(y_test, y_test_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

    # Recover unscaled (original-unit) coefficients for transparent interpretation
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    regressor: LinearRegression = pipeline.named_steps["regressor"]
    unscaled_coefs = regressor.coef_ / scaler.scale_
    unscaled_intercept = float(
        regressor.intercept_ - np.sum(unscaled_coefs * scaler.mean_)
    )

    coef_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
            "Raw_Column": FEATURE_COLUMNS,
            "Standardized_Weight": regressor.coef_,
            "Original_Unit_Slope": unscaled_coefs,
        }
    ).sort_values(by="Standardized_Weight", ascending=False)

    test_results_df = X_test.copy()
    test_results_df["Actual_Marks"] = y_test.values
    test_results_df["Predicted_Marks"] = np.round(y_test_pred, 2)
    test_results_df["Residual"] = np.round(
        test_results_df["Actual_Marks"] - test_results_df["Predicted_Marks"], 2
    )

    return {
        "pipeline": pipeline,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "intercept": unscaled_intercept,
        "coef_df": coef_df,
        "test_results_df": test_results_df,
    }


# ------------------------------------------------------------------------------
# 4. VALIDATION, GRADING & PERSONALIZED SUGGESTIONS
# ------------------------------------------------------------------------------
def validate_user_inputs(
    student_name: str,
    daily_study_hours: float,
    attendance_pct: float,
    previous_exam_marks: float,
    daily_sleep_hours: float,
    assignment_completion_pct: float,
) -> list[str]:
    """
    Validate all user inputs on the Python backend before running ML inference.
    Returns a list of human-readable validation error strings (empty if valid).
    """
    errors: list[str] = []

    cleaned_name = student_name.strip()
    if not cleaned_name:
        errors.append("Please enter the student's full name.")
    elif len(cleaned_name) < 2 or len(cleaned_name) > 60:
        errors.append("Student name must be between 2 and 60 characters.")
    elif not re.fullmatch(r"[A-Za-z][A-Za-z\s.\-']*", cleaned_name):
        errors.append(
            "Student name should start with a letter and contain only letters, spaces, dots, hyphens, or apostrophes."
        )

    numeric_rules = [
        ("Daily Study Hours", daily_study_hours, 0.0, 16.0),
        ("Attendance Percentage", attendance_pct, 0.0, 100.0),
        ("Previous Exam Marks", previous_exam_marks, 0.0, 100.0),
        ("Daily Sleep Hours", daily_sleep_hours, 0.0, 16.0),
        ("Assignment Completion Percentage", assignment_completion_pct, 0.0, 100.0),
    ]
    for label, value, low, high in numeric_rules:
        if value is None or not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
            errors.append(f"{label} must be a valid finite number.")
        elif value < low or value > high:
            errors.append(f"{label} must be between {low:g} and {high:g}.")

    # Physical 24-hour day sanity check
    if (
        isinstance(daily_study_hours, (int, float))
        and isinstance(daily_sleep_hours, (int, float))
        and (daily_study_hours + daily_sleep_hours) > 24.0
    ):
        errors.append(
            "Combined Daily Study Hours and Daily Sleep Hours cannot exceed 24 hours in a day."
        )

    return errors


def classify_performance_grade(percentage: float) -> tuple[str, str, str]:
    """
    Map predicted percentage [0-100] to (Grade, Status Label, Hex Color).
    """
    if percentage >= 90:
        return "A+", "Outstanding", "#059669"
    if percentage >= 80:
        return "A", "Excellent", "#10b981"
    if percentage >= 70:
        return "B+", "Very Good", "#2563eb"
    if percentage >= 60:
        return "B", "Good", "#3b82f6"
    if percentage >= 50:
        return "C", "Average", "#d97706"
    if percentage >= 40:
        return "D", "Pass — Needs Improvement", "#ea580c"
    return "F", "At Risk — Immediate Support Needed", "#dc2626"


def generate_personalized_suggestions(
    student_name: str,
    daily_study_hours: float,
    attendance_pct: float,
    previous_exam_marks: float,
    daily_sleep_hours: float,
    assignment_completion_pct: float,
    predicted_pct: float,
) -> list[tuple[str, str]]:
    """
    Generate tailored, actionable academic & lifestyle suggestions based on the
    student's inputs and predicted score. Each item is (severity, message),
    where severity is 'good', 'info', or 'warn'.
    """
    suggestions: list[tuple[str, str]] = []
    first_name = student_name.strip().split()[0]

    # 1. Study hours analysis
    if daily_study_hours < 2.5:
        suggestions.append(
            (
                "warn",
                f"Increase focused self-study from {daily_study_hours:.1f} hrs/day to at least "
                "3.5–4.5 hrs/day using timed Pomodoro blocks (50 min study / 10 min break).",
            )
        )
    elif daily_study_hours < 4.5:
        suggestions.append(
            (
                "info",
                f"Your {daily_study_hours:.1f} hrs/day study routine is steady. Adding 1 extra hour "
                "of active recall or past-paper practice can noticeably boost your final score.",
            )
        )
    elif daily_study_hours > 10.0:
        suggestions.append(
            (
                "warn",
                f"{daily_study_hours:.1f} hrs/day is very intense—prioritize quality revision and "
                "short breaks to prevent burnout before exams.",
            )
        )
    else:
        suggestions.append(
            (
                "good",
                f"Great study consistency ({daily_study_hours:.1f} hrs/day). Keep pairing reading "
                "with mock tests and concept summaries.",
            )
        )

    # 2. Attendance analysis
    if attendance_pct < 75.0:
        suggestions.append(
            (
                "warn",
                f"Attendance ({attendance_pct:.1f}%) is below the 75% university benchmark. "
                "Attending regular lectures will clarify core topics and avoid eligibility issues.",
            )
        )
    elif attendance_pct < 85.0:
        suggestions.append(
            (
                "info",
                f"Attendance ({attendance_pct:.1f}%) meets minimum norms—pushing past 85% helps "
                "capture faculty exam hints and lab demonstrations.",
            )
        )
    else:
        suggestions.append(
            (
                "good",
                f"Strong class attendance ({attendance_pct:.1f}%) gives you solid continuity with coursework.",
            )
        )

    # 3. Previous exam marks analysis
    if previous_exam_marks < 50.0:
        suggestions.append(
            (
                "warn",
                f"Previous exam score ({previous_exam_marks:.1f}%) shows foundational gaps. "
                "Review weak units first and seek faculty/peer doubt-clearing sessions.",
            )
        )
    elif previous_exam_marks < 75.0:
        suggestions.append(
            (
                "info",
                f"Previous exam score ({previous_exam_marks:.1f}%) provides a fair base. Analyze "
                "where marks were lost (theory vs numericals) to convert B-grade answers into A-grade.",
            )
        )
    else:
        suggestions.append(
            (
                "good",
                f"Strong prior academic momentum ({previous_exam_marks:.1f}%). Maintain weekly "
                "cumulative revision so earlier chapters stay fresh.",
            )
        )

    # 4. Sleep hygiene analysis
    if daily_sleep_hours < 6.0:
        suggestions.append(
            (
                "warn",
                f"Sleep ({daily_sleep_hours:.1f} hrs/day) is too low for optimal memory consolidation. "
                "Aim for 7–8 hours of regular sleep to improve concentration and exam recall.",
            )
        )
    elif daily_sleep_hours > 9.5:
        suggestions.append(
            (
                "info",
                f"You sleep {daily_sleep_hours:.1f} hrs/day; keeping a consistent 7–8.5 hr schedule "
                "can free up productive daytime revision hours.",
            )
        )
    else:
        suggestions.append(
            (
                "good",
                f"Healthy sleep routine ({daily_sleep_hours:.1f} hrs/day) supports focus and memory retention.",
            )
        )

    # 5. Assignment completion analysis
    if assignment_completion_pct < 70.0:
        suggestions.append(
            (
                "warn",
                f"Assignment completion ({assignment_completion_pct:.1f}%) is low. Completing lab "
                "work and internal assignments on time directly reinforces practical exam skills.",
            )
        )
    elif assignment_completion_pct < 90.0:
        suggestions.append(
            (
                "info",
                f"Assignment completion ({assignment_completion_pct:.1f}%) is good—aim for 95%+ "
                "to maximize internal assessment marks.",
            )
        )
    else:
        suggestions.append(
            (
                "good",
                f"Excellent assignment discipline ({assignment_completion_pct:.1f}%), setting {first_name} "
                "up well for internal and external evaluations.",
            )
        )

    # Overall summary note
    if predicted_pct >= 80.0:
        suggestions.append(
            (
                "good",
                f"Overall Outlook for {first_name}: On track for distinction ({predicted_pct:.1f}%). "
                "Focus on timed full-length mock papers to polish speed and presentation.",
            )
        )
    elif predicted_pct < 50.0:
        suggestions.append(
            (
                "warn",
                f"Overall Outlook for {first_name}: Projected score ({predicted_pct:.1f}%) requires "
                "a structured 4-week recovery plan prioritizing high-weightage syllabus topics.",
            )
        )

    return suggestions


# ------------------------------------------------------------------------------
# 5. SESSION STATE MANAGEMENT & RESET CALLBACK
# ------------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize widget keys and prediction state safely."""
    for key, default_val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_val
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "validation_errors" not in st.session_state:
        st.session_state["validation_errors"] = []


def reset_prediction_state() -> None:
    """Callback for the Reset Prediction button: restores defaults & clears result."""
    for key, default_val in DEFAULT_INPUTS.items():
        st.session_state[key] = default_val
    st.session_state["prediction_result"] = None
    st.session_state["validation_errors"] = []


# ------------------------------------------------------------------------------
# 6. VISUALIZATION HELPERS (PLOTLY & MATPLOTLIB)
# ------------------------------------------------------------------------------
def build_gauge_chart(predicted_pct: float, grade_color: str) -> go.Figure:
    """Create an interactive Plotly gauge chart for the predicted score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(predicted_pct, 1),
            number={"suffix": "%", "font": {"size": 36, "color": "#0f172a"}},
            title={"text": "Predicted Final Percentage", "font": {"size": 16, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": grade_color},
                "bgcolor": "#f8fafc",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 60], "color": "#fef3c7"},
                    {"range": [60, 80], "color": "#dbeafe"},
                    {"range": [80, 100], "color": "#d1fae5"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.75,
                    "value": predicted_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=25, r=25, t=50, b=15),
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
    )
    return fig


def build_student_vs_benchmark_chart(
    user_inputs: dict[str, float], df: pd.DataFrame
) -> go.Figure:
    """Compare the student's normalized metrics against dataset average & top performers."""
    top_df = df[df[TARGET_COLUMN] >= 85.0]
    metrics_map = [
        ("Study Hours (×10)", "Daily_Study_Hours", user_inputs["daily_study_hours"] * 10.0, 10.0),
        ("Attendance (%)", "Attendance_Percentage", user_inputs["attendance_pct"], 1.0),
        ("Previous Marks (%)", "Previous_Exam_Marks", user_inputs["previous_exam_marks"], 1.0),
        ("Sleep Hours (×10)", "Daily_Sleep_Hours", user_inputs["daily_sleep_hours"] * 10.0, 10.0),
        ("Assignments (%)", "Assignment_Completion_Percentage", user_inputs["assignment_completion_pct"], 1.0),
    ]

    categories = [m[0] for m in metrics_map]
    student_vals = [round(m[2], 1) for m in metrics_map]
    avg_vals = [round(float(df[m[1]].mean() * m[3]), 1) for m in metrics_map]
    top_vals = [round(float(top_df[m[1]].mean() * m[3]), 1) for m in metrics_map]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current Student", x=categories, y=student_vals, marker_color="#2563eb"))
    fig.add_trace(go.Bar(name="Dataset Average", x=categories, y=avg_vals, marker_color="#94a3b8"))
    fig.add_trace(go.Bar(name="Top Performers (≥85%)", x=categories, y=top_vals, marker_color="#10b981"))

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Student Habits vs. Dataset Benchmarks (0–100 Scale)",
            x=0.02,
            y=0.96,
            yanchor="top",
        ),
        yaxis_title="Normalized Score / Percentage",
        height=360,
        margin=dict(l=20, r=20, t=95, b=55),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
    )
    return fig


def build_matplotlib_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Create a clean Matplotlib correlation heatmap for numerical columns."""
    cols = [*FEATURE_COLUMNS, TARGET_COLUMN]
    short_names = [
        "Study Hrs",
        "Attendance",
        "Prev Marks",
        "Sleep Hrs",
        "Assignments",
        "Final Marks",
    ]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=120)
    im = ax.imshow(corr.values, cmap="YlGnBu", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(short_names, fontsize=9)
    ax.set_title("Feature Correlation Matrix (Matplotlib)", fontsize=12, fontweight="bold", pad=12)

    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = corr.values[i, j]
            text_color = "white" if val > 0.55 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8.5, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def build_matplotlib_residuals_plot(test_results_df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib residual distribution & diagnostic plot on the test set."""
    residuals = test_results_df["Residual"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=120)
    ax.hist(residuals, bins=24, color="#2563eb", alpha=0.82, edgecolor="#ffffff")
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Zero Error Line")
    ax.axvline(float(residuals.mean()), color="#059669", linestyle=":", linewidth=1.8, label=f"Mean Residual ({residuals.mean():.2f})")
    ax.set_title("Test Set Prediction Residuals Distribution (Matplotlib)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Residual (Actual Marks - Predicted Marks)")
    ax.set_ylabel("Number of Students")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------
# 7. MAIN APPLICATION UI
# ------------------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    # Load dataset and train model
    try:
        df = load_dataset(DATA_PATH)
        model_bundle = train_and_evaluate_model(df)
    except Exception as exc:
        st.error(f"Application initialization error: {exc}")
        st.stop()

    # Sidebar: Student & Academic Project Details + Quick Model Summary
    with st.sidebar:
        st.markdown("### 🎓 Project Identity")
        st.markdown(
            """
            <div class="sidebar-card">
                <strong>Student:</strong> Shashank Shukla<br>
                <strong>University:</strong> Silver Oak University<br>
                <strong>Course:</strong> BCA Semester 6<br>
                <strong>Program:</strong> IBM SkillsBuild &amp; BharatCares Winter PBL 2026<br>
                <strong>Algorithm:</strong> Linear Regression
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### 📊 Live Test-Set Metrics")
        st.metric("R² Score", f"{model_bundle['r2']:.4f}")
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("MAE", f"{model_bundle['mae']:.2f}")
        col_s2.metric("RMSE", f"{model_bundle['rmse']:.2f}")
        st.caption(
            f"Evaluated on {model_bundle['test_size']} unseen test records "
            f"({model_bundle['train_size']} training records)."
        )

        st.markdown("---")
        st.markdown("### 🏅 Grading Scale")
        st.markdown(
            """
            - **90–100%**: A+ (Outstanding)
            - **80–89.9%**: A (Excellent)
            - **70–79.9%**: B+ (Very Good)
            - **60–69.9%**: B (Good)
            - **50–59.9%**: C (Average)
            - **40–49.9%**: D (Pass)
            - **< 40%**: F (At Risk)
            """
        )

    # Top Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 AI/ML Student Performance Prediction System</h1>
            <p class="hero-subtitle">
                Predict final examination marks, percentage, grade, and personalized study recommendations
                using Scikit-learn Linear Regression trained on 1,000 student records.
            </p>
            <div class="hero-badges">
                <span class="hero-badge">👤 Shashank Shukla</span>
                <span class="hero-badge">🏛️ Silver Oak University — BCA Sem 6</span>
                <span class="hero-badge">💼 IBM SkillsBuild &amp; BharatCares Winter PBL 2026</span>
                <span class="hero-badge">🤖 Linear Regression (No Data Leakage)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Navigation Tabs
    tab_predict, tab_eda, tab_eval, tab_viva = st.tabs(
        [
            "🎯 Predict Performance",
            "📈 Dataset Analysis & Charts",
            "🧪 Model Evaluation",
            "📘 Project Overview & Viva Guide",
        ]
    )

    # ==========================================================================
    # TAB 1: PREDICTION DASHBOARD
    # ==========================================================================
    with tab_predict:
        col_form, col_result = st.columns([1.05, 1.35], gap="large")

        with col_form:
            st.subheader("📝 Student Academic & Habit Inputs")
            st.caption("Enter validated student parameters below to predict final exam performance.")

            st.text_input(
                "Student Name",
                key="student_name",
                placeholder="e.g., Shashank Shukla",
                help="Enter the student's full name (letters and spaces).",
            )

            c1, c2 = st.columns(2)
            with c1:
                st.number_input(
                    "Daily Study Hours (hrs/day)",
                    min_value=0.0,
                    max_value=16.0,
                    step=0.5,
                    format="%.1f",
                    key="daily_study_hours",
                    help="Average self-study hours per day (0.0 to 16.0).",
                )
                st.number_input(
                    "Previous Exam Marks (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    format="%.1f",
                    key="previous_exam_marks",
                    help="Marks scored in the previous examination (0 to 100).",
                )
                st.number_input(
                    "Assignment Completion (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    format="%.1f",
                    key="assignment_completion_pct",
                    help="Percentage of assignments and labs submitted (0 to 100).",
                )

            with c2:
                st.number_input(
                    "Attendance Percentage (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    format="%.1f",
                    key="attendance_pct",
                    help="Overall lecture & lab attendance percentage (0 to 100).",
                )
                st.number_input(
                    "Daily Sleep Hours (hrs/day)",
                    min_value=0.0,
                    max_value=16.0,
                    step=0.5,
                    format="%.1f",
                    key="daily_sleep_hours",
                    help="Average daily sleep duration in hours (0.0 to 16.0).",
                )

            st.markdown("")
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                predict_clicked = st.button(
                    "🚀 Predict Final Marks",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                st.button(
                    "🔄 Reset Prediction",
                    on_click=reset_prediction_state,
                    use_container_width=True,
                )

            if predict_clicked:
                errors = validate_user_inputs(
                    student_name=st.session_state["student_name"],
                    daily_study_hours=float(st.session_state["daily_study_hours"]),
                    attendance_pct=float(st.session_state["attendance_pct"]),
                    previous_exam_marks=float(st.session_state["previous_exam_marks"]),
                    daily_sleep_hours=float(st.session_state["daily_sleep_hours"]),
                    assignment_completion_pct=float(st.session_state["assignment_completion_pct"]),
                )
                if errors:
                    st.session_state["validation_errors"] = errors
                    st.session_state["prediction_result"] = None
                else:
                    st.session_state["validation_errors"] = []
                    input_df = pd.DataFrame(
                        [
                            {
                                "Daily_Study_Hours": float(st.session_state["daily_study_hours"]),
                                "Attendance_Percentage": float(st.session_state["attendance_pct"]),
                                "Previous_Exam_Marks": float(st.session_state["previous_exam_marks"]),
                                "Daily_Sleep_Hours": float(st.session_state["daily_sleep_hours"]),
                                "Assignment_Completion_Percentage": float(
                                    st.session_state["assignment_completion_pct"]
                                ),
                            }
                        ]
                    )
                    # Predict using the trained Pipeline (scales automatically via training scaler)
                    raw_pred = float(model_bundle["pipeline"].predict(input_df)[0])
                    predicted_marks = float(np.clip(raw_pred, 0.0, 100.0))
                    grade, status, color = classify_performance_grade(predicted_marks)

                    suggestions = generate_personalized_suggestions(
                        student_name=st.session_state["student_name"].strip(),
                        daily_study_hours=float(st.session_state["daily_study_hours"]),
                        attendance_pct=float(st.session_state["attendance_pct"]),
                        previous_exam_marks=float(st.session_state["previous_exam_marks"]),
                        daily_sleep_hours=float(st.session_state["daily_sleep_hours"]),
                        assignment_completion_pct=float(st.session_state["assignment_completion_pct"]),
                        predicted_pct=predicted_marks,
                    )

                    st.session_state["prediction_result"] = {
                        "student_name": st.session_state["student_name"].strip(),
                        "predicted_marks": predicted_marks,
                        "predicted_pct": predicted_marks,
                        "grade": grade,
                        "status": status,
                        "color": color,
                        "suggestions": suggestions,
                        "inputs": {
                            "daily_study_hours": float(st.session_state["daily_study_hours"]),
                            "attendance_pct": float(st.session_state["attendance_pct"]),
                            "previous_exam_marks": float(st.session_state["previous_exam_marks"]),
                            "daily_sleep_hours": float(st.session_state["daily_sleep_hours"]),
                            "assignment_completion_pct": float(
                                st.session_state["assignment_completion_pct"]
                            ),
                        },
                    }

            if st.session_state["validation_errors"]:
                for err in st.session_state["validation_errors"]:
                    st.error(err)

        with col_result:
            st.subheader("📊 Prediction Results & Recommendations")
            result = st.session_state.get("prediction_result")

            if result is None:
                st.info(
                    "Fill in the student's details on the left and click **Predict Final Marks** "
                    "to view the ML prediction, performance grade, benchmark chart, and personalized study plan."
                )
                st.markdown("#### Quick Dataset Snapshot")
                q1, q2, q3 = st.columns(3)
                q1.metric("Total Records", f"{len(df):,}")
                q2.metric("Mean Final Marks", f"{df[TARGET_COLUMN].mean():.1f}%")
                q3.metric("Model R² Score", f"{model_bundle['r2']:.4f}")
            else:
                # Summary KPI Cards
                k1, k2, k3 = st.columns(3)
                with k1:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Predicted Final Marks</div>
                            <div class="metric-value">{result['predicted_marks']:.1f} / 100</div>
                            <div class="metric-sub">Student: {result['student_name']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Predicted Percentage</div>
                            <div class="metric-value">{result['predicted_pct']:.1f}%</div>
                            <div class="metric-sub">Model MAE Margin: ±{model_bundle['mae']:.2f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k3:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Performance Grade</div>
                            <div>
                                <span class="grade-pill" style="background:{result['color']};">
                                    Grade {result['grade']}
                                </span>
                            </div>
                            <div class="metric-sub">{result['status']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.plotly_chart(
                    build_gauge_chart(result["predicted_pct"], result["color"]),
                    use_container_width=True,
                )

                st.plotly_chart(
                    build_student_vs_benchmark_chart(result["inputs"], df),
                    use_container_width=True,
                )

                st.markdown("#### 💡 Personalized Improvement Suggestions")
                for severity, msg in result["suggestions"]:
                    css_class = "suggestion-item"
                    icon = "💡"
                    if severity == "warn":
                        css_class += " suggestion-warn"
                        icon = "⚠️"
                    elif severity == "good":
                        css_class += " suggestion-good"
                        icon = "✅"
                    st.markdown(
                        f'<div class="{css_class}">{icon} {msg}</div>',
                        unsafe_allow_html=True,
                    )

    # ==========================================================================
    # TAB 2: DATASET ANALYSIS & INTERACTIVE CHARTS
    # ==========================================================================
    with tab_eda:
        st.subheader("📈 Exploratory Data Analysis (1,000 Student Records)")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Dataset Rows", f"{len(df):,}")
        d2.metric("Average Final Marks", f"{df[TARGET_COLUMN].mean():.2f}%")
        d3.metric("Highest Final Marks", f"{df[TARGET_COLUMN].max():.1f}%")
        d4.metric("Pass Rate (≥40%)", f"{(df[TARGET_COLUMN] >= 40).mean() * 100:.1f}%")

        st.markdown("---")
        eda_col1, eda_col2 = st.columns(2, gap="large")

        with eda_col1:
            selected_feature = st.selectbox(
                "Select Feature to Compare Against Final Exam Marks (Plotly)",
                options=FEATURE_COLUMNS,
                format_func=lambda col: FEATURE_LABELS[col],
            )
            scatter_fig = px.scatter(
                df,
                x=selected_feature,
                y=TARGET_COLUMN,
                color=TARGET_COLUMN,
                color_continuous_scale="Viridis",
                hover_data=["Student_ID", "Student_Name"],
                title=f"{FEATURE_LABELS[selected_feature]} vs Final Exam Marks",
                labels={
                    selected_feature: FEATURE_LABELS[selected_feature],
                    TARGET_COLUMN: "Final Exam Marks (%)",
                },
                opacity=0.75,
            )
            # Add simple numpy linear trend line so no extra statsmodels dependency is required
            x_vals = df[selected_feature].to_numpy()
            y_vals = df[TARGET_COLUMN].to_numpy()
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            scatter_fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name="Trend Line",
                    line=dict(color="#ef4444", width=2.5),
                )
            )
            scatter_fig.update_layout(
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#0f172a"),
            )
            st.plotly_chart(scatter_fig, use_container_width=True)

        with eda_col2:
            hist_fig = px.histogram(
                df,
                x=TARGET_COLUMN,
                nbins=25,
                title="Distribution of Final Exam Marks Across 1,000 Students (Plotly)",
                labels={TARGET_COLUMN: "Final Exam Marks (%)"},
                color_discrete_sequence=["#2563eb"],
            )
            hist_fig.update_layout(
                height=400,
                bargap=0.08,
                yaxis_title="Student Count",
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#0f172a"),
            )
            st.plotly_chart(hist_fig, use_container_width=True)

        st.markdown("---")
        eda_col3, eda_col4 = st.columns([1.15, 1.0], gap="large")
        with eda_col3:
            st.markdown("#### Correlation Matrix (Matplotlib)")
            corr_fig = build_matplotlib_correlation_heatmap(df)
            st.pyplot(corr_fig, use_container_width=True)
            plt.close(corr_fig)

        with eda_col4:
            st.markdown("#### Statistical Summary")
            summary_df = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].describe().T[
                ["mean", "std", "min", "50%", "max"]
            ]
            summary_df.columns = ["Mean", "Std Dev", "Min", "Median", "Max"]
            summary_df.index = [*FEATURE_LABELS.values(), "Final Exam Marks (%)"]
            st.dataframe(summary_df.round(2), use_container_width=True)

        st.markdown("#### 📋 Sample Student Records (`student_data.csv`)")
        search_query = st.text_input(
            "Filter records by Student ID or Name",
            placeholder="Type e.g. STU001 or Shukla...",
        )
        filtered_df = df
        if search_query.strip():
            q = search_query.strip().lower()
            filtered_df = df[
                df["Student_ID"].str.lower().str.contains(q)
                | df["Student_Name"].str.lower().str.contains(q)
            ]
        st.dataframe(filtered_df.head(50), use_container_width=True, height=290)

    # ==========================================================================
    # TAB 3: MODEL EVALUATION & METRICS
    # ==========================================================================
    with tab_eval:
        st.subheader("🧪 Linear Regression Model Evaluation (Unseen 20% Test Split)")
        st.markdown(
            f"The dataset of **{len(df):,}** records is split into **{model_bundle['train_size']} training** "
            f"and **{model_bundle['test_size']} testing** samples (`random_state=42`). "
            "`StandardScaler` is wrapped inside a Scikit-learn `Pipeline` and fitted **strictly on the training set** "
            "to guarantee zero data leakage."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R² Score (Accuracy)", f"{model_bundle['r2']:.4f}")
        m2.metric("Mean Absolute Error (MAE)", f"{model_bundle['mae']:.2f} marks")
        m3.metric("Root Mean Squared Error (RMSE)", f"{model_bundle['rmse']:.2f} marks")
        m4.metric("Train / Test Split", f"{model_bundle['train_size']} / {model_bundle['test_size']}")

        st.markdown("---")
        eval_c1, eval_c2 = st.columns(2, gap="large")

        with eval_c1:
            test_res = model_bundle["test_results_df"]
            actual_vs_pred = px.scatter(
                test_res,
                x="Actual_Marks",
                y="Predicted_Marks",
                color="Residual",
                color_continuous_scale="RdBu",
                title="Actual vs. Predicted Marks on Test Set (Plotly)",
                labels={
                    "Actual_Marks": "Actual Final Marks (%)",
                    "Predicted_Marks": "Predicted Final Marks (%)",
                },
                opacity=0.8,
            )
            actual_vs_pred.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="Ideal Prediction (y = x)",
                    line=dict(color="#0f172a", dash="dash", width=2),
                )
            )
            actual_vs_pred.update_layout(
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#0f172a"),
            )
            st.plotly_chart(actual_vs_pred, use_container_width=True)

        with eval_c2:
            st.markdown("#### Prediction Residuals Histogram (Matplotlib)")
            res_fig = build_matplotlib_residuals_plot(model_bundle["test_results_df"])
            st.pyplot(res_fig, use_container_width=True)
            plt.close(res_fig)

        st.markdown("---")
        st.markdown("#### ⚖️ Learned Linear Regression Coefficients")
        coef_c1, coef_c2 = st.columns([1.1, 1.0], gap="large")
        with coef_c1:
            coef_fig = px.bar(
                model_bundle["coef_df"],
                x="Standardized_Weight",
                y="Feature",
                orientation="h",
                color="Standardized_Weight",
                color_continuous_scale="Blues",
                title="Standardized Feature Importance (Impact per 1 SD Change)",
                labels={"Standardized_Weight": "Standardized Beta Coefficient", "Feature": ""},
            )
            coef_fig.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=50, b=20),
                showlegend=False,
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#0f172a"),
            )
            st.plotly_chart(coef_fig, use_container_width=True)

        with coef_c2:
            st.markdown(f"**Model Intercept (Original Scale):** `{model_bundle['intercept']:.4f}`")
            display_coef = model_bundle["coef_df"][
                ["Feature", "Standardized_Weight", "Original_Unit_Slope"]
            ].copy()
            display_coef.columns = ["Feature", "Standardized Weight", "Marks Change per +1 Unit"]
            st.dataframe(display_coef.round(4), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: PROJECT INFO & VIVA PREPARATION GUIDE
    # ==========================================================================
    with tab_viva:
        st.subheader("📘 Project Overview & Viva Quick Reference")
        v1, v2 = st.columns(2, gap="large")
        with v1:
            st.markdown(
                """
                **Student & Academic Details**
                - **Name:** Shashank Shukla
                - **University:** Silver Oak University
                - **Course:** BCA Semester 6
                - **Program:** IBM SkillsBuild & BharatCares Winter PBL 2026
                - **Project Title:** AI/ML-Based Student Performance Prediction System

                **End-to-End Machine Learning Workflow**
                1. **Data Collection:** Synthetic dataset (`student_data.csv`) with 1,000 labeled student records across 5 academic/lifestyle features.
                2. **Feature Selection:** Excluded non-predictive identifiers (`Student_ID`, `Student_Name`).
                3. **Train-Test Split:** 80% training (800 rows) and 20% testing (200 rows) with `random_state=42`.
                4. **Leakage-Free Preprocessing:** `StandardScaler` inside `sklearn.pipeline.Pipeline`, fitted only on training data.
                5. **Model Training:** Multiple Linear Regression (`sklearn.linear_model.LinearRegression`).
                6. **Evaluation:** Tested on unseen data using **R² Score**, **MAE**, and **RMSE**.
                7. **Deployment:** Interactive Streamlit dashboard with real-time validation, grading, charts, and personalized recommendations.
                """
            )
        with v2:
            st.markdown(
                """
                **Key Viva Questions & Answers**
                - **Why Linear Regression?**  
                  Final exam marks vary linearly and interpretably with study hours, attendance, prior marks, sleep, and assignments. Each coefficient directly explains how much a +1 unit improvement affects the score.
                - **How did you prevent data leakage?**  
                  By splitting the data via `train_test_split` *before* scaling, and wrapping `StandardScaler` + `LinearRegression` in a `Pipeline` so mean/variance are computed strictly on `X_train`.
                - **What do R², MAE, and RMSE mean?**  
                  - **R² Score** measures the proportion of variance in exam marks explained by our model (closer to 1.0 is better).  
                  - **MAE** is the average absolute prediction error in marks.  
                  - **RMSE** penalizes larger prediction errors more heavily via squaring before taking the square root.
                - **Are predictions hardcoded?**  
                  No—every prediction runs dynamically through the fitted Scikit-learn `Pipeline` on validated user inputs.
                """
            )


if __name__ == "__main__":
    main()
