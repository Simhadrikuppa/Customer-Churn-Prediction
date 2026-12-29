"""Premium Streamlit dashboard for Customer Churn Prediction Using Machine Learning.

Loads the serialized scikit-learn Pipeline (feature engineering + preprocessing
+ best classifier) produced by train.py to guarantee zero training-serving skew.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Import shared transformer so joblib unpickles preprocessing.ChurnFeatureEngineer reliably
from preprocessing import (  # noqa: E402,F401
    RAW_FEATURE_COLS,
    ChurnFeatureEngineer,
    clean_raw_dataframe,
)

MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

st.set_page_config(
    page_title="ChurnSense AI — Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Main canvas */
.stApp {
    background-color: #F4F6FB;
    color: #0F172A;
}

/* Tighten top padding */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}
[data-testid="stSidebar"] .stRadio > div {
    gap: 0.35rem;
}
[data-testid="stSidebar"] .stRadio label {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    transition: all 0.15s ease;
    margin-bottom: 0.15rem;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(79, 70, 229, 0.25);
    border-color: rgba(129, 140, 248, 0.5);
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.12);
}

/* Hero banner */
.hero-card {
    background: linear-gradient(125deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
    border-radius: 16px;
    padding: 1.65rem 2rem;
    color: #FFFFFF;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.hero-badge {
    display: inline-block;
    background: rgba(99, 102, 241, 0.28);
    border: 1px solid rgba(165, 180, 252, 0.45);
    color: #E0E7FF;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.96rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 780px;
    line-height: 1.5;
}

/* Clean KPI cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 0.25rem;
}

/* Section cards */
.section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}
.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.2rem 0;
}
.section-desc {
    font-size: 0.84rem;
    color: #64748B;
    margin: 0 0 0.85rem 0;
}

/* Prediction result cards */
.result-card {
    border-radius: 16px;
    padding: 1.5rem 1.65rem;
    color: #0F172A;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
}
.result-high {
    background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
    border: 1.5px solid #FCA5A5;
    border-left: 6px solid #DC2626;
}
.result-moderate {
    background: linear-gradient(135deg, #FFFBEB 0%, #FFFFFF 100%);
    border: 1.5px solid #FCD34D;
    border-left: 6px solid #D97706;
}
.result-low {
    background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
    border: 1.5px solid #6EE7B7;
    border-left: 6px solid #059669;
}
.risk-pill {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}
.pill-high { background: #FEE2E2; color: #B91C1C; }
.pill-moderate { background: #FEF3C7; color: #B45309; }
.pill-low { background: #D1FAE5; color: #047857; }

.result-headline {
    font-size: 1.55rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.02em;
}
.result-meta {
    font-size: 0.9rem;
    color: #475569;
    margin: 0;
}

/* Driver pills */
.driver-item {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.55rem 0.7rem;
    border-radius: 10px;
    margin-bottom: 0.45rem;
    font-size: 0.87rem;
    line-height: 1.4;
}
.driver-risk {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
}
.driver-safe {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
}

/* Sidebar model card */
.sidebar-brand {
    padding: 0.35rem 0 0.75rem 0;
}
.sidebar-brand-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    margin: 0;
}
.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #94A3B8 !important;
    margin: 0.15rem 0 0 0;
}
.sidebar-model-box {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    margin-top: 0.4rem;
}
.sidebar-model-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8 !important;
    font-weight: 700;
}
.sidebar-model-name {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF !important;
    margin: 0.2rem 0 0.55rem 0;
}
.sidebar-metric-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    padding: 0.18rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
.sidebar-metric-row:last-child {
    border-bottom: none;
}

/* Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #4F46E5 0%, #6366F1 100%);
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.62rem 1.25rem;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #4338CA 0%, #4F46E5 100%);
}
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

/* Compact dataframe & tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
}
.stTabs [data-baseweb="tab"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px 10px 0 0;
    padding: 0.5rem 1.05rem;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: #EEF2FF !important;
    border-color: #C7D2FE !important;
    color: #3730A3 !important;
}

/* Form container polish */
[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PRESETS = {
    "high_risk": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 98.50,
        "TotalCharges": 295.50,
    },
    "loyal": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.40,
        "TotalCharges": 4377.60,
    },
    "new_fiber": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 14,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 85.25,
        "TotalCharges": 1193.50,
    },
}


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        st.error(
            "Model metadata not found (`models/model_metadata.json`). "
            "Please run `python train.py` first."
        )
        st.stop()
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_pipelines() -> dict:
    best_path = MODELS_DIR / "best_churn_model.joblib"
    lr_path = MODELS_DIR / "logistic_regression_pipeline.joblib"
    rf_path = MODELS_DIR / "random_forest_pipeline.joblib"
    if not best_path.exists():
        st.error(
            "Trained model artifact not found (`models/best_churn_model.joblib`). "
            "Please run `python train.py` first."
        )
        st.stop()
    return {
        "best": joblib.load(best_path),
        "logistic_regression": joblib.load(lr_path),
        "random_forest": joblib.load(rf_path),
    }


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    cleaned = clean_raw_dataframe(df)
    cleaned["Churn"] = df["Churn"].astype(str).str.strip()
    cleaned["ChurnBinary"] = (cleaned["Churn"] == "Yes").astype(int)
    cleaned["tenure_group"] = pd.cut(
        cleaned["tenure"].fillna(0),
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)
    return cleaned


def render_kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
    )


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">{html.escape(badge)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def classify_risk(prob: float, threshold: float) -> tuple[str, str, str]:
    if prob >= max(0.65, threshold + 0.12):
        return "High Risk", "result-high", "pill-high"
    if prob >= threshold:
        return "Moderate-High Risk", "result-moderate", "pill-moderate"
    if prob >= max(0.30, threshold - 0.18):
        return "Moderate Risk", "result-moderate", "pill-moderate"
    return "Low Risk", "result-low", "pill-low"


def analyze_customer_drivers(row: dict) -> tuple[list[str], list[str], list[str]]:
    """Derive human-readable churn drivers, protective factors, and retention actions."""
    risks: list[str] = []
    protections: list[str] = []
    actions: list[str] = []

    if row["Contract"] == "Month-to-month":
        risks.append("Month-to-month contract carries no switching commitment.")
        actions.append("Offer a 12-month contract discount (10–15% off) or loyalty credit.")
    elif row["Contract"] == "Two year":
        protections.append("Two-year contract strongly anchors customer retention.")
    else:
        protections.append("One-year contract lowers short-term churn likelihood.")

    if row["tenure"] <= 12:
        risks.append(f"Early lifecycle customer ({int(row['tenure'])} months tenure) — highest churn window.")
        actions.append("Trigger proactive onboarding check-in and first-year usage review.")
    elif row["tenure"] >= 36:
        protections.append(f"Established tenure ({int(row['tenure'])} months) signals strong loyalty.")

    if row["PaymentMethod"] == "Electronic check":
        risks.append("Electronic check payment method correlates with significantly higher churn.")
        actions.append("Incentivize switching to automatic bank transfer or credit card billing.")
    elif "automatic" in row["PaymentMethod"].lower():
        protections.append(f"Automatic billing ({row['PaymentMethod']}) reduces payment friction.")

    if row["InternetService"] == "Fiber optic":
        risks.append("Fiber optic plans show elevated churn in the IBM Telco dataset.")
        if row["TechSupport"] == "No" or row["OnlineSecurity"] == "No":
            risks.append("Missing Online Security or Tech Support on a fiber plan increases risk.")
            actions.append("Bundle complimentary Tech Support or Online Security trial for 3 months.")
    elif row["InternetService"] == "No":
        protections.append("Voice-only customers exhibit markedly lower churn rates.")

    if row["OnlineSecurity"] == "Yes" and row["TechSupport"] == "Yes":
        protections.append("Active Online Security and Tech Support increase product stickiness.")

    if row["MonthlyCharges"] >= 80:
        risks.append(f"High monthly bill (${row['MonthlyCharges']:.2f}/mo) creates price sensitivity.")
        actions.append("Review plan right-sizing or offer targeted retention rebate.")
    elif row["MonthlyCharges"] <= 40:
        protections.append(f"Modest monthly spend (${row['MonthlyCharges']:.2f}/mo) limits price shock.")

    if row["Partner"] == "Yes" or row["Dependents"] == "Yes":
        protections.append("Household account (partner/dependents) tends to churn less often.")

    if not actions:
        actions.append("Maintain standard loyalty engagement and periodic NPS check-ins.")
    if not risks:
        risks.append("No major structural churn flags detected in this profile.")
    if not protections:
        protections.append("Limited retention anchors — consider adding value-add service bundles.")

    return risks, protections, actions


def apply_preset(preset_key: str) -> None:
    preset = PRESETS[preset_key]
    for k, v in preset.items():
        st.session_state[f"inp_{k}"] = v


def init_form_state() -> None:
    if "inp_Contract" not in st.session_state:
        apply_preset("new_fiber")


def render_sidebar(metadata: dict) -> tuple[str, str, float]:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">📊 ChurnSense AI</p>
                <p class="sidebar-brand-sub">Telecom Retention Intelligence</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Predict Churn",
                "Batch Scoring",
                "Model Performance",
                "EDA & Insights",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        selected_key = metadata["selected_model_key"]
        model_choice_label = st.selectbox(
            "Active Inference Model",
            options=["Best Model (Auto)", "Logistic Regression", "Random Forest"],
            index=0,
            help="Defaults to the best-performing model selected during training.",
        )
        if model_choice_label == "Best Model (Auto)":
            active_key = selected_key
        elif model_choice_label == "Logistic Regression":
            active_key = "logistic_regression"
        else:
            active_key = "random_forest"

        threshold = st.slider(
            "Churn Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Probability cutoff above which a customer is classified as Churn = Yes.",
        )

        active_metrics = metadata["models"][active_key]
        st.markdown(
            f"""
            <div class="sidebar-model-box">
                <div class="sidebar-model-label">Active Pipeline</div>
                <div class="sidebar-model-name">{html.escape(active_metrics['name'])}{' ★' if active_key == selected_key else ''}</div>
                <div class="sidebar-metric-row"><span>ROC-AUC</span><strong>{active_metrics['roc_auc']:.4f}</strong></div>
                <div class="sidebar-metric-row"><span>F1-Score</span><strong>{active_metrics['f1_score']:.4f}</strong></div>
                <div class="sidebar-metric-row"><span>Recall</span><strong>{active_metrics['recall']:.4f}</strong></div>
                <div class="sidebar-metric-row"><span>Accuracy</span><strong>{active_metrics['accuracy']:.4f}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ds = metadata["dataset_summary"]
        st.markdown(
            f"<p style='font-size:0.74rem; color:#94A3B8; margin-top:1rem; line-height:1.45;'>"
            f"IBM Telco Dataset • {ds['total_rows_clean']:,} customers<br>"
            f"Baseline Churn Rate: <strong>{ds['churn_rate_pct']:.2f}%</strong><br>"
            f"Serialized via Joblib • Zero Skew"
            f"</p>",
            unsafe_allow_html=True,
        )

    return page, active_key, threshold


def render_predict_page(metadata: dict, pipelines: dict, active_key: str, threshold: float) -> None:
    init_form_state()
    active_metrics = metadata["models"][active_key]
    pipeline = pipelines[active_key]
    opts = metadata["category_options"]

    render_hero(
        "Real-Time Inference • Shared Joblib Pipeline",
        "Customer Churn Prediction",
        "Enter customer account, service, and billing details to estimate churn probability, inspect key risk drivers, and generate retention recommendations.",
    )

    # Quick profile preset bar
    pcol0, pcol1, pcol2, pcol3 = st.columns([1.4, 1, 1, 1])
    with pcol0:
        st.markdown(
            "<div style='padding-top:0.42rem; font-size:0.86rem; font-weight:700; color:#475569;'>"
            "Try a sample customer profile:"
            "</div>",
            unsafe_allow_html=True,
        )
    with pcol1:
        if st.button("High-Risk Profile", width="stretch"):
            apply_preset("high_risk")
            st.rerun()
    with pcol2:
        if st.button("Loyal Profile", width="stretch"):
            apply_preset("loyal")
            st.rerun()
    with pcol3:
        if st.button("New Fiber Customer", width="stretch"):
            apply_preset("new_fiber")
            st.rerun()

    left_col, right_col = st.columns([1.28, 1.0], gap="large")

    with left_col:
        with st.form("churn_prediction_form"):
            st.markdown(
                "<div class='section-title'>1. Demographics & Account</div>"
                "<div class='section-desc'>Core customer profile, contract terms, and payment setup.</div>",
                unsafe_allow_html=True,
            )
            d1, d2, d3 = st.columns(3)
            with d1:
                gender = st.selectbox("Gender", opts["gender"], key="inp_gender")
                senior = st.selectbox(
                    "Senior Citizen",
                    options=[0, 1],
                    format_func=lambda v: "Yes" if v == 1 else "No",
                    key="inp_SeniorCitizen",
                )
                tenure = st.slider("Tenure (months)", 0, 72, key="inp_tenure")
            with d2:
                partner = st.selectbox("Partner", opts["Partner"], key="inp_Partner")
                dependents = st.selectbox("Dependents", opts["Dependents"], key="inp_Dependents")
                contract = st.selectbox("Contract Type", opts["Contract"], key="inp_Contract")
            with d3:
                paperless = st.selectbox("Paperless Billing", opts["PaperlessBilling"], key="inp_PaperlessBilling")
                payment_method = st.selectbox("Payment Method", opts["PaymentMethod"], key="inp_PaymentMethod")

            st.markdown("---")
            st.markdown(
                "<div class='section-title'>2. Telecom & Internet Services</div>"
                "<div class='section-desc'>Active subscriptions (dependent add-ons auto-adjust if Phone or Internet is No).</div>",
                unsafe_allow_html=True,
            )
            s1, s2, s3 = st.columns(3)
            with s1:
                phone_service = st.selectbox("Phone Service", opts["PhoneService"], key="inp_PhoneService")
                multiple_lines = st.selectbox("Multiple Lines", opts["MultipleLines"], key="inp_MultipleLines")
                internet_service = st.selectbox("Internet Service", opts["InternetService"], key="inp_InternetService")
            with s2:
                online_security = st.selectbox("Online Security", opts["OnlineSecurity"], key="inp_OnlineSecurity")
                online_backup = st.selectbox("Online Backup", opts["OnlineBackup"], key="inp_OnlineBackup")
                device_protection = st.selectbox("Device Protection", opts["DeviceProtection"], key="inp_DeviceProtection")
            with s3:
                tech_support = st.selectbox("Tech Support", opts["TechSupport"], key="inp_TechSupport")
                streaming_tv = st.selectbox("Streaming TV", opts["StreamingTV"], key="inp_StreamingTV")
                streaming_movies = st.selectbox("Streaming Movies", opts["StreamingMovies"], key="inp_StreamingMovies")

            st.markdown("---")
            st.markdown(
                "<div class='section-title'>3. Billing & Charges</div>"
                "<div class='section-desc'>Current monthly recurring fee and cumulative spend to date.</div>",
                unsafe_allow_html=True,
            )
            b1, b2, b3 = st.columns([1, 1, 1])
            with b1:
                monthly_charges = st.number_input(
                    "Monthly Charges ($)",
                    min_value=15.0,
                    max_value=150.0,
                    step=0.5,
                    key="inp_MonthlyCharges",
                )
            with b2:
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=10000.0,
                    step=10.0,
                    key="inp_TotalCharges",
                )
            with b3:
                auto_total = st.checkbox(
                    "Estimate Total = Tenure × Monthly",
                    value=False,
                    help="Useful when entering a new scenario without an exact historical total.",
                )

            submitted = st.form_submit_button(
                "Predict Customer Churn",
                type="primary",
                width="stretch",
            )

        # Normalize dependent service fields to match IBM Telco schema
        adjusted_notes = []
        if phone_service == "No" and multiple_lines != "No phone service":
            multiple_lines = "No phone service"
            adjusted_notes.append("Multiple Lines normalized to `No phone service` because Phone Service is `No`.")
        if internet_service == "No":
            internet_changed = False
            if online_security != "No internet service":
                online_security, internet_changed = "No internet service", True
            if online_backup != "No internet service":
                online_backup, internet_changed = "No internet service", True
            if device_protection != "No internet service":
                device_protection, internet_changed = "No internet service", True
            if tech_support != "No internet service":
                tech_support, internet_changed = "No internet service", True
            if streaming_tv != "No internet service":
                streaming_tv, internet_changed = "No internet service", True
            if streaming_movies != "No internet service":
                streaming_movies, internet_changed = "No internet service", True
            if internet_changed:
                adjusted_notes.append("Internet add-ons normalized to `No internet service` because Internet Service is `No`.")

        effective_total = round(float(tenure * monthly_charges), 2) if auto_total else float(total_charges)

        customer_record = {
            "SeniorCitizen": int(senior),
            "tenure": int(tenure),
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": effective_total,
            "gender": gender,
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
        }

        if adjusted_notes and submitted:
            st.info(" • ".join(adjusted_notes))

    # Execute prediction live (updates smoothly on submit or preset change)
    input_df = pd.DataFrame([customer_record])[RAW_FEATURE_COLS]
    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
    retain_prob = 1.0 - churn_prob
    predicted_churn = churn_prob >= threshold
    predicted_label = "Churn: Yes" if predicted_churn else "Churn: No (Retain)"
    risk_tier, card_cls, pill_cls = classify_risk(churn_prob, threshold)

    with right_col:
        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <span class="risk-pill {pill_cls}">{html.escape(risk_tier)}</span>
                <div class="result-headline">{html.escape(predicted_label)}</div>
                <p class="result-meta">
                    Evaluated by <strong>{html.escape(active_metrics['name'])}</strong> at decision threshold
                    <strong>{threshold:.2f}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability KPIs
        pk1, pk2 = st.columns(2)
        with pk1:
            st.markdown(
                render_kpi(
                    "Churn Probability",
                    f"{churn_prob * 100:.1f}%",
                    "Likelihood of leaving",
                ),
                unsafe_allow_html=True,
            )
        with pk2:
            st.markdown(
                render_kpi(
                    "Retention Probability",
                    f"{retain_prob * 100:.1f}%",
                    "Likelihood of staying",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        # Interactive probability bar vs threshold
        prob_df = pd.DataFrame(
            [
                {"Outcome": "Churn (Yes)", "Probability": round(churn_prob * 100, 2)},
                {"Outcome": "Retain (No)", "Probability": round(retain_prob * 100, 2)},
            ]
        )
        bar_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=8, height=34)
            .encode(
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
                y=alt.Y("Outcome:N", title=None, sort=["Churn (Yes)", "Retain (No)"]),
                color=alt.Color(
                    "Outcome:N",
                    scale=alt.Scale(
                        domain=["Churn (Yes)", "Retain (No)"],
                        range=["#DC2626", "#059669"],
                    ),
                    legend=None,
                ),
                tooltip=["Outcome:N", alt.Tooltip("Probability:Q", format=".2f")],
            )
        )
        threshold_rule = (
            alt.Chart(pd.DataFrame({"t": [threshold * 100]}))
            .mark_rule(color="#0F172A", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="t:Q", tooltip=[alt.Tooltip("t:Q", title="Decision Threshold (%)", format=".0f")])
        )
        prob_visual = (bar_chart + threshold_rule).properties(
            height=130,
            title=f"Outcome Probabilities vs {threshold*100:.0f}% Cutoff",
        )
        with st.container(border=True):
            st.altair_chart(prob_visual, width="stretch")

        # Dynamic drivers & retention actions
        risks, protections, actions = analyze_customer_drivers(customer_record)
        with st.container(border=True):
            st.markdown("<div class='section-title'>Key Risk & Retention Drivers</div>", unsafe_allow_html=True)
            for item in risks[:3]:
                st.markdown(f"<div class='driver-item driver-risk'>⚠️ {html.escape(item)}</div>", unsafe_allow_html=True)
            for item in protections[:3]:
                st.markdown(f"<div class='driver-item driver-safe'>✅ {html.escape(item)}</div>", unsafe_allow_html=True)

            st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Recommended Retention Actions</div>", unsafe_allow_html=True)
            for act in actions[:3]:
                st.markdown(f"- {act}")

        with st.expander("Inspect Engineered Features Passed to Model"):
            eng_df = pipeline.named_steps["feature_engineer"].transform(input_df)
            eng_display = pd.DataFrame(
                {
                    "Feature": eng_df.columns.tolist(),
                    "Value": [str(v) for v in eng_df.iloc[0].tolist()],
                }
            )
            st.dataframe(eng_display, width="stretch", hide_index=True)

    # Compact Model Evaluation Metrics Strip on main prediction page
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"#### Active Model Evaluation Metrics — {active_metrics['name']} "
        f"<span style='font-size:0.82rem; font-weight:500; color:#64748B;'>"
        f"(Held-out test set: {metadata['split']['test_size']:,} customers, threshold = 0.50)"
        f"</span>",
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(render_kpi("Accuracy", f"{active_metrics['accuracy']*100:.2f}%", "Overall correctness"), unsafe_allow_html=True)
    with m2:
        st.markdown(render_kpi("Precision", f"{active_metrics['precision']*100:.2f}%", "Flagged churn accuracy"), unsafe_allow_html=True)
    with m3:
        st.markdown(render_kpi("Recall", f"{active_metrics['recall']*100:.2f}%", "Actual churn captured"), unsafe_allow_html=True)
    with m4:
        st.markdown(render_kpi("F1-Score", f"{active_metrics['f1_score']*100:.2f}%", "Precision/Recall balance"), unsafe_allow_html=True)
    with m5:
        st.markdown(render_kpi("ROC-AUC", f"{active_metrics['roc_auc']:.4f}", f"5-Fold CV: {active_metrics['cv_roc_auc_mean']:.4f}"), unsafe_allow_html=True)


def render_batch_page(metadata: dict, pipelines: dict, active_key: str, threshold: float) -> None:
    pipeline = pipelines[active_key]
    active_metrics = metadata["models"][active_key]

    render_hero(
        "Bulk Scoring • Exportable Risk Report",
        "Batch Customer Churn Scoring",
        "Upload a CSV file matching the IBM Telco schema to score hundreds or thousands of customers simultaneously using the exact serialized training pipeline.",
    )

    sample_df = load_dataset()
    c_up, c_tpl = st.columns([2.2, 1.0], gap="medium")
    with c_up:
        uploaded = st.file_uploader(
            "Upload customer CSV file",
            type=["csv"],
            help="Required feature columns match the IBM Telco Customer Churn dataset (customerID optional; Churn column ignored if present).",
        )
    with c_tpl:
        st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
        if sample_df is not None:
            sample_csv = sample_df[["customerID"] + RAW_FEATURE_COLS].head(25).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Sample CSV (25 rows)",
                data=sample_csv,
                file_name="sample_telco_customers.csv",
                mime="text/csv",
                width="stretch",
            )

    if uploaded is None:
        st.info(
            "Upload a CSV file above, or click **Download Sample CSV (25 rows)** and re-upload it to test bulk scoring."
        )
        return

    try:
        df_in = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    missing_cols = [c for c in RAW_FEATURE_COLS if c not in df_in.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
        return

    probs = pipeline.predict_proba(df_in[RAW_FEATURE_COLS])[:, 1]
    preds = (probs >= threshold).astype(int)

    scored = df_in.copy()
    scored["Churn_Probability"] = np.round(probs, 4)
    scored["Churn_Probability_Pct"] = np.round(probs * 100, 2)
    scored["Predicted_Churn"] = np.where(preds == 1, "Yes", "No")
    scored["Risk_Tier"] = [
        classify_risk(float(p), threshold)[0] for p in probs
    ]

    total = len(scored)
    flagged = int(preds.sum())
    avg_prob = float(probs.mean() * 100)
    high_risk = int((scored["Risk_Tier"] == "High Risk").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi("Customers Scored", f"{total:,}", f"Model: {active_metrics['name']}"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi("Predicted Churners", f"{flagged:,}", f"{flagged/max(total,1)*100:.1f}% of cohort"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi("High-Risk Segment", f"{high_risk:,}", "Immediate outreach priority"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi("Avg Churn Probability", f"{avg_prob:.1f}%", f"Cutoff: {threshold*100:.0f}%"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns([1.2, 1.0], gap="medium")
    with ch1:
        with st.container(border=True):
            hist = (
                alt.Chart(scored)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#4F46E5")
                .encode(
                    x=alt.X("Churn_Probability_Pct:Q", bin=alt.Bin(maxbins=20), title="Churn Probability (%)"),
                    y=alt.Y("count():Q", title="Customers"),
                    tooltip=[alt.Tooltip("count():Q", title="Customers")],
                )
                .properties(height=260, title="Distribution of Predicted Churn Probabilities")
            )
            st.altair_chart(hist, width="stretch")
    with ch2:
        with st.container(border=True):
            tier_counts = (
                scored["Risk_Tier"]
                .value_counts()
                .rename_axis("Risk_Tier")
                .reset_index(name="Count")
            )
            tier_chart = (
                alt.Chart(tier_counts)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    y=alt.Y("Risk_Tier:N", sort=["High Risk", "Moderate-High Risk", "Moderate Risk", "Low Risk"], title=None),
                    x=alt.X("Count:Q", title="Customers"),
                    color=alt.Color(
                        "Risk_Tier:N",
                        scale=alt.Scale(
                            domain=["High Risk", "Moderate-High Risk", "Moderate Risk", "Low Risk"],
                            range=["#DC2626", "#F97316", "#D97706", "#059669"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Risk_Tier:N", "Count:Q"],
                )
                .properties(height=260, title="Customers by Risk Tier")
            )
            st.altair_chart(tier_chart, width="stretch")

    filter_tier = st.multiselect(
        "Filter displayed customers by Risk Tier",
        options=["High Risk", "Moderate-High Risk", "Moderate Risk", "Low Risk"],
        default=["High Risk", "Moderate-High Risk", "Moderate Risk", "Low Risk"],
    )
    display_cols = (["customerID"] if "customerID" in scored.columns else []) + [
        "Contract",
        "InternetService",
        "tenure",
        "MonthlyCharges",
        "Churn_Probability_Pct",
        "Predicted_Churn",
        "Risk_Tier",
    ]
    filtered = scored.loc[scored["Risk_Tier"].isin(filter_tier)].sort_values(
        "Churn_Probability", ascending=False
    )
    st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

    out_csv = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored Predictions CSV",
        data=out_csv,
        file_name="churn_predictions_scored.csv",
        mime="text/csv",
        type="primary",
    )


def render_model_performance_page(metadata: dict) -> None:
    render_hero(
        "Evaluation & Diagnostics • 5-Fold Stratified CV + Holdout Test",
        "Model Performance & Comparison",
        "Objective comparison between tuned Logistic Regression and Random Forest classifiers evaluated on the untouched 20% stratified test split.",
    )

    lr = metadata["models"]["logistic_regression"]
    rf = metadata["models"]["random_forest"]
    selected_key = metadata["selected_model_key"]
    winner = metadata["models"][selected_key]

    st.success(
        f"**Selected Best Model: {winner['name']}** — "
        f"ROC-AUC: `{winner['roc_auc']:.4f}` | "
        f"5-Fold CV ROC-AUC: `{winner['cv_roc_auc_mean']:.4f} ± {winner['cv_roc_auc_std']:.4f}` | "
        f"F1-Score: `{winner['f1_score']:.4f}` | "
        f"Recall: `{winner['recall']:.4f}` | "
        f"Accuracy: `{winner['accuracy']:.4f}`. "
        f"({metadata['selection_criterion']})"
    )
    st.info(
        "**Business Trade-Off Note:** Logistic Regression achieved the highest held-out test ROC-AUC "
        f"(`{lr['roc_auc']:.4f}`), Accuracy (`{lr['accuracy']*100:.2f}%`), and Precision (`{lr['precision']*100:.2f}%`). "
        "Random Forest (tuned with balanced class weights) achieved higher Recall "
        f"(`{rf['recall']*100:.2f}%`), F1-Score (`{rf['f1_score']*100:.2f}%`), and 5-Fold CV ROC-AUC (`{rf['cv_roc_auc_mean']:.4f}`). "
        "Use the sidebar **Active Inference Model** selector and **Decision Threshold** slider to match your retention campaign budget."
    )

    # Comparison table
    comp_rows = []
    for key in ["logistic_regression", "random_forest"]:
        m = metadata["models"][key]
        comp_rows.append(
            {
                "Model": m["name"] + (" ★" if key == selected_key else ""),
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "CV ROC-AUC (Mean)": m["cv_roc_auc_mean"],
                "CV Std": m["cv_roc_auc_std"],
            }
        )
    st.dataframe(
        pd.DataFrame(comp_rows).style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
                "CV ROC-AUC (Mean)": "{:.4f}",
                "CV Std": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Metrics & ROC Curves", "Confusion Matrices", "Feature Importance", "Hyperparameters & Reports"]
    )

    with tab1:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            metric_data = []
            for key, m in [("logistic_regression", lr), ("random_forest", rf)]:
                for mk, ml in [
                    ("accuracy", "Accuracy"),
                    ("precision", "Precision"),
                    ("recall", "Recall"),
                    ("f1_score", "F1-Score"),
                    ("roc_auc", "ROC-AUC"),
                ]:
                    metric_data.append({"Model": m["name"], "Metric": ml, "Score": m[mk]})
            m_df = pd.DataFrame(metric_data)
            comp_chart = (
                alt.Chart(m_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", sort=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], title=None),
                    xOffset="Model:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=["Logistic Regression", "Random Forest"],
                            range=["#4F46E5", "#0D9488"],
                        ),
                    ),
                    tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=340, title="Side-by-Side Test Set Metrics")
            )
            with st.container(border=True):
                st.altair_chart(comp_chart, width="stretch")

        with col_b:
            roc_rows = []
            for m in [lr, rf]:
                label = f"{m['name']} (AUC {m['roc_auc']:.4f})"
                for pt in m["roc_curve"]:
                    roc_rows.append({"Model": label, "FPR": pt["x"], "TPR": pt["y"]})
            roc_df = pd.DataFrame(roc_rows)
            roc_line = (
                alt.Chart(roc_df)
                .mark_line(strokeWidth=2.6)
                .encode(
                    x=alt.X("FPR:Q", title="False Positive Rate"),
                    y=alt.Y("TPR:Q", title="True Positive Rate"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(range=["#4F46E5", "#0D9488"]),
                    ),
                    tooltip=["Model:N", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
                )
            )
            diag = (
                alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                .mark_line(strokeDash=[5, 5], color="#94A3B8", strokeWidth=1.5)
                .encode(x="x:Q", y="y:Q")
            )
            with st.container(border=True):
                st.altair_chart(
                    (roc_line + diag).properties(height=340, title="Interactive ROC Curves"),
                    width="stretch",
                )

    with tab2:
        c1, c2 = st.columns(2, gap="medium")
        for col, key in zip([c1, c2], ["logistic_regression", "random_forest"]):
            m = metadata["models"][key]
            cm = m["confusion_matrix"]
            cm_df = pd.DataFrame(
                [
                    {"Actual": "Actual: No", "Predicted": "Pred: No", "Count": cm["tn"], "Tag": "TN"},
                    {"Actual": "Actual: No", "Predicted": "Pred: Yes", "Count": cm["fp"], "Tag": "FP"},
                    {"Actual": "Actual: Yes", "Predicted": "Pred: No", "Count": cm["fn"], "Tag": "FN"},
                    {"Actual": "Actual: Yes", "Predicted": "Pred: Yes", "Count": cm["tp"], "Tag": "TP"},
                ]
            )
            scheme = "blues" if key == "logistic_regression" else "greens"
            heat = (
                alt.Chart(cm_df)
                .mark_rect(cornerRadius=6)
                .encode(
                    x=alt.X("Predicted:N", title=None),
                    y=alt.Y("Actual:N", title=None),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme=scheme), legend=None),
                    tooltip=["Actual:N", "Predicted:N", "Tag:N", "Count:Q"],
                )
            )
            text = (
                alt.Chart(cm_df)
                .mark_text(fontSize=18, fontWeight="bold")
                .encode(
                    x="Predicted:N",
                    y="Actual:N",
                    text="Count:Q",
                    color=alt.condition(alt.datum.Count > 500, alt.value("white"), alt.value("#0F172A")),
                )
            )
            suffix = " ★ Selected" if key == selected_key else ""
            with col:
                with st.container(border=True):
                    st.altair_chart(
                        (heat + text).properties(height=300, title=f"{m['name']}{suffix}"),
                        width="stretch",
                    )
                    st.caption(f"TN: {cm['tn']:,} • FP: {cm['fp']:,} • FN: {cm['fn']:,} • TP: {cm['tp']:,}")

    with tab3:
        fi = metadata["feature_importance"]
        fc1, fc2 = st.columns(2, gap="medium")
        with fc1:
            lr_fi = pd.DataFrame(fi["logistic_regression"][:15])
            lr_fi["Direction"] = np.where(lr_fi["coefficient"] > 0, "Increases Churn", "Reduces Churn")
            lr_chart = (
                alt.Chart(lr_fi)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("coefficient:Q", title="Standardized Coefficient"),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Increases Churn", "Reduces Churn"],
                            range=["#DC2626", "#059669"],
                        ),
                    ),
                    tooltip=["feature:N", alt.Tooltip("coefficient:Q", format=".4f"), "Direction:N"],
                )
                .properties(height=420, title="Logistic Regression: Top 15 Coefficients")
            )
            with st.container(border=True):
                st.altair_chart(lr_chart, width="stretch")

        with fc2:
            rf_fi = pd.DataFrame(fi["random_forest"][:15])
            rf_chart = (
                alt.Chart(rf_fi)
                .mark_bar(cornerRadiusEnd=4, color="#0D9488")
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("importance:Q", title="Gini Importance"),
                    tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=420, title="Random Forest: Top 15 Feature Importances")
            )
            with st.container(border=True):
                st.altair_chart(rf_chart, width="stretch")

    with tab4:
        hc1, hc2 = st.columns(2, gap="medium")
        for col, key in zip([hc1, hc2], ["logistic_regression", "random_forest"]):
            m = metadata["models"][key]
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {m['name']}")
                    st.markdown("**Best CV-Tuned Hyperparameters**")
                    st.json(m["best_params"])
                    st.markdown("**Classification Report (Test Set)**")
                    rep_df = pd.DataFrame(m["classification_report"]).T
                    st.dataframe(rep_df.round(4), width="stretch")


def render_eda_page(metadata: dict) -> None:
    ds = metadata["dataset_summary"]
    df = load_dataset()

    render_hero(
        "Exploratory Data Analysis • IBM Telco Customer Churn",
        "Dataset Insights & Churn Patterns",
        "Explore customer retention patterns across contracts, internet services, payment methods, tenure stages, and billing amounts.",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(render_kpi("Total Customers", f"{ds['total_rows_clean']:,}", f"{ds['total_columns_raw']} raw columns"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi("Churn Rate", f"{ds['churn_rate_pct']:.2f}%", f"{ds['churn_count_yes']:,} churned"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi("Avg Monthly Bill", f"${ds['avg_monthly_charges']:.2f}", f"Median ${ds['median_monthly_charges']:.2f}"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi("Avg Tenure", f"{ds['avg_tenure_months']:.1f} mo", "Range: 0–72 months"), unsafe_allow_html=True)
    with k5:
        st.markdown(
            render_kpi(
                "Data Cleaning",
                f"{ds['blank_total_charges_raw']} Fixed",
                f"{ds['exact_duplicates']} duplicates found",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    if df is not None:
        with st.container(border=True):
            c_sel, c_info = st.columns([1.2, 2.5])
            with c_sel:
                segment = st.selectbox(
                    "Explore Churn Rate by Segment",
                    options=[
                        "Contract",
                        "InternetService",
                        "PaymentMethod",
                        "tenure_group",
                        "OnlineSecurity",
                        "TechSupport",
                        "PaperlessBilling",
                        "Partner",
                        "Dependents",
                        "SeniorCitizen",
                    ],
                )
            with c_info:
                st.markdown(
                    "<div style='padding-top:1.75rem; font-size:0.86rem; color:#64748B;'>"
                    "Interactive breakdown computed directly from the cleaned dataset."
                    "</div>",
                    unsafe_allow_html=True,
                )

            grp = (
                df.groupby(segment, observed=False)["ChurnBinary"]
                .agg(Customers="count", Churned="sum", ChurnRate="mean")
                .reset_index()
            )
            grp["ChurnRatePct"] = (grp["ChurnRate"] * 100).round(2)
            grp[segment] = grp[segment].astype(str)

            sort_spec = (
                ["0-12m", "13-24m", "25-48m", "49-72m"]
                if segment == "tenure_group"
                else "-x"
            )
            seg_left, seg_right = st.columns([1.4, 1.0], gap="medium")
            with seg_left:
                seg_chart = (
                    alt.Chart(grp)
                    .mark_bar(cornerRadiusEnd=6)
                    .encode(
                        y=alt.Y(f"{segment}:N", sort=sort_spec, title=None),
                        x=alt.X("ChurnRatePct:Q", title="Churn Rate (%)"),
                        color=alt.Color(
                            "ChurnRatePct:Q",
                            scale=alt.Scale(scheme="reds", domain=[0, 55]),
                            legend=None,
                        ),
                        tooltip=[
                            segment,
                            "Customers:Q",
                            "Churned:Q",
                            alt.Tooltip("ChurnRatePct:Q", title="Churn Rate (%)", format=".2f"),
                        ],
                    )
                    .properties(height=280, title=f"Churn Rate (%) by {segment}")
                )
                st.altair_chart(seg_chart, width="stretch")
            with seg_right:
                st.dataframe(
                    grp[[segment, "Customers", "Churned", "ChurnRatePct"]].rename(
                        columns={"ChurnRatePct": "Churn Rate (%)"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

    st.markdown("### Saved Publication-Quality EDA Charts")
    fig_specs = [
        ("churn_distribution.png", "Overall Churn Class Distribution"),
        ("churn_by_contract_internet.png", "Churn Rate by Key Customer Segments"),
        ("numeric_distributions.png", "Tenure, Monthly Charges & Total Charges Distributions"),
        ("correlation_heatmap.png", "Correlation Heatmap — Core & Engineered Features"),
    ]
    g1, g2 = st.columns(2, gap="medium")
    for idx, (fname, caption) in enumerate(fig_specs):
        fpath = FIGURES_DIR / fname
        target_col = g1 if idx % 2 == 0 else g2
        with target_col:
            if fpath.exists():
                with st.container(border=True):
                    st.image(str(fpath), caption=caption, width="stretch")


def main() -> None:
    metadata = load_metadata()
    pipelines = load_pipelines()
    page, active_key, threshold = render_sidebar(metadata)

    if page == "Predict Churn":
        render_predict_page(metadata, pipelines, active_key, threshold)
    elif page == "Batch Scoring":
        render_batch_page(metadata, pipelines, active_key, threshold)
    elif page == "Model Performance":
        render_model_performance_page(metadata)
    else:
        render_eda_page(metadata)


if __name__ == "__main__":
    main()
