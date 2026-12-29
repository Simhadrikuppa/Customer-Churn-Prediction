"""Shared data cleaning and feature engineering pipeline for Telco Customer Churn.

Keeping these definitions in a dedicated importable module ensures that the
exact same preprocessing and feature engineering logic is serialized into the
Joblib pipeline during training and reused identically during inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

RAW_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURE_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

SERVICE_YES_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

SECURITY_SUPPORT_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

ENGINEERED_NUMERIC_COLS = [
    "avg_monthly_spend",
    "charges_ratio",
    "total_services",
    "security_support_count",
    "has_internet",
    "has_streaming",
    "is_auto_pay",
    "is_month_to_month",
    "has_family",
    "is_new_customer",
]

ENGINEERED_CATEGORICAL_COLS = ["tenure_group"]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
ALL_CATEGORICAL_COLS = RAW_CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS

TENURE_BINS = [-1, 12, 24, 48, 72, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49-72m", "72m+"]


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco dataset columns without touching the target column.

    - Strips whitespace from string columns.
    - Coerces numeric fields properly (turning blank TotalCharges into NaN,
      then setting TotalCharges = 0.0 when tenure == 0).
    - Keeps only known feature columns when invoked for prediction.
    """
    cleaned = df.copy()

    # Standardize string columns
    for col in cleaned.columns:
        if col in RAW_CATEGORICAL_COLS or col == "TotalCharges":
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.strip()
                .replace({"nan": np.nan, "None": np.nan, "": np.nan})
            )

    # Numeric conversions
    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Domain rule: customers with tenure == 0 have not completed a billing cycle
    if "TotalCharges" in cleaned.columns and "tenure" in cleaned.columns:
        zero_tenure_missing = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
        cleaned.loc[zero_tenure_missing, "TotalCharges"] = 0.0

    # Ensure SeniorCitizen stays within {0, 1} numeric values if present as Yes/No
    if "SeniorCitizen" in cleaned.columns and cleaned["SeniorCitizen"].isna().any():
        raw_senior = df["SeniorCitizen"].astype(str).str.strip().str.lower()
        mapped = raw_senior.map({"yes": 1, "no": 0, "1": 1, "0": 0})
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].fillna(mapped)

    return cleaned


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless sklearn transformer creating domain features for churn prediction.

    Can be safely fitted strictly on training data and serialized inside a
    scikit-learn Pipeline via joblib without risk of data leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = clean_raw_dataframe(pd.DataFrame(X))

        # Keep required raw feature columns (preserve order; create NaN if absent)
        for col in RAW_FEATURE_COLS:
            if col not in df.columns:
                df[col] = np.nan
        out = df[RAW_FEATURE_COLS].copy()

        tenure_safe = out["tenure"].fillna(0).clip(lower=0)
        monthly = out["MonthlyCharges"].fillna(0).clip(lower=0)
        # Fallback for missing TotalCharges solely when computing engineered ratios;
        # the downstream SimpleImputer still handles any remaining NaNs cleanly.
        total_for_ratio = out["TotalCharges"].fillna(tenure_safe * monthly).clip(lower=0)

        denom_tenure = np.maximum(tenure_safe, 1.0)
        avg_spend = total_for_ratio / denom_tenure
        # Avoid division by zero for edge-case inputs
        denom_avg = np.where(avg_spend > 0, avg_spend, np.maximum(monthly, 1.0))

        out["avg_monthly_spend"] = np.round(avg_spend, 4)
        out["charges_ratio"] = np.round(monthly / denom_avg, 4)

        has_internet = (out["InternetService"].fillna("No") != "No").astype(int)
        service_count = has_internet.copy()
        for col in SERVICE_YES_COLS:
            service_count = service_count + (out[col].fillna("No") == "Yes").astype(int)
        out["total_services"] = service_count

        sec_support = pd.Series(0, index=out.index, dtype=int)
        for col in SECURITY_SUPPORT_COLS:
            sec_support = sec_support + (out[col].fillna("No") == "Yes").astype(int)
        out["security_support_count"] = sec_support

        out["has_internet"] = has_internet
        out["has_streaming"] = (
            (out["StreamingTV"].fillna("No") == "Yes")
            | (out["StreamingMovies"].fillna("No") == "Yes")
        ).astype(int)
        out["is_auto_pay"] = (
            out["PaymentMethod"].fillna("").str.lower().str.contains("automatic")
        ).astype(int)
        out["is_month_to_month"] = (
            out["Contract"].fillna("") == "Month-to-month"
        ).astype(int)
        out["has_family"] = (
            (out["Partner"].fillna("No") == "Yes")
            | (out["Dependents"].fillna("No") == "Yes")
        ).astype(int)
        out["is_new_customer"] = (tenure_safe <= 12).astype(int)

        out["tenure_group"] = pd.cut(
            tenure_safe,
            bins=TENURE_BINS,
            labels=TENURE_LABELS,
        ).astype(str)

        return out[ALL_NUMERIC_COLS + ALL_CATEGORICAL_COLS]


def get_transformed_feature_names(pipeline) -> list[str]:
    """Extract readable feature names from a fitted full churn Pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        name = name.replace("num__", "").replace("cat__", "")
        clean_names.append(name)
    return clean_names
