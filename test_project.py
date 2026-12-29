"""Automated verification tests for Customer Churn Prediction artifacts and pipeline parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from preprocessing import RAW_FEATURE_COLS  # noqa: E402


def main() -> None:
    models_dir = BASE_DIR / "models"
    figures_dir = BASE_DIR / "reports" / "figures"
    data_path = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

    # 1. Verify required artifacts exist
    required_files = [
        data_path,
        models_dir / "best_churn_model.joblib",
        models_dir / "logistic_regression_pipeline.joblib",
        models_dir / "random_forest_pipeline.joblib",
        models_dir / "model_metadata.json",
        figures_dir / "churn_distribution.png",
        figures_dir / "churn_by_contract_internet.png",
        figures_dir / "numeric_distributions.png",
        figures_dir / "correlation_heatmap.png",
        figures_dir / "model_comparison.png",
        figures_dir / "roc_curves.png",
        figures_dir / "confusion_matrices.png",
        figures_dir / "feature_importance.png",
    ]
    for path in required_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"
    print(f"[PASS] All {len(required_files)} required data, model, metadata, and figure files exist.")

    # 2. Verify metadata integrity
    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    selected_key = metadata["selected_model_key"]
    assert selected_key in ("logistic_regression", "random_forest")
    for key in ("logistic_regression", "random_forest"):
        m = metadata["models"][key]
        for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            assert 0.0 <= m[metric] <= 1.0, f"Invalid {metric} for {key}: {m[metric]}"
        cm = m["confusion_matrix"]
        total_cm = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        assert total_cm == metadata["split"]["test_size"], f"CM sum mismatch for {key}"
    print(f"[PASS] Metadata verified. Selected model: {metadata['selected_model_name']}")

    # 3. Verify saved best model matches its corresponding named pipeline exactly
    best_pipe = joblib.load(models_dir / "best_churn_model.joblib")
    named_pipe = joblib.load(models_dir / f"{selected_key}_pipeline.joblib")

    df_raw = pd.read_csv(data_path)
    sample = df_raw[RAW_FEATURE_COLS].head(50)
    p_best = best_pipe.predict_proba(sample)[:, 1]
    p_named = named_pipe.predict_proba(sample)[:, 1]
    assert np.allclose(p_best, p_named), "best_churn_model does not match selected named pipeline!"
    print("[PASS] best_churn_model.joblib produces identical probabilities to selected pipeline.")

    # 4. Verify edge cases: blank TotalCharges, tenure=0, unseen category
    edge_df = pd.DataFrame(
        [
            {
                "SeniorCitizen": 0,
                "tenure": 0,
                "MonthlyCharges": 55.0,
                "TotalCharges": " ",
                "gender": "Female",
                "Partner": "No",
                "Dependents": "No",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
            },
            {
                "SeniorCitizen": 1,
                "tenure": 65,
                "MonthlyCharges": 68.0,
                "TotalCharges": np.nan,
                "gender": "Male",
                "Partner": "Yes",
                "Dependents": "Yes",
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
                "PaymentMethod": "FuturePay (unknown)",  # unseen category test
            },
        ]
    )
    edge_probs = best_pipe.predict_proba(edge_df)[:, 1]
    assert np.all(np.isfinite(edge_probs)), "Non-finite probabilities on edge cases!"
    assert np.all((edge_probs >= 0.0) & (edge_probs <= 1.0)), "Out-of-range probabilities!"
    print(f"[PASS] Edge-case inference ok: blank/NaN TotalCharges & unseen category -> probs={np.round(edge_probs, 4).tolist()}")

    # 5. Sanity-check high-risk vs loyal ordering
    high_risk = edge_df.iloc[[0]].copy()
    loyal = edge_df.iloc[[1]].copy()
    loyal["TotalCharges"] = 4420.0
    loyal["PaymentMethod"] = "Bank transfer (automatic)"
    hr_prob = float(best_pipe.predict_proba(high_risk)[0, 1])
    ly_prob = float(best_pipe.predict_proba(loyal)[0, 1])
    assert hr_prob > ly_prob, f"Expected high-risk ({hr_prob:.3f}) > loyal ({ly_prob:.3f})"
    print(f"[PASS] Risk ordering verified: high-risk={hr_prob:.4f} > loyal={ly_prob:.4f}")

    # 6. Verify blank TotalCharges rows from actual raw dataset score cleanly
    blank_rows = df_raw[df_raw["TotalCharges"].astype(str).str.strip() == ""]
    blank_probs = best_pipe.predict_proba(blank_rows[RAW_FEATURE_COLS])[:, 1]
    assert len(blank_probs) == 11 and np.all(np.isfinite(blank_probs))
    print(f"[PASS] All {len(blank_probs)} raw rows with blank TotalCharges scored cleanly.")

    print("\nALL VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
