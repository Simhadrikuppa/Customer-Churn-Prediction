"""End-to-end training, evaluation, EDA figure generation, and persistence script
for Customer Churn Prediction Using Machine Learning.

Usage:
    python train.py
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import (
    ALL_CATEGORICAL_COLS,
    ALL_NUMERIC_COLS,
    RAW_FEATURE_COLS,
    ChurnFeatureEngineer,
    clean_raw_dataframe,
    get_transformed_feature_names,
)

matplotlib.use("Agg")

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20

PALETTE = {
    "navy": "#0F172A",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "slate": "#64748B",
    "light_bg": "#F8FAFC",
}


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_or_download_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        print(f"Downloading dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def inspect_and_prepare_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Inspect quality, remove duplicates, isolate features/target, and summarize."""
    exact_duplicates = int(df_raw.duplicated().sum())
    id_duplicates = (
        int(df_raw["customerID"].duplicated().sum()) if "customerID" in df_raw.columns else 0
    )
    blank_total_charges = int(
        (df_raw["TotalCharges"].astype(str).str.strip() == "").sum()
    )

    df = df_raw.drop_duplicates().copy()
    if "customerID" in df.columns:
        df = df.drop_duplicates(subset=["customerID"])

    target_raw = df["Churn"].astype(str).str.strip()
    valid_mask = target_raw.isin(["Yes", "No"])
    df = df.loc[valid_mask].copy()
    y = (target_raw.loc[valid_mask] == "Yes").astype(int)

    X = df[RAW_FEATURE_COLS].copy()
    X_cleaned_preview = clean_raw_dataframe(X)

    missing_after_clean = int(X_cleaned_preview.isna().sum().sum())

    summary = {
        "total_rows_raw": int(df_raw.shape[0]),
        "total_rows_clean": int(df.shape[0]),
        "total_columns_raw": int(df_raw.shape[1]),
        "num_raw_features": len(RAW_FEATURE_COLS),
        "num_engineered_features": len(ALL_NUMERIC_COLS) + len(ALL_CATEGORICAL_COLS) - len(RAW_FEATURE_COLS),
        "exact_duplicates": exact_duplicates,
        "customer_id_duplicates": id_duplicates,
        "blank_total_charges_raw": blank_total_charges,
        "missing_values_after_cleaning": missing_after_clean,
        "churn_count_yes": int(y.sum()),
        "churn_count_no": int((y == 0).sum()),
        "churn_rate_pct": round(float(y.mean() * 100), 2),
        "avg_monthly_charges": round(float(X_cleaned_preview["MonthlyCharges"].mean()), 2),
        "avg_tenure_months": round(float(X_cleaned_preview["tenure"].mean()), 2),
        "avg_total_charges": round(float(X_cleaned_preview["TotalCharges"].mean()), 2),
        "median_monthly_charges": round(float(X_cleaned_preview["MonthlyCharges"].median()), 2),
    }

    print("\n--- Data Quality Summary ---")
    print(f"Exact duplicates removed:      {exact_duplicates}")
    print(f"CustomerID duplicates removed: {id_duplicates}")
    print(f"Blank TotalCharges (raw):      {blank_total_charges} (set to 0.0 for tenure == 0)")
    print(f"Missing values after cleaning: {missing_after_clean}")
    print(
        f"Churn distribution:            No={summary['churn_count_no']:,} "
        f"({100 - summary['churn_rate_pct']:.2f}%), "
        f"Yes={summary['churn_count_yes']:,} ({summary['churn_rate_pct']:.2f}%)"
    )

    return X, y, summary


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_COLS),
            ("cat", categorical_pipeline, ALL_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def build_full_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.family": "DejaVu Sans",
        }
    )


def style_clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_eda_figures(df_raw: pd.DataFrame) -> dict:
    """Create publication-quality EDA plots and return aggregated summary tables."""
    configure_plot_style()
    df = clean_raw_dataframe(df_raw.copy())
    df["Churn"] = df_raw["Churn"].astype(str).str.strip()
    df["ChurnBinary"] = (df["Churn"] == "Yes").astype(int)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    # 1. Churn distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    colors = [PALETTE["emerald"], PALETTE["crimson"]]
    bars = ax.bar(["Retained (No)", "Churned (Yes)"], counts.values, color=colors, width=0.52)
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 110,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax.set_ylim(0, counts.max() * 1.24)
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Churn Distribution (IBM Telco Dataset)")
    ax.grid(axis="x", visible=False)
    style_clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Churn rate by Contract, Internet Service, Payment Method, Tenure Group
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    segments = [
        ("Contract", "Churn Rate by Contract Type", axes[0, 0]),
        ("InternetService", "Churn Rate by Internet Service", axes[0, 1]),
        ("PaymentMethod", "Churn Rate by Payment Method", axes[1, 0]),
        ("tenure_group", "Churn Rate by Tenure Group", axes[1, 1]),
    ]
    segment_stats = {}
    for col, title, ax in segments:
        grp = (
            df.groupby(col, observed=False)["ChurnBinary"]
            .agg(["count", "mean"])
            .reset_index()
        )
        grp["churn_rate_pct"] = (grp["mean"] * 100).round(2)
        if col == "tenure_group":
            order = ["0-12m", "13-24m", "25-48m", "49-72m"]
            grp[col] = pd.Categorical(grp[col], categories=order, ordered=True)
            grp = grp.sort_values(col)
        else:
            grp = grp.sort_values("churn_rate_pct", ascending=False)

        segment_stats[col] = [
            {
                "category": str(row[col]),
                "customers": int(row["count"]),
                "churn_rate_pct": float(row["churn_rate_pct"]),
            }
            for _, row in grp.iterrows()
        ]

        bar_colors = [
            PALETTE["crimson"] if r >= 35 else PALETTE["amber"] if r >= 20 else PALETTE["teal"]
            for r in grp["churn_rate_pct"]
        ]
        bars = ax.barh(grp[col].astype(str), grp["churn_rate_pct"], color=bar_colors, height=0.58)
        for bar, r in zip(bars, grp["churn_rate_pct"]):
            ax.text(r + 1.0, bar.get_y() + bar.get_height() / 2, f"{r:.1f}%", va="center", fontweight="bold", fontsize=9.5)
        ax.set_xlim(0, max(grp["churn_rate_pct"].max() * 1.25, 50))
        ax.set_xlabel("Churn Rate (%)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
        style_clean_axes(ax)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "churn_by_contract_internet.png", dpi=150)
    plt.close(fig)

    # 3. Numeric feature distributions by Churn (smooth KDE curves via SciPy)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, col, xlabel in zip(
        axes,
        ["tenure", "MonthlyCharges", "TotalCharges"],
        ["Tenure (Months)", "Monthly Charges ($)", "Total Charges ($)"],
    ):
        all_vals = df[col].dropna().to_numpy()
        x_grid = np.linspace(all_vals.min(), all_vals.max(), 250)
        for label, color, name in [
            ("No", PALETTE["emerald"], "Retained"),
            ("Yes", PALETTE["crimson"], "Churned"),
        ]:
            vals = df.loc[df["Churn"] == label, col].dropna().to_numpy()
            kde = gaussian_kde(vals)
            y_kde = kde(x_grid)
            ax.plot(x_grid, y_kde, color=color, linewidth=2.1, label=name)
            ax.fill_between(x_grid, y_kde, color=color, alpha=0.22)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(f"{xlabel.split(' (')[0]} by Churn")
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
        style_clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap (numeric + engineered signals)
    fe = ChurnFeatureEngineer()
    eng = fe.fit_transform(df[RAW_FEATURE_COLS])
    corr_df = eng[
        [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "avg_monthly_spend",
            "charges_ratio",
            "total_services",
            "security_support_count",
            "is_month_to_month",
            "is_auto_pay",
            "has_internet",
        ]
    ].copy()
    corr_df["Churn"] = df["ChurnBinary"].values
    corr = corr_df.corr(numeric_only=True)
    corr_vals = corr.to_numpy().copy()
    mask = np.triu(np.ones_like(corr_vals, dtype=bool))
    masked_corr = np.ma.masked_where(mask, corr_vals)

    fig, ax = plt.subplots(figsize=(10.2, 8.0))
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad(color="white")
    im = ax.imshow(masked_corr, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
    labels = list(corr.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if not mask[i, j]:
                val = corr_vals[i, j]
                txt_color = "white" if abs(val) >= 0.45 else PALETTE["navy"]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.78)
    cbar.set_label("Pearson Correlation")
    ax.set_title("Correlation Heatmap: Core & Engineered Features vs Churn")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return segment_stats


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> list[dict]:
    """Subsample ROC/PR curve arrays cleanly for compact JSON storage & interactive charts."""
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [
        {"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)}
        for i in idx
    ]


def evaluate_model(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_auc_mean: float,
    cv_auc_std: float,
    best_params: dict,
) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)

    metrics = {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "cv_roc_auc_mean": round(float(cv_auc_mean), 4),
        "cv_roc_auc_std": round(float(cv_auc_std), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Retained (No)", "Churned (Yes)"],
            output_dict=True,
        ),
        "roc_curve": downsample_curve(fpr, tpr),
        "pr_curve": downsample_curve(pr_recall, pr_precision),
        "best_params": {k.replace("classifier__", ""): v for k, v in best_params.items()},
    }

    print(f"\n=== {name} (Test Set, threshold=0.50) ===")
    print(f"Best Params: {metrics['best_params']}")
    print(f"5-Fold CV ROC-AUC: {metrics['cv_roc_auc_mean']:.4f} +/- {metrics['cv_roc_auc_std']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    return metrics


def extract_feature_importance(lr_pipeline: Pipeline, rf_pipeline: Pipeline) -> dict:
    """Return top Logistic Regression coefficients and Random Forest importances."""
    lr_names = get_transformed_feature_names(lr_pipeline)
    lr_coefs = lr_pipeline.named_steps["classifier"].coef_[0]
    lr_df = pd.DataFrame(
        {"feature": lr_names, "coefficient": lr_coefs, "abs_coef": np.abs(lr_coefs)}
    ).sort_values("abs_coef", ascending=False)

    rf_names = get_transformed_feature_names(rf_pipeline)
    rf_imp = rf_pipeline.named_steps["classifier"].feature_importances_
    rf_df = pd.DataFrame(
        {"feature": rf_names, "importance": rf_imp}
    ).sort_values("importance", ascending=False)

    return {
        "logistic_regression": [
            {
                "feature": row["feature"],
                "coefficient": round(float(row["coefficient"]), 4),
                "abs_coef": round(float(row["abs_coef"]), 4),
            }
            for _, row in lr_df.head(20).iterrows()
        ],
        "random_forest": [
            {
                "feature": row["feature"],
                "importance": round(float(row["importance"]), 4),
            }
            for _, row in rf_df.head(20).iterrows()
        ],
    }


def generate_evaluation_figures(
    results: dict[str, dict],
    importances: dict,
    selected_model_key: str,
) -> None:
    configure_plot_style()

    # 1. Model comparison bar chart
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    lr_vals = [results["logistic_regression"][k] for k in metric_keys]
    rf_vals = [results["random_forest"][k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5))
    b1 = ax.bar(x - width / 2, lr_vals, width, label="Logistic Regression", color=PALETTE["indigo"])
    b2 = ax.bar(x + width / 2, rf_vals, width, label="Random Forest", color=PALETTE["teal"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Held-Out Test Set)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=True, loc="upper right", facecolor="white", edgecolor="#CBD5E1")
    style_clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for key, color in [
        ("logistic_regression", PALETTE["indigo"]),
        ("random_forest", PALETTE["teal"]),
    ]:
        res = results[key]
        fpr = [p["x"] for p in res["roc_curve"]]
        tpr = [p["y"] for p in res["roc_curve"]]
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.4,
            label=f"{res['name']} (AUC = {res['roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["slate"], linewidth=1.3, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Logistic Regression vs Random Forest")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    style_clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrices side by side
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for ax, key in zip(axes, ["logistic_regression", "random_forest"]):
        res = results[key]
        cm_d = res["confusion_matrix"]
        cm_arr = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        cmap_name = "Blues" if key == "logistic_regression" else "Greens"
        ax.imshow(cm_arr, cmap=cmap_name, vmin=0, vmax=cm_arr.max() * 1.15)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No", "Pred: Yes"], fontsize=10.5)
        ax.set_yticklabels(["Actual: No", "Actual: Yes"], fontsize=10.5)
        ax.grid(False)
        labels_quad = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm_arr[i, j]
                txt_color = "white" if val > cm_arr.max() * 0.55 else PALETTE["navy"]
                ax.text(
                    j,
                    i,
                    f"{val:,}\n({labels_quad[i][j]})",
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color=txt_color,
                )
        suffix = " ★ Selected" if key == selected_model_key else ""
        ax.set_title(f"{res['name']}{suffix}", pad=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 4. Feature importance / coefficient chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    lr_top = pd.DataFrame(importances["logistic_regression"][:15]).iloc[::-1]
    lr_colors = [PALETTE["crimson"] if v > 0 else PALETTE["emerald"] for v in lr_top["coefficient"]]
    axes[0].barh(lr_top["feature"], lr_top["coefficient"], color=lr_colors)
    axes[0].axvline(0, color=PALETTE["navy"], linewidth=0.9)
    axes[0].set_title("Logistic Regression: Top 15 Coefficients\n(Red = Increases Churn, Green = Reduces Churn)")
    axes[0].set_xlabel("Standardized Log-Odds Coefficient")
    axes[0].grid(axis="y", visible=False)
    style_clean_axes(axes[0])

    rf_top = pd.DataFrame(importances["random_forest"][:15]).iloc[::-1]
    axes[1].barh(rf_top["feature"], rf_top["importance"], color=PALETTE["teal"])
    axes[1].set_title("Random Forest: Top 15 Feature Importances\n(Mean Decrease in Gini Impurity)")
    axes[1].set_xlabel("Importance")
    axes[1].grid(axis="y", visible=False)
    style_clean_axes(axes[1])

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_directories()
    df_raw = load_or_download_dataset()
    X, y, dataset_summary = inspect_and_prepare_data(df_raw)

    print("\nGenerating EDA visualizations...")
    segment_stats = generate_eda_figures(df_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\nTrain/Test Split: train={len(X_train):,}, test={len(X_test):,} (stratified)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic Regression with GridSearchCV
    print("\nTraining Logistic Regression (5-fold Stratified CV)...")
    lr_pipeline = build_full_pipeline(
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    )
    lr_param_grid = {
        "classifier__C": [0.05, 0.2, 0.5, 1.0, 2.0, 5.0],
        "classifier__class_weight": [None, "balanced"],
    }
    lr_search = GridSearchCV(
        lr_pipeline,
        lr_param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)
    lr_best = lr_search.best_estimator_
    lr_cv_idx = lr_search.best_index_
    lr_cv_mean = lr_search.cv_results_["mean_test_score"][lr_cv_idx]
    lr_cv_std = lr_search.cv_results_["std_test_score"][lr_cv_idx]

    # 2. Random Forest with GridSearchCV
    print("Training Random Forest (5-fold Stratified CV)...")
    rf_pipeline = build_full_pipeline(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    )
    rf_param_grid = {
        "classifier__n_estimators": [200, 350],
        "classifier__max_depth": [8, 12, None],
        "classifier__min_samples_split": [2, 10],
        "classifier__min_samples_leaf": [1, 4],
        "classifier__class_weight": [None, "balanced"],
    }
    rf_search = GridSearchCV(
        rf_pipeline,
        rf_param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_cv_idx = rf_search.best_index_
    rf_cv_mean = rf_search.cv_results_["mean_test_score"][rf_cv_idx]
    rf_cv_std = rf_search.cv_results_["std_test_score"][rf_cv_idx]

    # Evaluate both models on the untouched hold-out test set
    lr_metrics = evaluate_model(
        "Logistic Regression",
        lr_best,
        X_test,
        y_test,
        lr_cv_mean,
        lr_cv_std,
        lr_search.best_params_,
    )
    rf_metrics = evaluate_model(
        "Random Forest",
        rf_best,
        X_test,
        y_test,
        rf_cv_mean,
        rf_cv_std,
        rf_search.best_params_,
    )

    results = {
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
    }

    # Select best model primarily by Test ROC-AUC (tie-breaker: CV ROC-AUC, then F1)
    best_key = max(
        results.keys(),
        key=lambda k: (
            results[k]["roc_auc"],
            results[k]["cv_roc_auc_mean"],
            results[k]["f1_score"],
        ),
    )
    best_pipeline = lr_best if best_key == "logistic_regression" else rf_best
    best_model_name = results[best_key]["name"]

    print(
        f"\n>>> Selected Best Model: {best_model_name} "
        f"(ROC-AUC={results[best_key]['roc_auc']:.4f}, "
        f"CV ROC-AUC={results[best_key]['cv_roc_auc_mean']:.4f}, "
        f"F1={results[best_key]['f1_score']:.4f})"
    )

    # Extract feature importances and generate evaluation plots
    importances = extract_feature_importance(lr_best, rf_best)
    generate_evaluation_figures(results, importances, best_key)

    # Persist complete preprocessing + classifier pipelines using Joblib
    joblib.dump(lr_best, MODELS_DIR / "logistic_regression_pipeline.joblib")
    joblib.dump(rf_best, MODELS_DIR / "random_forest_pipeline.joblib")
    joblib.dump(best_pipeline, MODELS_DIR / "best_churn_model.joblib")

    # Build dropdown options from actual dataset categories for UI parity
    cleaned_full = clean_raw_dataframe(X)
    category_options = {
        col: sorted(cleaned_full[col].dropna().astype(str).unique().tolist())
        for col in [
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
    }

    metadata = {
        "project_name": "Customer Churn Prediction Using Machine Learning",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": DATASET_URL,
        "dataset_summary": dataset_summary,
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "test_ratio": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "selected_model_key": best_key,
        "selected_model_name": best_model_name,
        "selection_criterion": "Highest held-out test ROC-AUC (tie-breaker: 5-fold CV ROC-AUC, F1-score)",
        "models": results,
        "feature_importance": importances,
        "segment_stats": segment_stats,
        "category_options": category_options,
        "raw_feature_cols": RAW_FEATURE_COLS,
    }

    metadata_path = MODELS_DIR / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved artifacts:")
    for path in [
        MODELS_DIR / "best_churn_model.joblib",
        MODELS_DIR / "logistic_regression_pipeline.joblib",
        MODELS_DIR / "random_forest_pipeline.joblib",
        metadata_path,
    ]:
        print(f"  - {path.relative_to(BASE_DIR)} ({path.stat().st_size:,} bytes)")
    print(f"Saved {len(list(FIGURES_DIR.glob('*.png')))} visualizations in reports/figures/")


if __name__ == "__main__":
    main()
