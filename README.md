# Customer Churn Prediction Using Machine Learning

An end-to-end, production-structured Machine Learning project that predicts telecom customer churn using **Python**, **Scikit-learn**, **Joblib**, **Altair**, and an interactive **Streamlit** dashboard.

The entire preprocessing and feature engineering workflow is encapsulated in a shared Scikit-learn `Pipeline` (`preprocessing.py`), serialized directly into the saved Joblib models, and reused identically by both training (`train.py`) and inference (`app.py`) to eliminate training–serving skew.

---

## Project Overview

- **Business Goal:** Identify telecom customers at high risk of churning so retention teams can prioritize proactive outreach and targeted offers.
- **Dataset:** [IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`7,043` customers × `21` columns).
- **Models Compared:** Tuned **Logistic Regression** vs **Random Forest** (5-fold Stratified Cross-Validation with `GridSearchCV`, evaluated on an untouched 20% stratified test split).
- **Deployment Interface:** Multi-page interactive Streamlit dashboard featuring single-customer prediction, batch CSV scoring, model comparison analytics, and interactive EDA.

---

## Project Structure

```text
Customer-Churn-Prediction/
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   ├── best_churn_model.joblib              # Selected best Pipeline (FE + Preprocessor + Classifier)
│   ├── logistic_regression_pipeline.joblib  # Full tuned Logistic Regression Pipeline
│   ├── random_forest_pipeline.joblib        # Full tuned Random Forest Pipeline
│   └── model_metadata.json                  # Real metrics, curves, importances & dataset stats
├── notebooks/
│   └── eda_and_modeling.ipynb               # Guided EDA, feature engineering & model review notebook
├── reports/
│   └── figures/
│       ├── churn_distribution.png
│       ├── churn_by_contract_internet.png
│       ├── numeric_distributions.png
│       ├── correlation_heatmap.png
│       ├── model_comparison.png
│       ├── roc_curves.png
│       ├── confusion_matrices.png
│       └── feature_importance.png
├── preprocessing.py                         # Shared data cleaning & ChurnFeatureEngineer transformer
├── train.py                                 # End-to-end training, CV tuning, EDA plots & persistence
├── app.py                                   # Modern multi-page Streamlit prediction dashboard
├── test_project.py                          # Automated artifact, parity & edge-case tests
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Data Inspection & Preprocessing

Actual findings from `data/Telco-Customer-Churn.csv`:

| Check | Result | Handling |
|---|---|---|
| Raw shape | `7,043` rows × `21` columns | `customerID` dropped from model features |
| Exact duplicate rows | `0` | Deduplication step included in `train.py` |
| Duplicate `customerID` values | `0` | Checked and enforced |
| Blank `TotalCharges` values | `11` rows (all `tenure == 0`) | Coerced to numeric; set to `0.0` for `tenure == 0` |
| Missing values after cleaning | `0` | `SimpleImputer` still embedded in pipeline for inference safety |
| Target distribution (`Churn`) | `No`: `5,174` (`73.46%`), `Yes`: `1,869` (`26.54%`) | Stratified 80/20 split (`train=5,634`, `test=1,409`) |
| Average Monthly Charges | `$64.76` (median `$70.35`) | Standardized with `StandardScaler` |
| Average Tenure | `32.4` months (range `0–72`) | Standardized + binned into lifecycle cohorts |

### Feature Engineering (`ChurnFeatureEngineer`)

All engineered features are computed row-wise inside a stateless Scikit-learn transformer (`preprocessing.py`) fitted strictly inside the pipeline:

- `tenure_group` — lifecycle bucket (`0-12m`, `13-24m`, `25-48m`, `49-72m`, `72m+`)
- `avg_monthly_spend` — `TotalCharges / max(tenure, 1)`
- `charges_ratio` — `MonthlyCharges / avg_monthly_spend` (captures recent price jumps)
- `total_services` — count of active telecom, internet, and add-on subscriptions
- `security_support_count` — count of `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, and `TechSupport`
- `has_internet` — binary flag (`InternetService != "No"`)
- `has_streaming` — binary flag (`StreamingTV == "Yes"` or `StreamingMovies == "Yes"`)
- `is_auto_pay` — binary flag for automatic payment methods
- `is_month_to_month` — binary flag for month-to-month contracts
- `has_family` — binary flag (`Partner == "Yes"` or `Dependents == "Yes"`)
- `is_new_customer` — binary flag (`tenure <= 12`)

---

## Model Evaluation Results (Actual Held-Out Test Set)

Evaluated on `1,409` untouched test records at standard decision threshold `0.50`:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression ★ (Selected)** | **0.8020** | **0.6599** | 0.5241 | 0.5842 | **0.8418** | 0.6334 | 0.8456 ± 0.0110 |
| Random Forest | 0.7580 | 0.5293 | **0.7968** | **0.6361** | 0.8415 | **0.6450** | **0.8475 ± 0.0100** |

### Best Tuned Hyperparameters

- **Logistic Regression:** `C=0.2`, `class_weight=None` (Confusion Matrix: `TN=934, FP=101, FN=178, TP=196`)
- **Random Forest:** `n_estimators=200`, `max_depth=8`, `min_samples_leaf=4`, `min_samples_split=2`, `class_weight="balanced"` (Confusion Matrix: `TN=770, FP=265, FN=76, TP=298`)

### Selection Criterion & Business Trade-Off

- **Selected Model (`models/best_churn_model.joblib`):** **Logistic Regression** (highest held-out test ROC-AUC: `0.8418`, highest accuracy: `80.20%`, highest precision: `65.99%`, lightweight `9.8 KB` artifact, and interpretable log-odds coefficients).
- **Recall vs. Precision Trade-Off:** Because Random Forest tuned with `class_weight="balanced"`, it achieves higher **Recall (`79.68%`)**, **F1-Score (`63.61%`)**, **PR-AUC (`0.6450`)**, and **5-Fold CV ROC-AUC (`0.8475`)** at the cost of more false positives (`FP=265` vs `101`).
- Inside the Streamlit sidebar, users can switch between **Logistic Regression** and **Random Forest** and adjust the **Decision Threshold** slider to align predictions with retention campaign budgets.

---

## Key EDA & Evaluation Visuals

| Churn by Key Segments | Model Comparison |
|---|---|
| ![Churn by segments](reports/figures/churn_by_contract_internet.png) | ![Model comparison](reports/figures/model_comparison.png) |

| ROC Curves | Confusion Matrices |
|---|---|
| ![ROC curves](reports/figures/roc_curves.png) | ![Confusion matrices](reports/figures/confusion_matrices.png) |

---

## Streamlit Dashboard Features

1. **Predict Churn:** Interactive customer input form with 3 one-click sample presets (*High-Risk Profile*, *Loyal Profile*, *New Fiber Customer*), styled prediction result card, outcome probability chart vs. decision threshold, dynamic churn/retention drivers, recommended actions, engineered feature inspector, and live active-model metrics strip.
2. **Batch Scoring:** Upload any CSV matching the IBM Telco schema (or download a 25-row sample template), score all rows with the exact Joblib pipeline, view risk tier breakdown charts, filter customers, and download scored predictions CSV.
3. **Model Performance:** Side-by-side comparison table, interactive Altair bar & ROC curve charts, confusion matrix heatmaps, top 15 feature importances / coefficients, tuned hyperparameters, and full classification reports.
4. **EDA & Insights:** Dataset overview KPIs, interactive segment-level churn rate explorer, and the high-DPI matplotlib EDA visualization gallery.

---

## Running Locally

### 1. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train models and generate artifacts (optional — already pre-trained)

```bash
python train.py
```

### 4. Run automated verification tests

```bash
python test_project.py
```

### 5. Launch the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

---

## GitHub Upload Instructions

```bash
cd Customer-Churn-Prediction
git init
git add .
git commit -m "Initial commit: Customer Churn Prediction ML project and Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/Customer-Churn-Prediction.git
git push -u origin main
```

> **Tip:** Both `models/best_churn_model.joblib` (`~9.8 KB`) and `models/random_forest_pipeline.joblib` (`~4.8 MB`) are well below GitHub's 100 MB file limit, so you can push the complete project directly.

---

## Tech Stack

- **Data & Math:** Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Altair (interactive), Matplotlib (publication PNGs)
- **Web Application:** Streamlit
- **Notebook:** Jupyter (`notebooks/eda_and_modeling.ipynb`)
