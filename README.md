# Customer Churn Prediction

An end-to-end, reproducible machine-learning project that identifies customers at risk of leaving a subscription business. It includes deterministic data generation, exploratory analysis, leakage-safe preprocessing, model benchmarking, threshold selection, evaluation reports, explainability, a command-line workflow, a Streamlit dashboard, and automated tests.

> **Data note:** The included dataset is synthetic and generated locally by this project. It is suitable for demonstrating a complete ML workflow, but results must not be represented as performance on real customer data.

## Project highlights

- 5,000 synthetic customer records with numeric and categorical features.
- Reproducible stratified train/test split.
- Preprocessing inside scikit-learn pipelines to prevent train/test leakage.
- Logistic Regression, Random Forest, and Gradient Boosting comparison.
- 5-fold stratified cross-validation using ROC-AUC.
- Decision-threshold selection on validation data, separate from the final test set.
- Final holdout metrics: ROC-AUC, PR-AUC, precision, recall, F1, accuracy, and confusion matrix.
- Permutation feature importance and model evaluation plots.
- Streamlit dashboard for exploring churn patterns and scoring customer profiles.
- Unit tests and a one-command setup/run path.

## Quick start (VS Code)

Recommended: Python 3.10 or 3.11.

### Windows PowerShell

```powershell
# 1. Extract the ZIP and open this folder in VS Code.
# 2. Create a virtual environment.
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies.
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Generate the dataset, train models, evaluate, and save artifacts.
python run_pipeline.py

# 5. Launch the dashboard.
streamlit run app.py
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

## Expected outputs

After `python run_pipeline.py` completes:

- `data/raw/customer_churn.csv` — generated dataset
- `artifacts/best_model.joblib` — fitted end-to-end pipeline
- `artifacts/metadata.json` — selected model, threshold, and feature metadata
- `reports/model_comparison.csv` — cross-validation comparison
- `reports/test_metrics.json` — holdout metrics
- `reports/classification_report.txt` — class-level report
- `reports/feature_importance.csv` — permutation importance
- `reports/figures/` — confusion matrix, ROC curve, precision-recall curve, and feature importance

The first run may take a few minutes depending on your machine.

## Run individual steps

```bash
python -m src.generate_data
python -m src.train
python -m src.evaluate
```

`run_pipeline.py` runs all three in order.

## Repository structure

```text
customer-churn-prediction/
├── app.py
├── run_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── raw/
├── artifacts/
├── reports/
│   └── figures/
├── notebooks/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── generate_data.py
│   ├── data_utils.py
│   ├── train.py
│   └── evaluate.py
└── tests/
    ├── __init__.py
    └── test_pipeline.py
```

## Methodology

1. Generate a reproducible synthetic dataset with plausible customer, service, billing, and engagement attributes.
2. Split the data into train, validation, and test partitions using stratification.
3. Fit imputers and one-hot encoders only on training folds through a `ColumnTransformer` pipeline.
4. Compare three classifiers with stratified cross-validation.
5. Select the best model using mean CV ROC-AUC.
6. Select a classification threshold using validation F1; do not use the test set for threshold tuning.
7. Evaluate once on the untouched test set.
8. Compute permutation importance on the test partition and save charts/reports.

## Important interpretation notes

- A churn probability is a model estimate, not a guarantee that a customer will leave.
- Threshold selection is a business trade-off: higher recall can catch more at-risk customers but may increase false positives.
- Permutation importance describes how much model performance changes when a feature is shuffled; it is not proof of causation.
- Since this is synthetic data, use the project to demonstrate engineering and analytical workflow, not to claim real-world business impact.

## Suggested GitHub description

End-to-end customer churn prediction using Python, Pandas, scikit-learn, cross-validation, threshold optimization, model evaluation, permutation importance, and Streamlit.
