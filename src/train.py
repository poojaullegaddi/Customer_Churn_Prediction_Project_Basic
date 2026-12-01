"""Leakage-safe model benchmarking and final model training."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score
from src.config import ARTIFACT_DIR, REPORT_DIR, RANDOM_STATE
from src.data_utils import load_data, split_data

def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=240, min_samples_leaf=2, class_weight="balanced_subsample",
            max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.06, max_depth=2,
            subsample=0.9, random_state=RANDOM_STATE
        )
    }

def choose_threshold(y_true, probabilities):
    thresholds = np.arange(0.20, 0.81, 0.01)
    scores = [(float(t), f1_score(y_true, probabilities >= t, zero_division=0)) for t in thresholds]
    # Deterministic tie-break: prefer the threshold closest to 0.5.
    return max(scores, key=lambda item: (item[1], -abs(item[0] - 0.5)))[0]

def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        rows.append({"model": name, "cv_roc_auc_mean": scores.mean(),
                     "cv_roc_auc_std": scores.std()})
        print(f"{name}: CV ROC-AUC {scores.mean():.4f} ± {scores.std():.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    final_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("model", build_models()[best_name])
    ])
    final_pipeline.fit(X_train, y_train)

    val_prob = final_pipeline.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_prob)

    # Refit on train + validation after choosing threshold; test remains untouched.
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)
    final_pipeline.fit(X_train_full, y_train_full)
    joblib.dump(final_pipeline, ARTIFACT_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "decision_threshold": float(threshold),
        "feature_names": X_train.columns.tolist(),
        "target": "churn",
        "random_state": RANDOM_STATE,
        "cv_folds": 5,
        "selection_metric": "mean cross-validation ROC-AUC",
        "threshold_metric": "validation F1-score",
        "synthetic_data": True
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Selected: {best_name}; validation-selected threshold: {threshold:.2f}")
    print("Saved fitted pipeline and metadata.")
    return final_pipeline, threshold, X_test, y_test

if __name__ == "__main__":
    main()
