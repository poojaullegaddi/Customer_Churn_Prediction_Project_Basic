"""Evaluate the saved model on the untouched test partition and create reports."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.inspection import permutation_importance
from src.config import ARTIFACT_DIR, REPORT_DIR, FIGURE_DIR
from src.data_utils import load_data, split_data

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "best_model.joblib"
    metadata_path = ARTIFACT_DIR / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Model artifacts missing. Run `python -m src.train` first.")

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
    df = load_data()
    _, _, X_test, _, _, y_test = split_data(df)
    probabilities = model.predict_proba(X_test)[:, 1]
    threshold = float(metadata["decision_threshold"])
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": metadata["best_model"],
        "decision_threshold": threshold,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities))
    }
    (REPORT_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=["Stayed", "Churned"], zero_division=0)
    )

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
    plt.title("Customer Churn — Confusion Matrix")
    plt.xlabel("Predicted label"); plt.ylabel("Actual label")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160); plt.close()

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=160); plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision–Recall Curve"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "precision_recall_curve.png", dpi=160); plt.close()

    # Permutation importance is calculated on held-out test data using ROC-AUC.
    result = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42,
        scoring="roc_auc", n_jobs=1
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    top = importance.head(12).sort_values("importance_mean")
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.xlabel("Mean decrease in ROC-AUC after permutation")
    plt.title("Permutation Feature Importance (Test Set)")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=160); plt.close()

    print(json.dumps(metrics, indent=2))
    print(f"Reports saved to: {REPORT_DIR}")

if __name__ == "__main__":
    main()
