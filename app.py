"""Interactive Streamlit dashboard for customer churn analysis and scoring."""
import json
import joblib
import pandas as pd
import streamlit as st
from src.config import DATA_PATH, ARTIFACT_DIR, REPORT_DIR

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Intelligence")
st.caption("Explore churn patterns, understand model performance, and score a customer profile.")

if not DATA_PATH.exists() or not (ARTIFACT_DIR / "best_model.joblib").exists():
    st.warning("Project data/model artifacts are not available yet. Run `python run_pipeline.py` in the terminal first.")
    st.stop()

df = pd.read_csv(DATA_PATH)
model = joblib.load(ARTIFACT_DIR / "best_model.joblib")
metadata = json.loads((ARTIFACT_DIR / "metadata.json").read_text())
metrics_path = REPORT_DIR / "test_metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(df):,}")
c2.metric("Observed churn rate", f"{df['churn'].mean():.1%}")
c3.metric("Selected model", metadata["best_model"])
c4.metric("Test ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.3f}" if metrics else "Run pipeline")

left, right = st.columns(2)
with left:
    st.subheader("Churn by contract type")
    churn_by_contract = df.groupby("contract_type", observed=False)["churn"].mean().sort_values(ascending=False)
    st.bar_chart(churn_by_contract)

with right:
    st.subheader("Monthly charges distribution")

    charge_bins = pd.cut(df["monthly_charges"], bins=10)
    charge_counts = charge_bins.value_counts().sort_index()

    # Convert interval labels into strings for Streamlit charts
    charge_counts.index = [
        f"{interval.left:.0f} - {interval.right:.0f}"
        for interval in charge_counts.index
    ]

    st.bar_chart(charge_counts)


st.subheader("Test-set model performance")
if metrics:
    metric_cols = st.columns(5)
    for col, key, label in zip(metric_cols, ["accuracy", "precision", "recall", "f1_score", "pr_auc"],
                               ["Accuracy", "Precision", "Recall", "F1-score", "PR-AUC"]):
        col.metric(label, f"{metrics[key]:.3f}")
else:
    st.info("Run the training pipeline to generate evaluation metrics.")

st.divider()
st.subheader("Score an example customer")
st.write("Adjust the customer profile and estimate the probability of churn.")
with st.form("customer_form"):
    a, b, c = st.columns(3)
    with a:
        age = st.slider("Customer age", 18, 85, 38)
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Credit card", "Bank transfer", "Mailed check"])
        monthly = st.slider("Monthly charges", 18.0, 125.0, 75.0)
        usage = st.slider("Monthly usage (hours)", 5.0, 180.0, 85.0)
    with b:
        support = st.slider("Support tickets (last 90 days)", 0, 8, 1)
        outages = st.slider("Service outages (last 90 days)", 0, 6, 1)
        satisfaction = st.slider("Satisfaction score", 1.0, 5.0, 3.5, 0.1)
        late = st.slider("Late payments (last 12 months)", 0, 6, 1)
        complaints = st.slider("Complaints (last 12 months)", 0, 5, 0)
        referrals = st.slider("Referrals (last 12 months)", 0, 7, 1)
        total = monthly * tenure
    with c:
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        autopay = st.selectbox("Auto-pay enabled", ["Yes", "No"])
        streaming = st.selectbox("Streaming service", ["Yes", "No"])
        tech = st.selectbox("Tech support", ["Yes", "No"])
        family = st.selectbox("Family plan", ["Yes", "No"])
        region = st.selectbox("Region", ["North", "South", "East", "West"])
    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "customer_age": age, "tenure_months": tenure, "contract_type": contract,
        "internet_service": internet, "payment_method": payment,
        "support_tickets_90d": support, "service_outages_90d": outages,
        "monthly_usage_hours": usage, "monthly_charges": monthly,
        "total_charges": total, "satisfaction_score": satisfaction,
        "late_payments_12m": late, "paperless_billing": paperless,
        "autopay_enabled": autopay, "streaming_service": streaming,
        "tech_support": tech, "family_plan": family, "region": region,
        "referrals_12m": referrals, "complaints_12m": complaints
    }])
    probability = float(model.predict_proba(customer)[0, 1])
    threshold = float(metadata["decision_threshold"])
    result = "Higher risk" if probability >= threshold else "Lower risk"
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    st.success(f"Model classification: {result} (decision threshold: {threshold:.2f})")
    st.caption("This is a synthetic demonstration model. Prediction is an estimate, not a guarantee.")
