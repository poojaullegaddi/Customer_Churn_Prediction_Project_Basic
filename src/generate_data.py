"""Generate a deterministic, realistic-shaped synthetic subscription churn dataset."""
import numpy as np
import pandas as pd
from src.config import DATA_PATH, RANDOM_STATE

def generate_dataset(n_samples: int = 5000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(41, 13, n_samples), 18, 85).round().astype(int)
    tenure = rng.integers(1, 73, n_samples)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[0.55, 0.27, 0.18])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n_samples, p=[0.48, 0.38, 0.14])
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        n_samples, p=[0.34, 0.28, 0.25, 0.13]
    )
    support_calls = np.clip(rng.poisson(1.2, n_samples), 0, 8)
    outages = np.clip(rng.poisson(0.7, n_samples), 0, 6)
    usage = np.clip(rng.normal(85, 25, n_samples), 5, 180).round(1)
    monthly_charges = np.clip(
        25 + (internet == "Fiber optic") * 38 + (internet == "DSL") * 18
        + rng.normal(0, 12, n_samples), 18, 125
    ).round(2)
    total_charges = (monthly_charges * tenure * rng.uniform(0.88, 1.08, n_samples)).round(2)
    satisfaction = np.clip(
        4.2 - support_calls * 0.35 - outages * 0.22 + rng.normal(0, 0.8, n_samples),
        1, 5
    ).round(1)
    late_payments = np.clip(rng.poisson(0.7, n_samples), 0, 6)
    paperless = rng.choice(["Yes", "No"], n_samples, p=[0.72, 0.28])
    autopay = rng.choice(["Yes", "No"], n_samples, p=[0.58, 0.42])
    streaming = rng.choice(["Yes", "No"], n_samples, p=[0.62, 0.38])
    tech_support = rng.choice(["Yes", "No"], n_samples, p=[0.46, 0.54])
    family_plan = rng.choice(["Yes", "No"], n_samples, p=[0.35, 0.65])
    region = rng.choice(["North", "South", "East", "West"], n_samples)
    referrals = np.clip(rng.poisson(0.8, n_samples), 0, 7)
    complaints = np.clip(rng.poisson(0.45, n_samples), 0, 5)

    # Transparent synthetic target mechanism: contract, tenure, service friction,
    # satisfaction, billing behavior, and engagement all influence churn likelihood.
    logit = (
        -1.25
        + 1.05 * (contract == "Month-to-month")
        - 0.72 * (contract == "Two year")
        - 0.025 * tenure
        + 0.28 * support_calls
        + 0.22 * outages
        - 0.62 * (satisfaction - 3)
        + 0.20 * late_payments
        + 0.45 * (payment == "Electronic check")
        + 0.30 * (autopay == "No")
        + 0.25 * (tech_support == "No")
        + 0.18 * (internet == "Fiber optic")
        - 0.16 * referrals
        + 0.18 * complaints
        + rng.normal(0, 0.45, n_samples)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_age": age,
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": payment,
        "support_tickets_90d": support_calls,
        "service_outages_90d": outages,
        "monthly_usage_hours": usage,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "satisfaction_score": satisfaction,
        "late_payments_12m": late_payments,
        "paperless_billing": paperless,
        "autopay_enabled": autopay,
        "streaming_service": streaming,
        "tech_support": tech_support,
        "family_plan": family_plan,
        "region": region,
        "referrals_12m": referrals,
        "complaints_12m": complaints,
        "churn": churn
    })

def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Created {len(df):,} rows at: {DATA_PATH}")
    print(f"Churn rate: {df['churn'].mean():.1%}")

if __name__ == "__main__":
    main()
