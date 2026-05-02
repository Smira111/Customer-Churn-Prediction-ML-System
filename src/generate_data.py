"""
generate_data.py
Generates a realistic synthetic customer churn dataset.
Run: python src/generate_data.py
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

N = 5000  # number of customers

def generate_churn_dataset(n=N):
    regions = ["North", "South", "East", "West", "Central"]
    plan_tiers = ["Basic", "Standard", "Premium", "Enterprise"]

    customer_id = [f"CUST{str(i).zfill(5)}" for i in range(1, n+1)]
    cycle_start = pd.date_range("2023-01-01", periods=n, freq="6h").strftime("%Y-%m-%d").tolist()
    cycle_end   = [(datetime.strptime(d, "%Y-%m-%d") + timedelta(days=30)).strftime("%Y-%m-%d") for d in cycle_start]

    tenure_months         = np.random.exponential(scale=24, size=n).clip(1, 120).round(1)
    plan_tier             = np.random.choice(plan_tiers, size=n, p=[0.35, 0.30, 0.25, 0.10])
    billing_amount        = np.where(plan_tier=="Basic", np.random.normal(20, 5, n),
                            np.where(plan_tier=="Standard", np.random.normal(50, 10, n),
                            np.where(plan_tier=="Premium", np.random.normal(100, 20, n),
                                                            np.random.normal(200, 40, n)))).clip(5, 500).round(2)
    is_autopay            = np.random.choice([True, False], size=n, p=[0.60, 0.40])
    is_discounted         = np.random.choice([True, False], size=n, p=[0.30, 0.70])
    has_family_bundle     = np.random.choice([True, False], size=n, p=[0.25, 0.75])
    region                = np.random.choice(regions, size=n)
    nps_score             = np.random.normal(6, 2.5, n).clip(0, 10).round(1)
    active_days           = np.random.normal(20, 7, n).clip(0, 30).round(0)
    monthly_usage_hours   = np.random.exponential(scale=30, size=n).clip(0, 200).round(1)
    login_count           = np.random.poisson(lam=15, size=n).clip(0, 100).astype(float)
    avg_session_min       = np.random.normal(25, 10, n).clip(1, 120).round(1)
    device_count          = np.random.choice([1,2,3,4,5], size=n, p=[0.3,0.3,0.2,0.1,0.1]).astype(float)
    add_on_count          = np.random.poisson(lam=1.5, size=n).clip(0, 8).astype(float)
    support_tickets       = np.random.poisson(lam=1.2, size=n).clip(0, 15).astype(float)
    sla_breaches          = np.random.poisson(lam=0.3, size=n).clip(0, 5).astype(float)
    promotions_redeemed   = np.random.poisson(lam=1.0, size=n).clip(0, 10).astype(float)
    email_opens           = np.random.poisson(lam=5, size=n).clip(0, 30).astype(float)
    email_clicks          = (email_opens * np.random.beta(2, 5, size=n)).round(0).clip(0, email_opens)
    last_payment_days_ago = np.random.exponential(scale=10, size=n).clip(0, 60).round(0)
    last_campaign_days_ago= np.random.exponential(scale=15, size=n).clip(0, 90).round(0)

    # Churn logic — business-driven probability
    churn_prob = (
        0.05
        + 0.20 * (active_days < 10).astype(float)
        + 0.15 * (monthly_usage_hours < 5).astype(float)
        + 0.12 * (nps_score < 4).astype(float)
        + 0.10 * (support_tickets > 3).astype(float)
        + 0.10 * (~is_autopay).astype(float)
        + 0.08 * (last_payment_days_ago > 20).astype(float)
        + 0.08 * (tenure_months < 3).astype(float)
        - 0.08 * (has_family_bundle).astype(float)
        - 0.05 * (is_discounted).astype(float)
        - 0.05 * (plan_tier == "Enterprise").astype(float)
        + np.random.normal(0, 0.05, n)
    ).clip(0.01, 0.95)

    churned_next_cycle = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "cycle_start": cycle_start,
        "cycle_end": cycle_end,
        "billing_amount": billing_amount,
        "last_payment_days_ago": last_payment_days_ago,
        "plan_tier": plan_tier,
        "tenure_months": tenure_months,
        "monthly_usage_hours": monthly_usage_hours,
        "active_days": active_days,
        "login_count": login_count,
        "avg_session_min": avg_session_min,
        "device_count": device_count,
        "add_on_count": add_on_count,
        "support_tickets": support_tickets,
        "sla_breaches": sla_breaches,
        "promotions_redeemed": promotions_redeemed,
        "email_opens": email_opens,
        "email_clicks": email_clicks,
        "last_campaign_days_ago": last_campaign_days_ago,
        "nps_score": nps_score,
        "region": region,
        "is_autopay": is_autopay,
        "is_discounted": is_discounted,
        "has_family_bundle": has_family_bundle,
        "churned_next_cycle": churned_next_cycle,
    })

    import os as _os; _os.makedirs("data", exist_ok=True); df.to_csv("data/churn_frame.csv", index=False)
    print(f"✅ Dataset generated: {df.shape}")
    print(f"   Churn rate: {df['churned_next_cycle'].mean():.2%}")
    return df

if __name__ == "__main__":
    generate_churn_dataset()
