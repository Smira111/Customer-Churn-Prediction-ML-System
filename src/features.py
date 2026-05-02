"""
features.py
Business-driven feature engineering for churn prediction.
"""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the dataframe."""
    df = df.copy()
    df["engagement_rate"]    = (df["active_days"] / 30.0).clip(0, 1)
    df["usage_per_login"]    = df["monthly_usage_hours"] / (df["login_count"] + 1e-3)
    df["support_intensity"]  = df["support_tickets"] + 3 * df["sla_breaches"]
    df["email_ctr"]          = df["email_clicks"] / (df["email_opens"] + 1e-3)
    df["price_to_tenure"]    = df["billing_amount"] / (df["tenure_months"] + 1e-3)
    df["recency_score"]      = 1 / (df["last_payment_days_ago"] + 1)
    df["campaign_recency"]   = 1 / (df["last_campaign_days_ago"] + 1)
    df["add_on_density"]     = df["add_on_count"] / (df["device_count"] + 1e-3)
    df["session_efficiency"] = df["avg_session_min"] / (df["usage_per_login"] + 1e-3)
    return df


NUM_FEATURES = [
    "billing_amount", "last_payment_days_ago", "tenure_months",
    "monthly_usage_hours", "active_days", "login_count", "avg_session_min",
    "device_count", "add_on_count", "support_tickets", "sla_breaches",
    "promotions_redeemed", "email_opens", "email_clicks",
    "last_campaign_days_ago", "nps_score",
    # engineered
    "engagement_rate", "usage_per_login", "support_intensity",
    "email_ctr", "price_to_tenure", "recency_score",
    "campaign_recency", "add_on_density", "session_efficiency",
]

CAT_FEATURES = ["plan_tier", "region", "is_autopay", "is_discounted", "has_family_bundle"]
TARGET = "churned_next_cycle"
DROP_COLS = [TARGET, "cycle_start", "cycle_end", "customer_id"]
