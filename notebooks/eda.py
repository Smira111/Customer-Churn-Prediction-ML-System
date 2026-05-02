"""
notebooks/eda.py
Exploratory Data Analysis — run as a script or convert to Jupyter notebook.
Generates plots saved to images/.
"""
import sys, os
sys.path.insert(0, "../src")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

os.makedirs("../images", exist_ok=True)


def run_eda():
    path = "../data/churn_frame.csv"
    if not os.path.exists(path):
        print("Run main.py first to generate data.")
        return

    df = pd.read_csv(path)
    print("=" * 50)
    print("CUSTOMER CHURN — EDA REPORT")
    print("=" * 50)
    print(f"\nShape: {df.shape}")
    print(f"Churn Rate: {df['churned_next_cycle'].mean():.2%}")
    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nClass distribution:")
    print(df["churned_next_cycle"].value_counts())

    # ── Figure 1: Distributions ─────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    features = ["tenure_months","billing_amount","nps_score","active_days","support_tickets","monthly_usage_hours"]
    for ax, feat in zip(axes.flat, features):
        for label, grp in df.groupby("churned_next_cycle")[feat]:
            ax.hist(grp, bins=30, alpha=0.6, label=f"Churn={label}", density=True)
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Feature Distributions by Churn Status", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../images/distributions.png", dpi=120, bbox_inches="tight")
    print("✅ Saved images/distributions.png")
    plt.close()

    # ── Figure 2: Churn by category ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col in zip(axes, ["plan_tier","region","is_autopay"]):
        churn_by = df.groupby(col)["churned_next_cycle"].mean().sort_values(ascending=False)
        churn_by.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(f"Churn Rate by {col}", fontweight="bold")
        ax.set_ylabel("Churn Rate")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30)
        ax.grid(axis="y", alpha=0.3)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1%}", (p.get_x()+0.1, p.get_height()+0.005), fontsize=9)
    fig.suptitle("Churn Rate by Categorical Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../images/categorical_churn.png", dpi=120, bbox_inches="tight")
    print("✅ Saved images/categorical_churn.png")
    plt.close()

    # ── Figure 3: Correlation heatmap ────────────────────────────────────────
    import seaborn as sns
    num_cols = ["tenure_months","billing_amount","nps_score","active_days",
                "support_tickets","monthly_usage_hours","login_count","churned_next_cycle"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../images/correlation_heatmap.png", dpi=120, bbox_inches="tight")
    print("✅ Saved images/correlation_heatmap.png")
    plt.close()

    print("\n✅ EDA complete. Check images/ folder.")


if __name__ == "__main__":
    run_eda()
