"""
main.py
Entry point — runs the full Customer Churn Prediction pipeline.

Usage:
    python main.py              # full pipeline
    python main.py --skip-train # skip training (use saved model)
    streamlit run dashboard.py  # launch dashboard
"""
import sys
import os
import argparse
import time

# Add src to path
sys.path.insert(0, "src")


def banner():
    print("""
===========================================================
     Customer Churn Prediction Model -- Full Pipeline
     Built for Data Science / ML Placement Projects
===========================================================
""")


def step(num, name):
    print(f"\n{'─'*55}")
    print(f"  STEP {num}: {name}")
    print(f"{'─'*55}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Skip training, use saved model")
    parser.add_argument("--trials", type=int, default=40, help="Optuna trials (default 40)")
    args = parser.parse_args()

    banner()
    t0 = time.time()

    # Step 1 — Generate Data
    step(1, "Data Generation (Synthetic Dataset)")
    if not os.path.exists("data/churn_frame.csv"):
        from generate_data import generate_churn_dataset
        generate_churn_dataset()
    else:
        import pandas as pd
        df = pd.read_csv("data/churn_frame.csv")
        print(f"   ✅ Dataset found: {df.shape} | Churn rate: {df['churned_next_cycle'].mean():.2%}")

    # Step 2 — Train
    if not args.skip_train:
        step(2, "Model Training (Baselines + XGBoost + Calibration)")
        from train import main as train_main
        metrics = train_main()
    else:
        step(2, "Skipping training (--skip-train flag set)")
        import json
        if os.path.exists("outputs/metrics.json"):
            with open("outputs/metrics.json") as f:
                metrics = json.load(f)
            print(f"   ✅ Loaded saved metrics")
        else:
            print("   ⚠️  No saved metrics found. Run without --skip-train first.")
            metrics = {}

    # Step 3 — Summary
    step(3, "Pipeline Summary")
    print(f"""
   📦 Project: Customer Churn Prediction
   📁 Structure:
      data/           — Raw & processed data
      src/            — Source code modules
      models/         — Saved ML models
      outputs/        — Predictions & metrics
      notebooks/      — EDA notebooks
      images/         — Plots & visualizations

   🏆 Model Performance:
      LogReg  PR-AUC : {metrics.get('logit_pr_auc', 'N/A')}
      RF      PR-AUC : {metrics.get('rf_pr_auc', 'N/A')}
      XGBoost ROC-AUC: {metrics.get('xgb_roc_auc', 'N/A')}
      XGBoost PR-AUC : {metrics.get('xgb_pr_auc', 'N/A')}
      Lift@10%       : {metrics.get('lift_at_10pct', 'N/A')}x

   🚀 Next Steps:
      • Launch Dashboard : streamlit run dashboard.py
      • View Predictions : cat outputs/churn_scores.csv
      • View Metrics     : cat outputs/metrics.json

   ⏱️  Total time: {time.time()-t0:.1f}s
""")


if __name__ == "__main__":
    main()
