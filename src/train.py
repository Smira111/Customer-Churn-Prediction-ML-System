"""
train.py
Train baselines (LogReg, RandomForest) + XGBoost with Optuna tuning + calibration.
Run: python src/train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import pandas as pd
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier

from features import add_features, TARGET, DROP_COLS, NUM_FEATURES, CAT_FEATURES
from pipeline import build_preprocessor


# ── Load data ──────────────────────────────────────────────────────────────────
def load_data():
    path = "data/churn_frame.csv"
    if not os.path.exists(path):
        print("🔄 Generating synthetic dataset...")
        from generate_data import generate_churn_dataset
        generate_churn_dataset()
    df = pd.read_csv(path)
    df = add_features(df)
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    return X, y, df


# ── CV metric ──────────────────────────────────────────────────────────────────
def cv_pr_auc(model, X, y, n_splits=4):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, va in tscv.split(X):
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[va])[:, 1]
        scores.append(average_precision_score(y.iloc[va], p))
    return float(np.mean(scores))


# ── Optuna objective ───────────────────────────────────────────────────────────
def make_objective(X_tr, y_tr, X_va, y_va, pre):
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    def objective(trial):
        params = dict(
            n_estimators        = trial.suggest_int("n_estimators", 200, 700),
            max_depth           = trial.suggest_int("max_depth", 3, 8),
            learning_rate       = trial.suggest_float("lr", 0.01, 0.2, log=True),
            subsample           = trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree    = trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda          = trial.suggest_float("reg_lambda", 0.0, 5.0),
            reg_alpha           = trial.suggest_float("reg_alpha", 0.0, 2.0),
            scale_pos_weight    = pos_weight,
            tree_method         = "hist",
            random_state        = 42,
            n_jobs              = -1,
            eval_metric         = "aucpr",
        )
        pipe = Pipeline([("pre", pre), ("clf", XGBClassifier(**params))])
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_va)[:, 1]
        return average_precision_score(y_va, p)
    return objective


# ── Lift@K ─────────────────────────────────────────────────────────────────────
def lift_at_k(y_true, y_prob, k=0.10):
    n = max(1, int(len(y_true) * k))
    idx = np.argsort(-y_prob)[:n]
    return float(y_true.iloc[idx].mean() / (y_true.mean() + 1e-9))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Customer Churn Prediction — Training Pipeline")
    print("=" * 60)

    X, y, df = load_data()
    print(f"\n📊 Dataset: {X.shape}  |  Churn rate: {y.mean():.2%}")

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pre = build_preprocessor()

    # ── Baselines ──────────────────────────────────────────────────────────────
    print("\n⚡ Training baselines...")
    logit = Pipeline([("pre", build_preprocessor()),
                      ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))])
    rf    = Pipeline([("pre", build_preprocessor()),
                      ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1))])

    logit.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)

    pr_logit = average_precision_score(y_va, logit.predict_proba(X_va)[:, 1])
    pr_rf    = average_precision_score(y_va, rf.predict_proba(X_va)[:, 1])
    print(f"   LogReg   PR-AUC: {pr_logit:.4f}")
    print(f"   RF       PR-AUC: {pr_rf:.4f}")

    # ── Optuna XGBoost ─────────────────────────────────────────────────────────
    print("\n🔍 Tuning XGBoost with Optuna (40 trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(make_objective(X_tr, y_tr, X_va, y_va, build_preprocessor()), n_trials=40)
    best_params = study.best_params
    best_params.update({
        "scale_pos_weight": float((y_tr == 0).sum() / (y_tr == 1).sum()),
        "tree_method": "hist", "random_state": 42, "n_jobs": -1, "eval_metric": "aucpr",
    })
    print(f"   Best PR-AUC: {study.best_value:.4f}")

    # ── Final model + calibration ──────────────────────────────────────────────
    print("\n🎯 Training final calibrated XGBoost...")
    final_pipe = Pipeline([("pre", build_preprocessor()),
                           ("clf", XGBClassifier(**best_params))])
    cal = CalibratedClassifierCV(final_pipe, method="isotonic", cv=3)
    cal.fit(X_tr, y_tr)

    proba_va = cal.predict_proba(X_va)[:, 1]
    roc  = roc_auc_score(y_va, proba_va)
    pr   = average_precision_score(y_va, proba_va)
    lift = lift_at_k(y_va.reset_index(drop=True), proba_va)

    print(f"\n📈 Final Model Evaluation:")
    print(f"   ROC-AUC : {roc:.4f}")
    print(f"   PR-AUC  : {pr:.4f}")
    print(f"   Lift@10%: {lift:.2f}x")

    # ── Save model & metrics ──────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    joblib.dump(cal, "models/churn_calibrated.joblib")
    joblib.dump(logit, "models/logit_baseline.joblib")
    joblib.dump(rf, "models/rf_baseline.joblib")

    metrics = {
        "logit_pr_auc": round(pr_logit, 4),
        "rf_pr_auc":    round(pr_rf, 4),
        "xgb_roc_auc":  round(roc, 4),
        "xgb_pr_auc":   round(pr, 4),
        "lift_at_10pct":round(lift, 2),
        "churn_rate":   round(float(y.mean()), 4),
        "n_samples":    int(len(y)),
        "best_xgb_params": best_params,
    }
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Score all customers & save ────────────────────────────────────────────
    all_proba = cal.predict_proba(X)[:, 1]
    df_out = df[["customer_id", "cycle_start", "plan_tier", "tenure_months",
                 "billing_amount", "nps_score", "support_tickets",
                 "active_days", "is_autopay", "churned_next_cycle"]].copy()
    df_out["churn_prob"]    = all_proba.round(4)
    df_out["risk_segment"]  = pd.cut(all_proba,
                                      bins=[0, 0.25, 0.50, 1.01],
                                      labels=["Low", "Medium", "High"])
    df_out["recommended_action"] = df_out.apply(_recommend_action, axis=1)
    df_out.to_csv("outputs/churn_scores.csv", index=False)

    print(f"\n✅ Done! Files saved:")
    print("   models/churn_calibrated.joblib")
    print("   outputs/metrics.json")
    print("   outputs/churn_scores.csv")
    print(f"\n   High-risk customers : {(df_out['risk_segment']=='High').sum()}")
    print(f"   Medium-risk         : {(df_out['risk_segment']=='Medium').sum()}")
    print(f"   Low-risk            : {(df_out['risk_segment']=='Low').sum()}")
    return metrics


def _recommend_action(row):
    if row["risk_segment"] == "Low":
        return "No action needed"
    if not row["is_autopay"]:
        return "Autopay incentive offer"
    if row["support_tickets"] > 3:
        return "Priority support callback"
    if row["active_days"] < 10:
        return "Re-activation campaign"
    if row["tenure_months"] < 6:
        return "Onboarding coach call"
    if row["nps_score"] < 4:
        return "NPS recovery – empathy call"
    if row["billing_amount"] > 150:
        return "Plan right-size + discount"
    return "Retention discount offer"


if __name__ == "__main__":
    main()
