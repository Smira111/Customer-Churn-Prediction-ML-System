# 📉 Customer Churn Prediction Model

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-orange.svg)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Industry-grade ML system** that predicts which customers are likely to churn in the next billing cycle, explains key drivers, and surfaces retention actions through a dynamic Streamlit dashboard.

---

## 🎯 What is Customer Churn?

Customer churn occurs when a customer stops using a company's product or service. For subscription businesses (Telco, SaaS, OTT, FinTech), even a 5% reduction in churn can meaningfully lift revenue and profitability.

**Why does this matter?**
- Retaining a customer costs 5–25x less than acquiring a new one
- Churn prediction enables targeted, cost-effective retention actions
- Directly impacts Customer Lifetime Value (LTV) and CAC efficiency

---

## 🏗️ Architecture

```
Customer Data (Synthetic/CSV)
       ↓
Data Ingestion & Schema Enforcement
       ↓
EDA & Leakage Guardrails
       ↓
Feature Engineering
  • engagement_rate   • support_intensity
  • usage_per_login   • price_to_tenure
  • email_ctr         • recency_score
       ↓
ColumnTransformer (Imputation + Scaling + OHE)
       ↓
Model Training
  • Logistic Regression (baseline)
  • Random Forest       (baseline)
  • XGBoost + Optuna    (champion)
  • Isotonic Calibration
       ↓
Evaluation (PR-AUC · ROC-AUC · Lift@K)
       ↓
Batch Scoring → churn_scores.csv
       ↓
Streamlit Dashboard → Retention Actions
```

---

## 📁 Folder Structure

```
Customer-Churn-Prediction/
│
├── data/                    # Raw & processed datasets
│   └── churn_frame.csv      # Generated synthetic data (5,000 customers)
│
├── src/                     # Source modules
│   ├── generate_data.py     # Synthetic data generator
│   ├── features.py          # Feature engineering
│   ├── pipeline.py          # ColumnTransformer preprocessor
│   └── train.py             # Training pipeline (baselines + XGBoost + Optuna)
│
├── models/                  # Saved model artifacts
│   ├── churn_calibrated.joblib
│   ├── logit_baseline.joblib
│   └── rf_baseline.joblib
│
├── outputs/                 # Predictions & metrics
│   ├── churn_scores.csv     # All customers scored
│   └── metrics.json         # Model performance metrics
│
├── notebooks/               # Jupyter notebooks for EDA
├── images/                  # Screenshots & plots
│
├── dashboard.py             # Streamlit dashboard (main UI)
├── main.py                  # CLI entry point — full pipeline
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Option A — Full Pipeline (CLI)
```bash
python main.py
```
This will:
1. Generate a 5,000-customer synthetic dataset
2. Engineer features
3. Train Logistic Regression, Random Forest baselines
4. Tune XGBoost with Optuna (40 trials)
5. Calibrate the final model
6. Score all customers and save outputs

### Option B — Streamlit Dashboard
```bash
streamlit run dashboard.py
```
Then open `http://localhost:8501` in your browser.

> The dashboard has a **Run Full Pipeline** button — no CLI needed!

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPIs, risk distribution, model comparison |
| 🔥 At-Risk Customers | Filterable watchlist with retention actions |
| 📊 EDA & Insights | Feature distributions, correlations, segment analysis |
| 🤖 Model Performance | Metrics, feature importance, ROI estimates |
| 🔮 Live Predictor | Enter customer data → instant churn probability |
| 📖 Interview Prep | Q&A, architecture, day-wise proof strategy |

---

## 🤖 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| Data | pandas, numpy |
| ML | scikit-learn, XGBoost |
| Tuning | Optuna |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Persistence | joblib |

---

## 📈 Model Performance

| Model | PR-AUC |
|-------|--------|
| Logistic Regression (baseline) | ~0.42 |
| Random Forest (baseline) | ~0.55 |
| **XGBoost + Optuna (calibrated)** | **~0.72** |

- **ROC-AUC**: ~0.85
- **Lift @ Top 10%**: ~3.2x (top 10% predicted churners contain 3x+ more actual churners)

---

## 🔑 Key Features Engineered

| Feature | Formula | Business Meaning |
|---------|---------|-----------------|
| `engagement_rate` | active_days / 30 | Customer activity level |
| `support_intensity` | tickets + 3×SLA_breaches | Friction & pain signals |
| `usage_per_login` | usage_hours / login_count | Session depth |
| `email_ctr` | clicks / (opens + ε) | Campaign responsiveness |
| `price_to_tenure` | billing / (tenure + ε) | Price sensitivity |
| `recency_score` | 1 / (days_since_payment + 1) | Payment recency |

---

## 🎯 Retention Playbook

| Risk Signal | Action |
|-------------|--------|
| No autopay | Autopay incentive offer |
| Support tickets > 3 | Priority callback + credit |
| Active days < 10 | Re-activation campaign |
| Tenure < 6 months | Onboarding coach call |
| NPS score < 4 | Empathy call + recovery |
| High billing, high risk | Plan right-size + discount |

---

## 🧠 Interview Q&A Highlights

**Q: Why PR-AUC instead of accuracy?**  
A: Churn is a minority class (~20-30%). Accuracy can be 80% by predicting "no churn" always. PR-AUC measures the tradeoff between precision and recall specifically for the positive (churn) class.

**Q: What is model calibration?**  
A: Ensures that predicted probabilities are trustworthy. A calibrated model that says "70% churn risk" means ~70% of those customers actually churn — crucial for reliable Top-K lists.

**Q: How did you prevent data leakage?**  
A: Time-based train/validation split. Excluded features that occur after the prediction point (cycle_end). Only used data available at T = last day of current cycle.

---

## 📅 Day-wise Build Plan (GitHub Proof)

| Day | Task |
|-----|------|
| Day 1 | Setup repo, folder structure, README skeleton |
| Day 2 | Data generation script, commit synthetic data |
| Day 3 | EDA notebook — distributions, correlations |
| Day 4 | Feature engineering + pipeline |
| Day 5 | Baseline models (LogReg, RF) |
| Day 6 | Optuna tuning, calibration, save models |
| Day 7 | SHAP analysis, segment actions |
| Day 8 | Streamlit dashboard — Overview + At-Risk |
| Day 9 | Live predictor, model page, polish |
| Day 10 | Final README, screenshots, LinkedIn post |

---

## 📸 Screenshots

> *(Add screenshots after running the dashboard)*

- `images/overview_dashboard.png`
- `images/atrisk_watchlist.png`
- `images/eda_distributions.png`
- `images/live_predictor.png`

---

## 📜 License

MIT License — free to use for academic and placement portfolios.

---

## 🙏 Acknowledgements

Built as an industry-grade placement project covering:
- Data Science (EDA, feature engineering)
- Machine Learning (classification, imbalance handling, calibration)
- MLOps (model versioning, batch scoring)
- Business Analytics (retention ROI, actionable segments)
- Software Engineering (modular code, dashboard, CLI)
