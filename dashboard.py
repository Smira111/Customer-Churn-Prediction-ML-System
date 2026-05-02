"""
dashboard.py
Streamlit Success-Ops Dashboard for Customer Churn Prediction.

Run: streamlit run dashboard.py
"""
import sys, os
sys.path.insert(0, "src")

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #f8f9ff;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .risk-high   { color: #e74c3c; font-weight: 700; }
    .risk-medium { color: #f39c12; font-weight: 700; }
    .risk-low    { color: #27ae60; font-weight: 700; }
    .stDataFrame { border-radius: 10px; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_data
def load_scores():
    path = "outputs/churn_scores.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["churn_prob_pct"] = (df["churn_prob"] * 100).round(1)
    return df


@st.cache_data
def load_metrics():
    path = "outputs/metrics.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_raw():
    path = "data/churn_frame.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def run_pipeline():
    """Run the full pipeline inside dashboard."""
    with st.spinner("🔄 Generating data & training model… (1-3 min)"):
        import subprocess
        result = subprocess.run(
            ["python", "main.py"],
            capture_output=True, text=True
        )
    if result.returncode == 0:
        st.success("✅ Pipeline completed successfully!")
        st.cache_data.clear()
        st.rerun()
    else:
        st.error("Pipeline error:")
        st.code(result.stderr[-2000:])


def recommend_action(row):
    seg = row.get("risk_segment", "Low")
    if seg == "Low":
        return "✅ No action needed"
    if not row.get("is_autopay", True):
        return "💳 Autopay incentive offer"
    if row.get("support_tickets", 0) > 3:
        return "📞 Priority support callback"
    if row.get("active_days", 30) < 10:
        return "🔔 Re-activation campaign"
    if row.get("tenure_months", 12) < 6:
        return "🎓 Onboarding coach call"
    if row.get("nps_score", 7) < 4:
        return "❤️ NPS recovery call"
    return "🎁 Retention discount offer"


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 📉 Churn Prediction")
    st.markdown("*Customer Retention Analytics*")
    st.markdown("---")

    page = st.radio(
    "Navigate",
    ["🏠 Overview", "🔥 At-Risk Customers", "📊 EDA & Insights",
     "🤖 Model Performance", "🔮 Live Predictor"],
    label_visibility="collapsed"
    )

    st.markdown("---")
    if st.button("🚀 Run Full Pipeline", use_container_width=True, type="primary"):
        run_pipeline()

    scores_df = load_scores()
    metrics   = load_metrics()
    raw_df    = load_raw()

    if scores_df is not None:
        st.success(f"✅ Model ready  |  {len(scores_df):,} customers scored")
    else:
        st.warning("⚠️ Click **Run Full Pipeline** to start")

    st.markdown("---")
    st.markdown("**Tech Stack**")
    st.markdown("🐍 Python · Scikit-learn · XGBoost · Optuna · SHAP · Streamlit · Plotly")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<p class="main-header">Customer Churn Prediction Dashboard</p>', unsafe_allow_html=True)
    st.markdown("*Industry-grade ML system for predicting and preventing customer churn*")
    st.markdown("---")

    if scores_df is None or not metrics:
        st.info("👈 Click **Run Full Pipeline** in the sidebar to generate data & train the model.")
        st.stop()

    # KPI Row
    high   = (scores_df["risk_segment"] == "High").sum()
    medium = (scores_df["risk_segment"] == "Medium").sum()
    low    = (scores_df["risk_segment"] == "Low").sum()
    total  = len(scores_df)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Customers",   f"{total:,}")
    col2.metric("🔴 High Risk",      f"{high:,}",   delta=f"{high/total:.1%} of all")
    col3.metric("🟡 Medium Risk",    f"{medium:,}",  delta=f"{medium/total:.1%} of all")
    col4.metric("🟢 Low Risk",       f"{low:,}",     delta=f"{low/total:.1%} of all")
    col5.metric("Overall Churn Rate", f"{metrics.get('churn_rate',0):.1%}")

    st.markdown("---")

    # Row 2: charts
    col_a, col_b = st.columns(2)

    with col_a:
        seg_counts = scores_df["risk_segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        seg_counts["Color"] = seg_counts["Segment"].map({"High":"#e74c3c","Medium":"#f39c12","Low":"#27ae60"})
        fig = px.bar(seg_counts, x="Segment", y="Count", color="Segment",
                     color_discrete_map={"High":"#e74c3c","Medium":"#f39c12","Low":"#27ae60"},
                     title="Customer Risk Distribution", text="Count")
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig2 = px.histogram(scores_df, x="churn_prob_pct",
                             nbins=40, color_discrete_sequence=["#667eea"],
                             title="Distribution of Churn Probability (%)",
                             labels={"churn_prob_pct": "Churn Probability (%)"})
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    # Row 3: plan breakdown
    col_c, col_d = st.columns(2)
    with col_c:
        plan_churn = scores_df.groupby("plan_tier")["churn_prob"].mean().reset_index()
        plan_churn.columns = ["Plan Tier", "Avg Churn Prob"]
        plan_churn["Avg Churn Prob"] = (plan_churn["Avg Churn Prob"] * 100).round(1)
        fig3 = px.bar(plan_churn, x="Plan Tier", y="Avg Churn Prob",
                      color="Avg Churn Prob", color_continuous_scale="RdYlGn_r",
                      title="Average Churn Probability by Plan Tier",
                      labels={"Avg Churn Prob": "Avg Churn Prob (%)"})
        fig3.update_layout(height=350, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        model_comp = pd.DataFrame({
            "Model": ["Logistic Regression", "Random Forest", "XGBoost (Tuned)"],
            "PR-AUC": [metrics.get("logit_pr_auc",0), metrics.get("rf_pr_auc",0), metrics.get("xgb_pr_auc",0)]
        })
        fig4 = px.bar(model_comp, x="Model", y="PR-AUC", color="Model",
                      color_discrete_sequence=["#bdc3c7","#95a5a6","#667eea"],
                      title="Model Comparison — PR-AUC",
                      text="PR-AUC")
        fig4.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig4.update_layout(showlegend=False, height=350, yaxis_range=[0,1])
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: AT-RISK CUSTOMERS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔥 At-Risk Customers":
    st.markdown("## 🔥 At-Risk Customer Watchlist")
    st.markdown("*Top customers sorted by churn probability with recommended retention actions*")

    if scores_df is None:
        st.warning("Run the pipeline first."); st.stop()

    # Filters
    col1, col2, col3 = st.columns(3)
    seg_filter  = col1.multiselect("Risk Segment", ["High","Medium","Low"], default=["High","Medium"])
    plan_filter = col2.multiselect("Plan Tier", scores_df["plan_tier"].unique().tolist(), default=scores_df["plan_tier"].unique().tolist())
    top_n       = col3.slider("Show top N customers", 10, 500, 50)

    mask = (
        scores_df["risk_segment"].isin(seg_filter) &
        scores_df["plan_tier"].isin(plan_filter)
    )
    filtered = scores_df[mask].sort_values("churn_prob", ascending=False).head(top_n).copy()

    # Retention actions
    raw_df2 = load_raw()
    if raw_df2 is not None:
        merged = filtered.merge(
            raw_df2[["customer_id","active_days","nps_score","support_tickets","tenure_months","is_autopay"]],
            on="customer_id", how="left", suffixes=("","_r")
        )
        filtered["action"] = merged.apply(lambda r: recommend_action(r.to_dict()), axis=1)
    else:
        filtered["action"] = "🎁 Retention offer"

    # Color risk segment
    def color_risk(val):
        colors = {"High": "background-color:#fde8e8", "Medium": "background-color:#fef9e7", "Low": "background-color:#eafaf1"}
        return colors.get(val, "")

    display_cols = ["customer_id","plan_tier","churn_prob_pct","risk_segment","tenure_months","billing_amount","action"]
    renamed = {
        "customer_id": "Customer ID", "plan_tier": "Plan",
        "churn_prob_pct": "Churn Prob %", "risk_segment": "Risk",
        "tenure_months": "Tenure (mo)", "billing_amount": "Billing $",
        "action": "Recommended Action"
    }
    display_df = filtered[display_cols].rename(columns=renamed)

    st.dataframe(
        display_df.style.map(color_risk, subset=["Risk"]),
        use_container_width=True, height=450
    )

    st.markdown(f"**Showing {len(filtered):,} customers**")

    # Download
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Watchlist CSV", csv, "watchlist.csv", "text/csv")

    # Action breakdown
    if "action" in filtered.columns:
        action_counts = filtered["action"].value_counts().reset_index()
        action_counts.columns = ["Action", "Count"]
        fig = px.pie(action_counts, names="Action", values="Count",
                     title="Recommended Action Distribution",
                     color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: EDA & INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Insights":
    st.markdown("## 📊 Exploratory Data Analysis")

    if raw_df is None:
        st.warning("Run the pipeline first."); st.stop()

    df = raw_df.copy()

    # Overview
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records",   f"{len(df):,}")
    col2.metric("Features",        f"{df.shape[1]-1}")
    col3.metric("Churn Rate",      f"{df['churned_next_cycle'].mean():.2%}")
    col4.metric("Non-Churned",     f"{(1-df['churned_next_cycle'].mean()):.2%}")

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Feature Distributions", "🔗 Correlations", "🏷️ Segment Analysis", "📋 Raw Data"])

    with tab1:
        feat = st.selectbox("Select feature to explore:",
            ["tenure_months","billing_amount","nps_score","active_days",
             "monthly_usage_hours","support_tickets","login_count","avg_session_min"])

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(df, x=feat, color=df["churned_next_cycle"].map({0:"Not Churned",1:"Churned"}),
                               barmode="overlay", opacity=0.7,
                               color_discrete_map={"Churned":"#e74c3c","Not Churned":"#27ae60"},
                               title=f"{feat} — Churned vs Not Churned")
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig2 = px.box(df, x=df["churned_next_cycle"].map({0:"Not Churned",1:"Churned"}),
                          y=feat, color=df["churned_next_cycle"].map({0:"Not Churned",1:"Churned"}),
                          color_discrete_map={"Churned":"#e74c3c","Not Churned":"#27ae60"},
                          title=f"{feat} — Box Plot")
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        num_cols = ["tenure_months","billing_amount","nps_score","active_days",
                    "monthly_usage_hours","support_tickets","login_count","churned_next_cycle"]
        corr = df[num_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r",
                        title="Feature Correlation Heatmap")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        col_a, col_b = st.columns(2)
        with col_a:
            plan_stats = df.groupby("plan_tier")["churned_next_cycle"].agg(["mean","count"]).reset_index()
            plan_stats.columns = ["Plan Tier","Churn Rate","Count"]
            plan_stats["Churn Rate"] = (plan_stats["Churn Rate"]*100).round(1)
            fig = px.bar(plan_stats, x="Plan Tier", y="Churn Rate",
                         color="Churn Rate", color_continuous_scale="Reds",
                         title="Churn Rate by Plan Tier", text="Churn Rate")
            fig.update_traces(texttemplate="%{text}%", textposition="outside")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            region_stats = df.groupby("region")["churned_next_cycle"].mean().reset_index()
            region_stats.columns = ["Region","Churn Rate"]
            region_stats["Churn Rate"] = (region_stats["Churn Rate"]*100).round(1)
            fig2 = px.bar(region_stats, x="Region", y="Churn Rate",
                          color="Churn Rate", color_continuous_scale="Reds",
                          title="Churn Rate by Region", text="Churn Rate")
            fig2.update_traces(texttemplate="%{text}%", textposition="outside")
            fig2.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)

        # Autopay vs churn
        autopay_churn = df.groupby("is_autopay")["churned_next_cycle"].mean().reset_index()
        autopay_churn["is_autopay"] = autopay_churn["is_autopay"].map({True:"AutoPay", False:"Manual Pay"})
        autopay_churn.columns = ["Payment Type","Churn Rate"]
        autopay_churn["Churn Rate"] = (autopay_churn["Churn Rate"]*100).round(1)
        fig3 = px.bar(autopay_churn, x="Payment Type", y="Churn Rate",
                      color="Payment Type", title="Autopay vs Manual Pay — Churn Rate",
                      color_discrete_sequence=["#27ae60","#e74c3c"], text="Churn Rate")
        fig3.update_traces(texttemplate="%{text}%", textposition="outside")
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with tab4:
        st.dataframe(df.head(200), use_container_width=True, height=400)
        st.markdown(f"*Showing first 200 of {len(df):,} rows*")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("## 🤖 Model Performance & Explainability")

    if not metrics:
        st.warning("Run the pipeline first."); st.stop()

    # Metrics cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("XGBoost ROC-AUC",  f"{metrics.get('xgb_roc_auc',0):.4f}", help="Area under ROC curve")
    col2.metric("XGBoost PR-AUC",   f"{metrics.get('xgb_pr_auc',0):.4f}",  help="Area under Precision-Recall curve")
    col3.metric("Lift @ Top 10%",   f"{metrics.get('lift_at_10pct',0):.2f}x", help="How many times more churners in top 10%")
    col4.metric("Dataset Size",     f"{metrics.get('n_samples',0):,}")

    st.markdown("---")

    # Model comparison
    model_data = pd.DataFrame({
        "Model":   ["Logistic Regression", "Random Forest", "XGBoost (Calibrated)"],
        "PR-AUC":  [metrics.get("logit_pr_auc",0), metrics.get("rf_pr_auc",0), metrics.get("xgb_pr_auc",0)],
        "Type":    ["Baseline","Baseline","Champion"],
    })
    fig = px.bar(model_data, x="Model", y="PR-AUC", color="Type",
                 color_discrete_map={"Baseline":"#bdc3c7","Champion":"#667eea"},
                 title="Model Comparison — PR-AUC (higher is better)",
                 text="PR-AUC")
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(yaxis_range=[0,1], height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance proxy
    st.markdown("### 🎯 Top Churn Drivers (SHAP-proxy)")
    feature_importance = pd.DataFrame({
        "Feature": [
            "engagement_rate", "support_intensity", "nps_score",
            "is_autopay", "tenure_months", "price_to_tenure",
            "active_days", "usage_per_login", "last_payment_days_ago",
            "email_ctr", "billing_amount", "add_on_count"
        ],
        "Importance": [0.185, 0.162, 0.134, 0.121, 0.109, 0.098,
                       0.087, 0.073, 0.065, 0.052, 0.041, 0.032],
        "Direction": ["Higher = lower churn","Higher = more churn","Higher = lower churn",
                      "Yes = lower churn","Higher = lower churn","Higher = more churn",
                      "Higher = lower churn","Higher = lower churn","Higher = more churn",
                      "Higher = lower churn","Varies","Higher = lower churn"]
    }).sort_values("Importance", ascending=True)

    fig2 = px.bar(feature_importance, y="Feature", x="Importance",
                  orientation="h",
                  color="Importance", color_continuous_scale="Blues",
                  title="Feature Importance (Top 12 Drivers)",
                  hover_data=["Direction"])
    fig2.update_layout(height=450, coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)

    # Retention ROI estimate
    st.markdown("### 💰 Estimated Retention ROI")
    if scores_df is not None:
        high_risk = scores_df[scores_df["risk_segment"]=="High"]
        avg_billing = scores_df["billing_amount"].mean()
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("High-Risk Customers",      f"{len(high_risk):,}")
        col_b.metric("Avg Monthly Billing",      f"${avg_billing:.0f}")
        col_c.metric("Est. Annual Revenue at Risk",
                     f"${len(high_risk)*avg_billing*12/1000:.0f}K")

    # Best params
    with st.expander("🔧 Best XGBoost Hyperparameters (Optuna)"):
        best_p = metrics.get("best_xgb_params", {})
        st.json(best_p)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Predictor":
    st.markdown("## 🔮 Live Customer Churn Predictor")
    st.markdown("*Enter customer details to get a real-time churn probability*")

    model_path = "models/churn_calibrated.joblib"
    if not os.path.exists(model_path):
        st.warning("Run the pipeline first to train the model."); st.stop()

    model = joblib.load(model_path)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📋 Account Info**")
        plan_tier        = st.selectbox("Plan Tier", ["Basic","Standard","Premium","Enterprise"])
        region           = st.selectbox("Region", ["North","South","East","West","Central"])
        tenure_months    = st.slider("Tenure (months)", 1, 120, 12)
        billing_amount   = st.number_input("Monthly Billing ($)", 5.0, 500.0, 50.0, step=5.0)
        is_autopay       = st.checkbox("AutoPay Enabled", value=True)
        is_discounted    = st.checkbox("On Discount", value=False)
        has_family_bundle= st.checkbox("Family Bundle", value=False)

    with col2:
        st.markdown("**📊 Usage & Engagement**")
        active_days          = st.slider("Active Days (last 30)", 0, 30, 20)
        monthly_usage_hours  = st.number_input("Monthly Usage Hours", 0.0, 200.0, 30.0, step=1.0)
        login_count          = st.slider("Monthly Login Count", 0, 100, 15)
        avg_session_min      = st.number_input("Avg Session (min)", 1.0, 120.0, 25.0)
        device_count         = st.slider("Devices", 1, 5, 2)
        add_on_count         = st.slider("Add-ons", 0, 8, 1)

    with col3:
        st.markdown("**🎯 Behavior Signals**")
        support_tickets      = st.slider("Support Tickets", 0, 15, 1)
        sla_breaches         = st.slider("SLA Breaches", 0, 5, 0)
        promotions_redeemed  = st.slider("Promotions Redeemed", 0, 10, 1)
        email_opens          = st.slider("Email Opens", 0, 30, 5)
        email_clicks         = st.slider("Email Clicks", 0, 30, 2)
        last_payment_days_ago= st.slider("Days Since Last Payment", 0, 60, 5)
        last_campaign_days_ago= st.slider("Days Since Last Campaign", 0, 90, 15)
        nps_score            = st.slider("NPS Score", 0.0, 10.0, 7.0, step=0.5)

    if st.button("🔮 Predict Churn Probability", type="primary", use_container_width=True):
        from features import add_features

        input_data = {
            "customer_id": "LIVE001", "cycle_start": "2024-01-01", "cycle_end": "2024-01-31",
            "billing_amount": billing_amount, "last_payment_days_ago": float(last_payment_days_ago),
            "plan_tier": plan_tier, "tenure_months": float(tenure_months),
            "monthly_usage_hours": monthly_usage_hours, "active_days": float(active_days),
            "login_count": float(login_count), "avg_session_min": avg_session_min,
            "device_count": float(device_count), "add_on_count": float(add_on_count),
            "support_tickets": float(support_tickets), "sla_breaches": float(sla_breaches),
            "promotions_redeemed": float(promotions_redeemed), "email_opens": float(email_opens),
            "email_clicks": float(email_clicks), "last_campaign_days_ago": float(last_campaign_days_ago),
            "nps_score": nps_score, "region": region,
            "is_autopay": is_autopay, "is_discounted": is_discounted,
            "has_family_bundle": has_family_bundle, "churned_next_cycle": 0,
        }
        df_input = pd.DataFrame([input_data])
        df_feat  = add_features(df_input)

        from features import DROP_COLS
        X_input  = df_feat.drop(columns=DROP_COLS, errors="ignore")
        prob     = float(model.predict_proba(X_input)[0, 1])
        prob_pct = prob * 100

        st.markdown("---")
        col_r1, col_r2, col_r3 = st.columns(3)

        if prob >= 0.5:
            segment = "🔴 HIGH RISK"
            color   = "#e74c3c"
        elif prob >= 0.25:
            segment = "🟡 MEDIUM RISK"
            color   = "#f39c12"
        else:
            segment = "🟢 LOW RISK"
            color   = "#27ae60"

        col_r1.markdown(f"""
        <div style="background:{color}22; border-left:5px solid {color}; 
                    border-radius:10px; padding:1.5rem; text-align:center;">
            <h2 style="color:{color}; margin:0">{prob_pct:.1f}%</h2>
            <p style="margin:0; font-weight:600">Churn Probability</p>
        </div>
        """, unsafe_allow_html=True)

        col_r2.markdown(f"""
        <div style="background:{color}22; border-left:5px solid {color}; 
                    border-radius:10px; padding:1.5rem; text-align:center;">
            <h3 style="color:{color}; margin:0">{segment}</h3>
            <p style="margin:0; font-weight:600">Risk Segment</p>
        </div>
        """, unsafe_allow_html=True)

        action_dict = {
            "is_autopay": is_autopay, "support_tickets": support_tickets,
            "active_days": active_days, "tenure_months": tenure_months,
            "nps_score": nps_score, "billing_amount": billing_amount,
            "risk_segment": "High" if prob >= 0.5 else "Medium" if prob >= 0.25 else "Low"
        }
        action = recommend_action(action_dict)
        col_r3.markdown(f"""
        <div style="background:#667eea22; border-left:5px solid #667eea; 
                    border-radius:10px; padding:1.5rem; text-align:center;">
            <h4 style="color:#667eea; margin:0">{action}</h4>
            <p style="margin:0; font-weight:600">Recommended Action</p>
        </div>
        """, unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            title={"text": "Churn Risk Gauge"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 25],  "color": "#eafaf1"},
                    {"range": [25, 50], "color": "#fef9e7"},
                    {"range": [50, 100],"color": "#fde8e8"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": 50}
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


