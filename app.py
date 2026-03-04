
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="B2B Client Risk Intelligence Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp {
    background: #0a0d14;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1320 !important;
    border-right: 1px solid #1e2535;
}
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #7c8cff;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

/* KPI Cards */
.kpi-card {
    background: linear-gradient(135deg, #12172a 0%, #0f1a2e 100%);
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #7c8cff, #ff6b9d);
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6b7a9e;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #e8eaf0;
    line-height: 1;
}
.kpi-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #4ade80;
    margin-top: 6px;
}
.kpi-sub.danger { color: #f87171; }
.kpi-sub.warn { color: #fbbf24; }

/* Section headers */
.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #7c8cff;
    border-bottom: 1px solid #1e2535;
    padding-bottom: 8px;
    margin: 32px 0 16px 0;
}

/* Retention box */
.retention-card {
    background: linear-gradient(135deg, #0d1f1a 0%, #0a1a24 100%);
    border: 1px solid #1a4a35;
    border-left: 4px solid #4ade80;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 8px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #a7f3d0;
    line-height: 1.6;
}

/* Ethics box */
.ethics-card {
    background: linear-gradient(135deg, #1a0d24 0%, #14101f 100%);
    border: 1px solid #3a1a5a;
    border-left: 4px solid #c084fc;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 8px 0;
    font-size: 0.88rem;
    color: #e9d5ff;
    line-height: 1.7;
}
.ethics-card h4 {
    color: #c084fc;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Accuracy badge */
.acc-badge {
    display: inline-block;
    background: linear-gradient(90deg, #7c8cff22, #4ade8022);
    border: 1px solid #4ade80;
    border-radius: 20px;
    padding: 6px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #4ade80;
}

/* Top clients table */
[data-testid="stDataFrame"] {
    border: 1px solid #1e2535 !important;
    border-radius: 8px;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #7c8cff, #ff6b9d) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    padding: 10px 28px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.85 !important;
}

/* Title area */
.dash-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7c8cff, #ff6b9d, #fbbf24);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.dash-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #4a5a7a;
    letter-spacing: 0.1em;
    margin-bottom: 28px;
}

/* Risk badges */
.badge-high { color: #f87171; font-weight: 700; }
.badge-med  { color: #fbbf24; font-weight: 700; }
.badge-low  { color: #4ade80; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("B2B_Client_Churn_5000.csv")
    return df

@st.cache_data
def compute_risk_scores(df):
    df = df.copy()

    # Normalize key columns to 0–1
    def norm(series):
        mn, mx = series.min(), series.max()
        return (series - mn) / (mx - mn + 1e-9)

    # Risk score: weighted formula
    score = (
        norm(df["Payment_Delay_Days"])      * 35 +   # payment delay → biggest risk signal
        (1 - norm(df["Monthly_Usage_Score"])) * 25 +  # low usage → high risk
        (1 - norm(df["Contract_Length_Months"])) * 20 + # short contract → higher risk
        norm(df["Support_Tickets_Last30Days"]) * 20    # more tickets → more risk
    )

    df["Risk_Score"] = score.round(2)

    df["Computed_Risk"] = pd.cut(
        df["Risk_Score"],
        bins=[-1, 33, 66, 101],
        labels=["Low", "Medium", "High"]
    )
    return df

@st.cache_data
def train_model(df):
    features = ["Monthly_Usage_Score", "Payment_Delay_Days",
                 "Contract_Length_Months", "Support_Tickets_Last30Days",
                 "Monthly_Revenue_USD", "Account_Age_Months"]

    le_industry = LabelEncoder()
    le_region   = LabelEncoder()
    le_plan     = LabelEncoder()

    X = df[features].copy()
    X["Industry_enc"] = le_industry.fit_transform(df["Industry"])
    X["Region_enc"]   = le_region.fit_transform(df["Region"])
    X["Plan_enc"]     = le_plan.fit_transform(df["Plan"])

    y = (df["Renewal_Status"] == "No").astype(int)  # 1 = churned

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)
    fi  = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=True)

    return clf, acc, cm, fi

# ─────────────────────────────────────────
# LOAD & PROCESS
# ─────────────────────────────────────────
df_raw  = load_data()
df      = compute_risk_scores(df_raw)
clf, accuracy, cm, feature_importance = train_model(df)

# ─────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔮 Filters")
    st.markdown("---")

    st.markdown("### Region")
    regions_all = sorted(df["Region"].unique())
    sel_regions = st.multiselect("", regions_all, default=regions_all, label_visibility="collapsed")

    st.markdown("### Industry")
    industries_all = sorted(df["Industry"].unique())
    sel_industries = st.multiselect("", industries_all, default=industries_all, label_visibility="collapsed")

    st.markdown("### Risk Category")
    risk_all = ["High", "Medium", "Low"]
    sel_risks = st.multiselect("", risk_all, default=risk_all, label_visibility="collapsed")

    st.markdown("---")
    st.markdown(
        "<div style='font-family:JetBrains Mono,monospace;font-size:0.65rem;"
        "color:#4a5a7a;text-align:center'>B2B RISK INTELLIGENCE v1.0<br>"
        "5,000 CLIENT RECORDS</div>",
        unsafe_allow_html=True
    )

# Apply filters
mask = (
    df["Region"].isin(sel_regions) &
    df["Industry"].isin(sel_industries) &
    df["Computed_Risk"].isin(sel_risks)
)
dff = df[mask].copy()

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown('<div class="dash-title">B2B Client Risk Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="dash-subtitle">PREDICTIVE CHURN MONITORING · DECISION TREE ML · RESPONSIBLE AI</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
# PART D — KPI CARDS
# ─────────────────────────────────────────
total        = len(dff)
high_risk    = (dff["Computed_Risk"] == "High").sum()
churn_rate   = (dff["Renewal_Status"] == "No").mean() * 100 if total > 0 else 0
avg_revenue  = dff["Monthly_Revenue_USD"].mean() if total > 0 else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Clients</div>
        <div class="kpi-value">{total:,}</div>
        <div class="kpi-sub">in filtered view</div>
    </div>""", unsafe_allow_html=True)

with c2:
    pct = f"{high_risk/total*100:.1f}%" if total else "—"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">High Risk Clients</div>
        <div class="kpi-value">{high_risk:,}</div>
        <div class="kpi-sub danger">{pct} of total</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Predicted Churn Rate</div>
        <div class="kpi-value">{churn_rate:.1f}%</div>
        <div class="kpi-sub warn">clients not renewing</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Avg Revenue / Client</div>
        <div class="kpi-value">${avg_revenue:,.0f}</div>
        <div class="kpi-sub">monthly USD</div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# PART B — RISK SCORING
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part B · Risk Score Distribution</div>', unsafe_allow_html=True)

col_b1, col_b2 = st.columns([1, 1])

with col_b1:
    risk_counts = dff["Computed_Risk"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
    fig_bar = px.bar(
        x=risk_counts.index,
        y=risk_counts.values,
        color=risk_counts.index,
        color_discrete_map={"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"},
        labels={"x": "Risk Category", "y": "Number of Clients"},
        title="Risk Category Distribution"
    )
    fig_bar.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=11),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        showlegend=False,
        margin=dict(t=40, b=20, l=10, r=10),
        xaxis=dict(gridcolor="#1e2535"),
        yaxis=dict(gridcolor="#1e2535"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_b2:
    fig_pie = px.pie(
        names=risk_counts.index,
        values=risk_counts.values,
        color=risk_counts.index,
        color_discrete_map={"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"},
        title="Risk Share",
        hole=0.55
    )
    fig_pie.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=11),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=10, l=10, r=10),
        legend=dict(bgcolor="#0a0d14", bordercolor="#1e2535")
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# Risk formula explainer
with st.expander("📐 Risk Score Formula"):
    st.markdown("""
    ```
    Risk Score (0–100) =
        Payment_Delay_Days     (normalized) × 35
      + (1 – Monthly_Usage_Score normalized) × 25
      + (1 – Contract_Length normalized)      × 20
      + Support_Tickets_Last30Days normalized  × 20
    
    Low Risk   : 0–33
    Medium Risk: 34–66
    High Risk  : 67–100
    ```
    """)

# ─────────────────────────────────────────
# PART D — CHARTS
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part D · Visualizations</div>', unsafe_allow_html=True)

col_v1, col_v2 = st.columns(2)

with col_v1:
    # Industry-wise risk
    ind_risk = dff.groupby(["Industry", "Computed_Risk"]).size().reset_index(name="Count")
    fig_ind = px.bar(
        ind_risk, x="Industry", y="Count", color="Computed_Risk",
        color_discrete_map={"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"},
        title="Industry-wise Risk Analysis",
        barmode="stack"
    )
    fig_ind.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=10),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=60, l=10, r=10),
        xaxis=dict(gridcolor="#1e2535", tickangle=-35),
        yaxis=dict(gridcolor="#1e2535"),
        legend=dict(bgcolor="#0a0d14", title="Risk"),
    )
    st.plotly_chart(fig_ind, use_container_width=True)

with col_v2:
    # Revenue vs Risk Scatter
    fig_scatter = px.scatter(
        dff.sample(min(600, len(dff)), random_state=1),
        x="Monthly_Revenue_USD", y="Risk_Score",
        color="Computed_Risk",
        color_discrete_map={"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"},
        opacity=0.65,
        title="Revenue vs Risk Score",
        hover_data=["Company_Name", "Industry"]
    )
    fig_scatter.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=10),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=20, l=10, r=10),
        xaxis=dict(gridcolor="#1e2535"),
        yaxis=dict(gridcolor="#1e2535"),
        legend=dict(bgcolor="#0a0d14", title="Risk"),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

col_v3, col_v4 = st.columns(2)

with col_v3:
    # Contract Length vs Churn
    dff["Churn_Label"] = dff["Renewal_Status"].map({"No": "Churned", "Yes": "Retained"})
    fig_box = px.box(
        dff, x="Churn_Label", y="Contract_Length_Months",
        color="Churn_Label",
        color_discrete_map={"Churned": "#f87171", "Retained": "#4ade80"},
        title="Contract Length vs Churn",
        points=False
    )
    fig_box.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=10),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=20, l=10, r=10),
        xaxis=dict(gridcolor="#1e2535"),
        yaxis=dict(gridcolor="#1e2535"),
        showlegend=False
    )
    st.plotly_chart(fig_box, use_container_width=True)

with col_v4:
    # Region risk heatmap
    region_risk = dff.groupby(["Region", "Computed_Risk"]).size().unstack(fill_value=0)
    fig_heat = px.imshow(
        region_risk,
        color_continuous_scale="Reds",
        title="Region × Risk Heatmap",
        text_auto=True
    )
    fig_heat.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=10),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=20, l=10, r=10),
        coloraxis_showscale=False
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ─────────────────────────────────────────
# TOP 20 HIGH-RISK CLIENTS TABLE
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part D · Top 20 High-Risk Clients</div>', unsafe_allow_html=True)

top20 = (
    dff[dff["Computed_Risk"] == "High"]
    .sort_values("Risk_Score", ascending=False)
    .head(20)[["Client_ID", "Company_Name", "Industry", "Region",
               "Risk_Score", "Payment_Delay_Days", "Monthly_Usage_Score",
               "Support_Tickets_Last30Days", "Monthly_Revenue_USD", "Renewal_Status"]]
    .reset_index(drop=True)
)
top20.index = top20.index + 1

st.dataframe(
    top20.style
    .format({"Risk_Score": "{:.1f}", "Monthly_Revenue_USD": "${:,.2f}"})
    .background_gradient(subset=["Risk_Score"], cmap="Reds")
    .applymap(lambda v: "color: #f87171; font-weight:700" if v == "No" else "color: #4ade80",
              subset=["Renewal_Status"]),
    use_container_width=True,
    height=400
)

# ─────────────────────────────────────────
# PART C — ML MODEL
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part C · Machine Learning — Decision Tree Classifier</div>', unsafe_allow_html=True)

col_m1, col_m2, col_m3 = st.columns([1, 2, 2])

with col_m1:
    st.markdown(f"""
    <div style="text-align:center;padding:30px 0">
        <div style="font-family:JetBrains Mono,monospace;font-size:0.65rem;
             letter-spacing:0.12em;color:#6b7a9e;margin-bottom:10px">
             MODEL ACCURACY
        </div>
        <div class="acc-badge">{accuracy*100:.2f}%</div>
        <div style="font-family:JetBrains Mono,monospace;font-size:0.65rem;
             color:#4a5a7a;margin-top:12px">
             Decision Tree · max_depth=6<br>25% test split
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    # Confusion Matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Retained", "Actual: Churned"],
        columns=["Pred: Retained", "Pred: Churned"]
    )
    fig_cm = px.imshow(
        cm_df,
        color_continuous_scale=[[0, "#0a0d14"], [1, "#7c8cff"]],
        title="Confusion Matrix",
        text_auto=True,
        zmin=0
    )
    fig_cm.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=11),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=20, l=10, r=10),
        coloraxis_showscale=False
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col_m3:
    # Feature Importance
    fi_df = feature_importance.reset_index()
    fi_df.columns = ["Feature", "Importance"]
    fig_fi = px.bar(
        fi_df, x="Importance", y="Feature",
        orientation="h",
        title="Feature Importance",
        color="Importance",
        color_continuous_scale=[[0, "#1e2535"], [1, "#7c8cff"]]
    )
    fig_fi.update_layout(
        plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
        font=dict(family="JetBrains Mono", color="#9aa3bf", size=10),
        title_font=dict(family="Syne", color="#e8eaf0", size=14),
        margin=dict(t=40, b=20, l=10, r=10),
        xaxis=dict(gridcolor="#1e2535"),
        yaxis=dict(gridcolor="#1e2535"),
        coloraxis_showscale=False,
        showlegend=False
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# Interpretation
top_feature = feature_importance.idxmax()
st.markdown(f"""
<div class="retention-card" style="border-left-color:#7c8cff;background:linear-gradient(135deg,#0d1020,#0a1130);">
    <span style="color:#7c8cff;font-weight:700">📊 Model Interpretation:</span>
    The most influential factor for churn prediction is <strong style="color:#e8eaf0">{top_feature}</strong>.
    Clients with high payment delays, low usage scores, and short contract lengths are disproportionately
    likely to not renew. The Decision Tree achieves <strong style="color:#4ade80">{accuracy*100:.1f}% accuracy</strong>,
    suggesting these behavioral signals are strong predictors of churn risk.
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# PART E — AI RETENTION STRATEGIES
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part E · AI-Based Retention Strategy</div>', unsafe_allow_html=True)

if st.button("🚀 Generate Retention Strategy"):
    strategies = [
        ("💳 Payment Relief Program",
         "Offer a 10–15% discount or deferred billing to clients with Payment_Delay_Days > 30. "
         "Proactive outreach before the due date reduces late payments and improves relationship trust."),
        ("👤 Dedicated Account Manager Assignment",
         "Automatically assign a senior account manager to any client filing > 8 support tickets in 30 days. "
         "High complaint volume signals unresolved pain — personal attention at this stage reduces churn by up to 40%."),
        ("📋 Long-Term Contract Incentives",
         "Clients on 6-month contracts churn at significantly higher rates. Offer a 20% annual pricing discount "
         "to incentivize upgrading to 12–24 month contracts. Lock-in improves revenue predictability."),
        ("📈 Engagement Re-Activation Campaign",
         "Clients with Monthly_Usage_Score < 30 are disengaged. Trigger automated onboarding refreshes, "
         "feature tutorials, and quarterly business reviews (QBRs) to re-demonstrate product value."),
        ("🏆 Industry-Specific Success Programs",
         "Healthcare and Construction clients show the highest churn rates. Develop vertical-specific "
         "case studies, compliance support guides, and peer benchmarking reports to increase stickiness.")
    ]
    for title, desc in strategies:
        st.markdown(f"""
        <div class="retention-card">
            <strong style="color:#4ade80">{title}</strong><br>
            {desc}
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# PART F — RESPONSIBLE AI
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Part F · Responsible AI — Ethical Implications</div>', unsafe_allow_html=True)

ethics = [
    ("⚖️ Bias in Predictive Models",
     "Decision Tree models trained on historical data can inherit and amplify existing biases. "
     "If certain industries or regions were historically under-served, the model may unfairly "
     "classify their clients as 'High Risk' — not due to actual churn signals, but due to "
     "systemic patterns in past data. Regular bias audits across demographic segments are essential."),
    ("🏷️ Impact of Labeling Clients as 'High Risk'",
     "Labeling a client as 'High Risk' can become a self-fulfilling prophecy. Sales or support "
     "teams may unconsciously deprioritize these clients, worsening their experience and accelerating "
     "the very churn the model predicted. Risk scores should guide proactive care — not signal abandonment."),
    ("🔒 Data Privacy Concerns",
     "Usage patterns, payment behavior, and contract details are sensitive business data. "
     "This system must comply with relevant data protection regulations (GDPR, DPDP Act). "
     "Clients should be informed if automated systems are making decisions that affect their account "
     "management or pricing — transparency is a fundamental right."),
    ("🧭 Responsible Decision-Making",
     "Predictive scores are probabilities, not certainties. Human judgment must remain in the loop "
     "for high-stakes decisions like contract termination, credit holds, or service downgrade. "
     "Model outputs should be treated as one signal among many — qualitative relationships, "
     "recent interactions, and market context must always be considered alongside algorithmic scores.")
]

col_e1, col_e2 = st.columns(2)
for i, (title, body) in enumerate(ethics):
    col = col_e1 if i % 2 == 0 else col_e2
    with col:
        st.markdown(f"""
        <div class="ethics-card">
            <h4>{title}</h4>
            {body}
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align:center;margin-top:48px;padding:20px;
     border-top:1px solid #1e2535;font-family:JetBrains Mono,monospace;
     font-size:0.65rem;color:#2a3550;letter-spacing:0.1em">
B2B CLIENT RISK INTELLIGENCE DASHBOARD · BUILT WITH STREAMLIT + SCIKIT-LEARN + PLOTLY
</div>
""", unsafe_allow_html=True)
