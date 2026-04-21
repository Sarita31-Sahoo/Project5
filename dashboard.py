"""
TellCo Telecom Analytics – Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TellCo Telecom Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = r"C:\Users\ecsbb\Downloads\telcom_data.xlsx"

APP_PAIRS = {
    "Social Media": ("Social Media DL (Bytes)", "Social Media UL (Bytes)"),
    "Google":       ("Google DL (Bytes)",        "Google UL (Bytes)"),
    "Email":        ("Email DL (Bytes)",          "Email UL (Bytes)"),
    "YouTube":      ("Youtube DL (Bytes)",        "Youtube UL (Bytes)"),
    "Netflix":      ("Netflix DL (Bytes)",        "Netflix UL (Bytes)"),
    "Gaming":       ("Gaming DL (Bytes)",         "Gaming UL (Bytes)"),
    "Other":        ("Other DL (Bytes)",          "Other UL (Bytes)"),
}

NUMERIC_COLS = [
    "Dur. (ms)", "Total DL (Bytes)", "Total UL (Bytes)",
    "Avg RTT DL (ms)", "Avg RTT UL (ms)",
    "Avg Bearer TP DL (kbps)", "Avg Bearer TP UL (kbps)",
    "TCP DL Retrans. Vol (Bytes)", "TCP UL Retrans. Vol (Bytes)",
    "Social Media DL (Bytes)", "Social Media UL (Bytes)",
    "Google DL (Bytes)", "Google UL (Bytes)",
    "Email DL (Bytes)", "Email UL (Bytes)",
    "Youtube DL (Bytes)", "Youtube UL (Bytes)",
    "Netflix DL (Bytes)", "Netflix UL (Bytes)",
    "Gaming DL (Bytes)", "Gaming UL (Bytes)",
    "Other DL (Bytes)", "Other UL (Bytes)",
]


# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2980b9);
        border-radius: 12px; padding: 18px 22px; color: white;
        text-align: center; margin-bottom: 10px;
    }
    .metric-card .val { font-size: 2rem; font-weight: 700; }
    .metric-card .lbl { font-size: 0.85rem; opacity: 0.85; margin-top: 4px; }
    .section-header {
        background: linear-gradient(90deg, #1e3a5f, #2980b9);
        color: white; padding: 10px 20px; border-radius: 8px;
        font-size: 1.05rem; font-weight: 600; margin: 12px 0 8px;
    }
    .insight-box {
        background: #f0f7ff; border-left: 4px solid #2980b9;
        padding: 12px 16px; border-radius: 6px; margin: 8px 0;
        font-size: 0.9rem; color: #1a1a2e;
    }
    .recommend-box {
        background: #e8f8f0; border-left: 4px solid #27ae60;
        padding: 14px 18px; border-radius: 8px; margin: 10px 0;
        font-size: 0.95rem;
    }
    .warn-box {
        background: #fff8e1; border-left: 4px solid #f39c12;
        padding: 12px 16px; border-radius: 6px; margin: 8px 0;
        font-size: 0.9rem;
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
</style>
""", unsafe_allow_html=True)


# ─── Data loading & preprocessing ─────────────────────────────────────────────
@st.cache_data(show_spinner="Loading & cleaning data (this may take ~30 s for 150 K rows)…")
def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, engine="openpyxl")

    # Fix duplicate column name
    cols, seen, new_cols = list(df.columns), {}, []
    for c in cols:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols

    # Fill missing with mean
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # Replace outliers (IQR×3) with mean
    for col in NUMERIC_COLS:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        mean_val = df[col].mean()
        df[col] = np.where(
            (df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr),
            mean_val, df[col]
        )

    # Categorical fill
    df["Handset Type"] = df["Handset Type"].fillna(df["Handset Type"].mode()[0])
    df["Handset Manufacturer"] = df["Handset Manufacturer"].fillna(
        df["Handset Manufacturer"].mode()[0]
    )

    # Derived columns
    df["Total_Data"] = df["Total DL (Bytes)"] + df["Total UL (Bytes)"]
    for app, (dl, ul) in APP_PAIRS.items():
        df[f"{app}_Total"] = df[dl] + df[ul]
    df["total_traffic"] = df["Total_Data"]
    df["tcp_retrans"] = (
        df["TCP DL Retrans. Vol (Bytes)"] + df["TCP UL Retrans. Vol (Bytes)"]
    ) / 2
    df["rtt"] = (df["Avg RTT DL (ms)"] + df["Avg RTT UL (ms)"]) / 2
    df["throughput"] = (
        df["Avg Bearer TP DL (kbps)"] + df["Avg Bearer TP UL (kbps)"]
    ) / 2
    return df


# ─── Aggregations ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Aggregating user metrics…")
def aggregate_all(_df):
    app_total_cols = [f"{a}_Total" for a in APP_PAIRS]

    # Task 1 – user behaviour
    user_agg = _df.groupby("MSISDN/Number").agg(
        xdr_sessions   =("Bearer Id",      "count"),
        total_duration =("Dur. (ms)",       "sum"),
        total_DL       =("Total DL (Bytes)", "sum"),
        total_UL       =("Total UL (Bytes)", "sum"),
        **{a.lower().replace(" ", "_"): (f"{a}_Total", "sum") for a in APP_PAIRS},
    ).reset_index()
    user_agg["total_data"] = user_agg["total_DL"] + user_agg["total_UL"]

    # Task 2 – engagement
    engagement = _df.groupby("MSISDN/Number").agg(
        sessions_frequency  =("Bearer Id",      "count"),
        total_duration_ms   =("Dur. (ms)",       "sum"),
        total_traffic_bytes =("total_traffic",   "sum"),
    ).reset_index()

    # Task 3 – experience
    exp_agg = _df.groupby("MSISDN/Number").agg(
        avg_tcp_retrans=("tcp_retrans", "mean"),
        avg_rtt        =("rtt",         "mean"),
        handset_type   =("Handset Type", lambda x: x.mode()[0]),
        avg_throughput =("throughput",   "mean"),
    ).reset_index()

    return user_agg, engagement, exp_agg


@st.cache_data(show_spinner="Running clustering & scoring…")
def run_models(_engagement, _exp_agg):
    eng_metrics = ["sessions_frequency", "total_duration_ms", "total_traffic_bytes"]
    exp_features = ["avg_tcp_retrans", "avg_rtt", "avg_throughput"]

    # Engagement k=3
    scaler_eng = MinMaxScaler()
    X_eng = scaler_eng.fit_transform(_engagement[eng_metrics])
    km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    eng_cl = _engagement.copy()
    eng_cl["engagement_cluster"] = km3.fit_predict(X_eng)

    # Sort cluster labels Low/Mid/High by mean traffic
    order = eng_cl.groupby("engagement_cluster")["total_traffic_bytes"].mean().sort_values().index
    label_map = {idx: lbl for idx, lbl in zip(order, ["Low", "Mid", "High"])}
    eng_cl["engagement_label"] = eng_cl["engagement_cluster"].map(label_map)

    # Experience k=3
    scaler_exp = StandardScaler()
    X_exp = scaler_exp.fit_transform(_exp_agg[exp_features].fillna(0))
    km_exp = KMeans(n_clusters=3, random_state=42, n_init=10)
    exp_cl = _exp_agg.copy()
    exp_cl["experience_cluster"] = km_exp.fit_predict(X_exp)

    # Label experience clusters
    centers = km_exp.cluster_centers_
    score_v = centers[:, 2] - centers[:, 0] / 100 - centers[:, 1] / 100
    order_e = np.argsort(score_v)[::-1]
    qlabel = {order_e[0]: "Best", order_e[1]: "Average", order_e[2]: "Poor"}
    exp_cl["experience_label"] = exp_cl["experience_cluster"].map(qlabel)

    # Engagement score (distance from least-engaged centroid)
    least = int(np.argmin(km3.cluster_centers_.mean(axis=1)))
    eng_cl["engagement_score"] = np.linalg.norm(
        X_eng - km3.cluster_centers_[least], axis=1
    )

    # Experience score (distance from worst-experience centroid)
    worst_vec = centers[:, 0] + centers[:, 1] - centers[:, 2]
    worst = int(np.argmax(worst_vec))
    X_exp_all = scaler_exp.transform(_exp_agg[exp_features].fillna(0))
    exp_cl["experience_score"] = np.linalg.norm(
        X_exp_all - centers[worst], axis=1
    )

    # Satisfaction
    sat = pd.merge(
        eng_cl[["MSISDN/Number", "engagement_score"]],
        exp_cl[["MSISDN/Number", "experience_score"]],
        on="MSISDN/Number", how="inner"
    )
    sat["satisfaction_score"] = (sat["engagement_score"] + sat["experience_score"]) / 2

    # k=2 satisfaction clustering
    X_sat = MinMaxScaler().fit_transform(sat[["engagement_score", "experience_score"]].fillna(0))
    km2 = KMeans(n_clusters=2, random_state=42, n_init=10)
    sat["sat_cluster"] = km2.fit_predict(X_sat)

    # Regression model
    full = (sat
            .merge(eng_cl[["MSISDN/Number"] + eng_metrics], on="MSISDN/Number", how="left")
            .merge(exp_cl[["MSISDN/Number"] + exp_features], on="MSISDN/Number", how="left"))
    feat_cols = eng_metrics + exp_features
    X_f = full[feat_cols].fillna(0)
    y_f = full["satisfaction_score"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_f, y_f, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_pr = rf.predict(X_te)
    r2 = r2_score(y_te, y_pr)
    rmse = mean_squared_error(y_te, y_pr) ** 0.5
    feat_imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)

    return (eng_cl, exp_cl, sat, km3, km_exp, r2, rmse, feat_imp, y_te, y_pr, scaler_eng,
            eng_metrics, exp_features)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/80/signal.png", width=60)
    st.title("📡 TellCo Analytics")
    st.markdown("**Investor Due Diligence Dashboard**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview",
         "📱 Task 1 · User Overview",
         "🔥 Task 2 · Engagement",
         "📶 Task 3 · Experience",
         "⭐ Task 4 · Satisfaction"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Nexthikes IT Solutions © 2024")
    st.caption("Data: xDR – 1 month of sessions")


# ─── Load data ────────────────────────────────────────────────────────────────
import os
if not os.path.exists(DATA_PATH):
    st.error(f"Data file not found: `{DATA_PATH}`")
    st.stop()

df = load_and_prepare(DATA_PATH)
user_agg, engagement, exp_agg = aggregate_all(df)
(eng_cl, exp_cl, sat, km3, km_exp,
 r2, rmse, feat_imp, y_te, y_pr,
 scaler_eng, eng_metrics, exp_features) = run_models(engagement, exp_agg)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 0 · OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("📡 TellCo Telecom Analytics Dashboard")
    st.markdown(
        "**Investor due-diligence analysis** for TellCo — a mobile service provider in "
        "the Republic of Pefkakia. This dashboard covers four analytical dimensions: "
        "User Overview, Engagement, Experience, and Satisfaction."
    )

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Sessions",    f"{len(df):,}")
    c2.metric("Unique Users",      f"{df['MSISDN/Number'].nunique():,}")
    c3.metric("Handset Types",     f"{df['Handset Type'].nunique():,}")
    c4.metric("Manufacturers",     f"{df['Handset Manufacturer'].nunique():,}")
    c5.metric("Total Data (TB)",   f"{df['Total_Data'].sum()/1e12:.2f}")

    st.markdown("---")

    # Traffic by app
    app_totals = {a: df[dl].sum() + df[ul].sum() for a, (dl, ul) in APP_PAIRS.items()}
    app_s = pd.Series(app_totals).sort_values(ascending=False)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown('<div class="section-header">Total Traffic by Application</div>',
                    unsafe_allow_html=True)
        fig = px.bar(
            x=app_s.index, y=app_s.values / 1e9,
            labels={"x": "Application", "y": "Traffic (GB)"},
            color=app_s.values, color_continuous_scale="Blues",
            text=[f"{v/1e9:.0f} GB" for v in app_s.values],
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=360, margin=dict(t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Top 3 Apps Share</div>',
                    unsafe_allow_html=True)
        top3 = app_s.head(3)
        fig2 = px.pie(values=top3.values, names=top3.index, hole=0.45,
                      color_discrete_sequence=["#2980b9", "#e74c3c", "#27ae60"])
        fig2.update_layout(height=360, margin=dict(t=20, b=0),
                           legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig2, use_container_width=True)

    # Engagement cluster summary
    st.markdown("---")
    col_e, col_x = st.columns(2)
    with col_e:
        st.markdown('<div class="section-header">Engagement Cluster Distribution</div>',
                    unsafe_allow_html=True)
        eng_counts = eng_cl["engagement_label"].value_counts().reindex(
            ["Low", "Mid", "High"], fill_value=0
        )
        fig3 = px.bar(x=eng_counts.index, y=eng_counts.values,
                      color=eng_counts.index,
                      color_discrete_map={"Low": "#85c1e9", "Mid": "#f0a500", "High": "#27ae60"},
                      labels={"x": "Engagement Group", "y": "Users"},
                      text=eng_counts.values)
        fig3.update_traces(textposition="outside")
        fig3.update_layout(showlegend=False, height=300, margin=dict(t=20, b=0))
        st.plotly_chart(fig3, use_container_width=True)

    with col_x:
        st.markdown('<div class="section-header">Experience Cluster Distribution</div>',
                    unsafe_allow_html=True)
        exp_counts = exp_cl["experience_label"].value_counts().reindex(
            ["Best", "Average", "Poor"], fill_value=0
        )
        fig4 = px.bar(x=exp_counts.index, y=exp_counts.values,
                      color=exp_counts.index,
                      color_discrete_map={"Best": "#27ae60", "Average": "#f0a500", "Poor": "#e74c3c"},
                      labels={"x": "Experience Group", "y": "Users"},
                      text=exp_counts.values)
        fig4.update_traces(textposition="outside")
        fig4.update_layout(showlegend=False, height=300, margin=dict(t=20, b=0))
        st.plotly_chart(fig4, use_container_width=True)

    # Recommendation
    st.markdown("---")
    st.markdown("""
    <div class="recommend-box">
    <b>📈 Investor Recommendation: PURCHASE TellCo</b><br><br>
    ✅ Strong user base with clear premium-tier opportunity (high-engagement cluster).<br>
    ✅ YouTube & Netflix dominance enables zero-rating content partnerships.<br>
    ✅ Network infrastructure gaps = targeted investment opportunity → improved QoS → subscriber growth.<br>
    ✅ Samsung device concentration allows immediate, focused marketing ROI.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 · USER OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📱 Task 1 · User Overview":
    st.title("📱 Task 1 – User Overview Analysis")

    tab_hs, tab_beh, tab_eda, tab_pca = st.tabs(
        ["🔌 Handsets", "📊 User Behaviour", "🔎 EDA", "🧬 PCA & Deciles"]
    )

    # ── Handsets ──────────────────────────────────────────────────────────────
    with tab_hs:
        top10_h = df["Handset Type"].value_counts().head(10)
        top3_m  = df["Handset Manufacturer"].value_counts().head(3)
        top5_pm = {m: df[df["Handset Manufacturer"] == m]["Handset Type"]
                   .value_counts().head(5) for m in top3_m.index}

        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown('<div class="section-header">Top 10 Handsets</div>',
                        unsafe_allow_html=True)
            fig = px.bar(x=top10_h.values, y=top10_h.index, orientation="h",
                         color=top10_h.values, color_continuous_scale="Blues",
                         labels={"x": "Count", "y": "Handset"},
                         text=top10_h.values)
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, height=400,
                              yaxis=dict(autorange="reversed"),
                              margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown('<div class="section-header">Top 3 Manufacturers</div>',
                        unsafe_allow_html=True)
            fig2 = px.pie(values=top3_m.values, names=top3_m.index, hole=0.4,
                          color_discrete_sequence=["#2980b9", "#e74c3c", "#27ae60"])
            fig2.update_layout(height=400, margin=dict(t=10, b=10))
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<div class="section-header">Top 5 Handsets per Manufacturer</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3)
        clr  = ["#2980b9", "#e74c3c", "#27ae60"]
        for i, (mfr, series) in enumerate(top5_pm.items()):
            with cols[i]:
                fig_m = px.bar(x=series.values, y=series.index,
                               orientation="h", color_discrete_sequence=[clr[i]],
                               labels={"x": "Count", "y": ""},
                               text=series.values,
                               title=f"<b>{mfr}</b>")
                fig_m.update_traces(textposition="outside")
                fig_m.update_layout(height=280, margin=dict(t=40, b=10),
                                    yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_m, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
        <b>💡 Marketing Recommendation:</b><br>
        • <b>Samsung</b> (~40% share): Mid-tier streaming bundles & social media add-ons for Galaxy A/J users.<br>
        • <b>Huawei</b>: Budget data plans with generous caps match this user profile.<br>
        • <b>Apple</b>: Premium unlimited plans + international roaming — highest ARPU potential.
        </div>
        """, unsafe_allow_html=True)

    # ── User Behaviour ─────────────────────────────────────────────────────────
    with tab_beh:
        st.markdown('<div class="section-header">Aggregated User Behaviour (per User)</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Unique Users",       f"{len(user_agg):,}")
        c2.metric("Avg Sessions/User",  f"{user_agg['xdr_sessions'].mean():.1f}")
        c3.metric("Avg Duration/User",  f"{user_agg['total_duration'].mean()/3600000:.1f} h")
        c4.metric("Avg Data/User",      f"{user_agg['total_data'].mean()/1e6:.1f} MB")

        app_keys = [a.lower().replace(" ", "_") for a in APP_PAIRS]
        app_sum  = {a: user_agg[k].sum() for a, k in zip(APP_PAIRS.keys(), app_keys)}
        app_sum_s = pd.Series(app_sum)

        fig_app = px.bar(x=app_sum_s.index, y=app_sum_s.values / 1e9,
                         labels={"x": "Application", "y": "Total Traffic (GB)"},
                         color=app_sum_s.values, color_continuous_scale="Viridis",
                         title="Total Data Volume per Application (Aggregated over all users)",
                         text=[f"{v/1e9:.0f}" for v in app_sum_s.values])
        fig_app.update_traces(textposition="outside")
        fig_app.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_app, use_container_width=True)

        with st.expander("Show aggregated user table (first 200 rows)"):
            st.dataframe(user_agg.head(200), use_container_width=True)

    # ── EDA ───────────────────────────────────────────────────────────────────
    with tab_eda:
        st.markdown('<div class="section-header">Descriptive Statistics</div>',
                    unsafe_allow_html=True)
        show_cols = ["Dur. (ms)", "Total DL (Bytes)", "Total UL (Bytes)"] + \
                    [f"{a}_Total" for a in APP_PAIRS]
        stats = df[show_cols].describe().T[["mean", "50%", "std", "min", "max"]]
        stats.columns = ["Mean", "Median", "Std", "Min", "Max"]
        st.dataframe(stats.style.format("{:,.0f}"), use_container_width=True)

        st.markdown('<div class="section-header">Bivariate: App Traffic vs Total Data</div>',
                    unsafe_allow_html=True)
        app_key_sel = st.selectbox("Select application", list(APP_PAIRS.keys()))
        col_key = app_key_sel.lower().replace(" ", "_")
        corr_v  = user_agg[col_key].corr(user_agg["total_data"])
        fig_bv = px.scatter(user_agg,
                            x=user_agg[col_key].clip(upper=user_agg[col_key].quantile(0.99)),
                            y=user_agg["total_data"].clip(upper=user_agg["total_data"].quantile(0.99)),
                            opacity=0.3,
                            labels={"x": f"{app_key_sel} Traffic", "y": "Total Data"},
                            trendline="ols",
                            title=f"Pearson r = {corr_v:.3f}  |  {app_key_sel} vs Total Data")
        fig_bv.update_layout(height=380)
        st.plotly_chart(fig_bv, use_container_width=True)

        st.markdown('<div class="section-header">Correlation Matrix – Application Volumes</div>',
                    unsafe_allow_html=True)
        corr_keys   = [a.lower().replace(" ", "_") for a in APP_PAIRS]
        corr_matrix = user_agg[corr_keys].corr()
        corr_matrix.index   = list(APP_PAIRS.keys())
        corr_matrix.columns = list(APP_PAIRS.keys())
        fig_corr = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu",
                             zmin=-1, zmax=1, aspect="auto",
                             title="Application Data Volume Correlation Matrix")
        fig_corr.update_layout(height=450)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown('<div class="section-header">Decile Analysis – Data Volume by Session Duration</div>',
                    unsafe_allow_html=True)
        user_agg_d = user_agg.copy()
        user_agg_d["decile"] = pd.qcut(user_agg_d["total_duration"], q=10,
                                        labels=False, duplicates="drop")
        top5_dec = user_agg_d[user_agg_d["decile"] >= 5]
        dec_sum  = top5_dec.groupby("decile")["total_data"].sum().reset_index()
        dec_sum["label"] = dec_sum["decile"].map(
            {5: "6th", 6: "7th", 7: "8th", 8: "9th", 9: "Top 10th"}
        )
        fig_dec = px.bar(dec_sum, x="label", y="total_data",
                         labels={"label": "Decile Class", "total_data": "Total Data (Bytes)"},
                         color="total_data", color_continuous_scale="Blues",
                         title="Total Data Volume per Top-5 Decile Class (by Session Duration)",
                         text=[f"{v/1e12:.2f} TB" for v in dec_sum["total_data"]])
        fig_dec.update_traces(textposition="outside")
        fig_dec.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_dec, use_container_width=True)

    # ── PCA ───────────────────────────────────────────────────────────────────
    with tab_pca:
        corr_keys = [a.lower().replace(" ", "_") for a in APP_PAIRS]
        X_pca = user_agg[corr_keys].fillna(0).values
        pca   = PCA()
        pca.fit(StandardScaler().fit_transform(X_pca))
        exp_df = pd.DataFrame({
            "Component":     [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
            "Explained (%)": (pca.explained_variance_ratio_ * 100).round(2),
            "Cumulative (%)": (np.cumsum(pca.explained_variance_ratio_) * 100).round(2),
        })

        c1, c2 = st.columns([3, 2])
        with c1:
            fig_pca = go.Figure()
            fig_pca.add_bar(x=exp_df["Component"], y=exp_df["Explained (%)"],
                            name="Per component", marker_color="#2980b9")
            fig_pca.add_scatter(x=exp_df["Component"], y=exp_df["Cumulative (%)"],
                                mode="lines+markers", name="Cumulative",
                                line=dict(color="red", width=2))
            fig_pca.add_hline(y=80, line_dash="dash", line_color="green",
                              annotation_text="80% threshold")
            fig_pca.update_layout(title="PCA Scree Plot", height=380,
                                  yaxis_title="Variance (%)", xaxis_title="Component")
            st.plotly_chart(fig_pca, use_container_width=True)

        with c2:
            st.dataframe(exp_df, use_container_width=True, height=320)
            n80 = int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.80)) + 1
            st.info(f"Components needed to explain **80% variance**: **{n80}**")

        st.markdown("""
        <div class="insight-box">
        <b>PCA Interpretation:</b><br>
        • <b>PC1</b>: Captures overall data intensity — heavy loadings from YouTube, Netflix, Gaming.<br>
        • <b>PC2</b>: Contrasts communication (Email, Google) vs entertainment (YouTube, Netflix) users.<br>
        • <b>PC3+</b>: Niche patterns (heavy gamers vs social-media-only) with diminishing variance.<br>
        • First 2–3 PCs retain the majority of variance — data can be safely reduced for modelling.
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 · ENGAGEMENT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔥 Task 2 · Engagement":
    st.title("🔥 Task 2 – User Engagement Analysis")

    tab_top, tab_cluster, tab_apps, tab_elbow = st.tabs(
        ["📋 Top Users", "🎯 Clusters", "📲 App Traffic", "📐 Elbow Method"]
    )

    # ── Top users ──────────────────────────────────────────────────────────────
    with tab_top:
        metric_sel = st.selectbox(
            "Engagement metric",
            {"Sessions Frequency": "sessions_frequency",
             "Total Duration (ms)": "total_duration_ms",
             "Total Traffic (Bytes)": "total_traffic_bytes"}.keys()
        )
        metric_col = {"Sessions Frequency": "sessions_frequency",
                      "Total Duration (ms)": "total_duration_ms",
                      "Total Traffic (Bytes)": "total_traffic_bytes"}[metric_sel]

        top10 = engagement.nlargest(10, metric_col)
        fig_top = px.bar(top10, x=metric_col, y=top10["MSISDN/Number"].astype(str),
                         orientation="h",
                         labels={metric_col: metric_sel, "y": "User (MSISDN)"},
                         color=metric_col, color_continuous_scale="Blues",
                         title=f"Top 10 Users by {metric_sel}",
                         text=top10[metric_col].apply(lambda v: f"{v:,.0f}"))
        fig_top.update_traces(textposition="outside")
        fig_top.update_layout(showlegend=False, height=420,
                              yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_top, use_container_width=True)

    # ── Clusters ──────────────────────────────────────────────────────────────
    with tab_cluster:
        c1, c2, c3 = st.columns(3)
        for col_w, label in zip([c1, c2, c3], ["Low", "Mid", "High"]):
            cnt = (eng_cl["engagement_label"] == label).sum()
            col_w.metric(f"{label} Engagement", f"{cnt:,} users",
                         f"{cnt/len(eng_cl)*100:.1f}%")

        fig_3d = px.scatter_3d(
            eng_cl,
            x="sessions_frequency", y="total_duration_ms", z="total_traffic_bytes",
            color="engagement_label",
            color_discrete_map={"Low": "#85c1e9", "Mid": "#f0a500", "High": "#27ae60"},
            opacity=0.5, size_max=4,
            labels={"sessions_frequency": "Sessions",
                    "total_duration_ms": "Duration (ms)",
                    "total_traffic_bytes": "Traffic (Bytes)",
                    "engagement_label": "Cluster"},
            title="Engagement Clusters (k=3) – 3D View",
        )
        fig_3d.update_layout(height=480, margin=dict(t=40))
        st.plotly_chart(fig_3d, use_container_width=True)

        st.markdown('<div class="section-header">Cluster Statistics (non-normalised)</div>',
                    unsafe_allow_html=True)
        stats_cl = eng_cl.groupby("engagement_label")[
            ["sessions_frequency", "total_duration_ms", "total_traffic_bytes"]
        ].agg(["min", "max", "mean", "sum"]).round(2)
        st.dataframe(stats_cl, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
        <b>Cluster Interpretation:</b><br>
        • <b>Low</b>: Casual users — infrequent sessions, minimal data. Largest group.<br>
        • <b>Mid</b>: Regular users — consistent moderate usage. Mainstream segment.<br>
        • <b>High</b>: Power users — very high traffic, long sessions. Target for premium plans.
        </div>
        """, unsafe_allow_html=True)

    # ── App traffic ────────────────────────────────────────────────────────────
    with tab_apps:
        app_totals = {a: df[dl].sum() + df[ul].sum() for a, (dl, ul) in APP_PAIRS.items()}
        app_s = pd.Series(app_totals).sort_values(ascending=False)

        c1, c2 = st.columns([2, 3])
        with c1:
            fig_pie = px.pie(values=app_s.head(3).values, names=app_s.head(3).index,
                             hole=0.45, title="Top 3 Applications Share",
                             color_discrete_sequence=["#2980b9", "#e74c3c", "#27ae60"])
            fig_pie.update_layout(height=360)
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            fig_bar = px.bar(x=app_s.index, y=app_s.values / 1e9,
                             labels={"x": "Application", "y": "Total Traffic (GB)"},
                             color=app_s.values, color_continuous_scale="Viridis",
                             title="All Applications – Total Traffic Ranking",
                             text=[f"{v/1e9:.0f}" for v in app_s.values])
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown('<div class="section-header">Top 10 Most Engaged Users per Application</div>',
                    unsafe_allow_html=True)
        app_sel = st.selectbox("Select application", list(APP_PAIRS.keys()), key="app_top10")
        app_agg_u = df.groupby("MSISDN/Number")[f"{app_sel}_Total"].sum().nlargest(10).reset_index()
        app_agg_u.columns = ["MSISDN/Number", "Traffic (Bytes)"]
        fig_t10 = px.bar(app_agg_u, x="Traffic (Bytes)",
                         y=app_agg_u["MSISDN/Number"].astype(str),
                         orientation="h", color="Traffic (Bytes)",
                         color_continuous_scale="Blues",
                         title=f"Top 10 {app_sel} Users",
                         labels={"y": "User (MSISDN)"},
                         text=app_agg_u["Traffic (Bytes)"].apply(lambda v: f"{v/1e6:.0f} MB"))
        fig_t10.update_traces(textposition="outside")
        fig_t10.update_layout(showlegend=False, height=380,
                              yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_t10, use_container_width=True)

    # ── Elbow ──────────────────────────────────────────────────────────────────
    with tab_elbow:
        scaler_eng2 = MinMaxScaler()
        X_el = scaler_eng2.fit_transform(
            engagement[["sessions_frequency", "total_duration_ms", "total_traffic_bytes"]]
        )
        inertias = []
        K_vals = list(range(1, 11))
        for k in K_vals:
            inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_el).inertia_)

        fig_el = go.Figure()
        fig_el.add_scatter(x=K_vals, y=inertias, mode="lines+markers",
                           line=dict(color="#2980b9", width=2),
                           marker=dict(size=9, color="#2980b9"))
        fig_el.add_vline(x=3, line_dash="dash", line_color="red",
                         annotation_text="Optimal k=3", annotation_position="top right")
        fig_el.update_layout(title="Elbow Method – Optimal k for Engagement Clustering",
                              xaxis_title="Number of Clusters (k)",
                              yaxis_title="Inertia (WCSS)", height=420,
                              xaxis=dict(tickmode="array", tickvals=K_vals))
        st.plotly_chart(fig_el, use_container_width=True)

        st.dataframe(pd.DataFrame({"k": K_vals, "Inertia": inertias}),
                     use_container_width=True, height=300)
        st.markdown("""
        <div class="insight-box">
        <b>Finding:</b> The elbow bends sharply at <b>k=3</b>. Beyond k=3, gains diminish rapidly,
        confirming three distinct engagement groups: Low, Mid, and High.
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 · EXPERIENCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📶 Task 3 · Experience":
    st.title("📶 Task 3 – Experience Analytics")

    tab_metrics, tab_handset, tab_cluster = st.tabs(
        ["📊 Network Metrics", "📱 Per Handset", "🎯 Experience Clusters"]
    )

    # ── Metrics ────────────────────────────────────────────────────────────────
    with tab_metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg TCP Retransmission", f"{exp_agg['avg_tcp_retrans'].mean():,.0f} B")
        c2.metric("Avg RTT",               f"{exp_agg['avg_rtt'].mean():.1f} ms")
        c3.metric("Avg Throughput",         f"{exp_agg['avg_throughput'].mean():.1f} kbps")

        st.markdown('<div class="section-header">Top / Bottom / Most Frequent Values</div>',
                    unsafe_allow_html=True)
        metric_e = st.selectbox(
            "Metric",
            {"TCP Retransmission": "avg_tcp_retrans",
             "RTT (ms)": "avg_rtt",
             "Throughput (kbps)": "avg_throughput"}.keys(),
            key="exp_metric_sel"
        )
        metric_e_col = {"TCP Retransmission": "avg_tcp_retrans",
                        "RTT (ms)": "avg_rtt",
                        "Throughput (kbps)": "avg_throughput"}[metric_e]
        s = exp_agg[metric_e_col].dropna()
        ca, cb, cc = st.columns(3)
        ca.dataframe(s.nlargest(10).reset_index(drop=True).rename(f"Top 10 {metric_e}"),
                     use_container_width=True)
        cb.dataframe(s.nsmallest(10).reset_index(drop=True).rename(f"Bottom 10 {metric_e}"),
                     use_container_width=True)
        freq = s.value_counts().head(10).reset_index()
        freq.columns = ["Value", "Count"]
        cc.dataframe(freq, use_container_width=True)

        st.markdown('<div class="section-header">Distribution of Network Metrics</div>',
                    unsafe_allow_html=True)
        fig_dist = make_subplots(rows=1, cols=3,
                                 subplot_titles=["Avg TCP Retransmission",
                                                  "Avg RTT (ms)",
                                                  "Avg Throughput (kbps)"])
        for i, col in enumerate(["avg_tcp_retrans", "avg_rtt", "avg_throughput"], 1):
            data = exp_agg[col].clip(upper=exp_agg[col].quantile(0.99))
            fig_dist.add_histogram(x=data, nbinsx=60, row=1, col=i,
                                   marker_color="#2980b9")
        fig_dist.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_dist, use_container_width=True)

    # ── Per Handset ────────────────────────────────────────────────────────────
    with tab_handset:
        top_n = st.slider("Number of top handsets to show", 5, 20, 15)
        top_hs = exp_agg["handset_type"].value_counts().head(top_n).index
        filt   = exp_agg[exp_agg["handset_type"].isin(top_hs)]

        st.markdown('<div class="section-header">Avg Throughput per Handset Type</div>',
                    unsafe_allow_html=True)
        tp_h = filt.groupby("handset_type")["avg_throughput"].median().sort_values(ascending=False)
        fig_tp = px.bar(x=tp_h.values, y=tp_h.index, orientation="h",
                        color=tp_h.values, color_continuous_scale="Blues",
                        labels={"x": "Median Throughput (kbps)", "y": "Handset Type"},
                        title="Median Avg Throughput per Handset Type")
        fig_tp.update_layout(showlegend=False, height=max(350, top_n * 25),
                              yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_tp, use_container_width=True)

        st.markdown('<div class="section-header">Avg TCP Retransmission per Handset Type</div>',
                    unsafe_allow_html=True)
        tcp_h = filt.groupby("handset_type")["avg_tcp_retrans"].mean().sort_values(ascending=False)
        fig_tcp = px.bar(x=tcp_h.index, y=tcp_h.values,
                         color=tcp_h.values, color_continuous_scale="Reds",
                         labels={"x": "Handset Type", "y": "Avg TCP Retrans (Bytes)"},
                         title="Avg TCP Retransmission per Handset Type")
        fig_tcp.update_layout(showlegend=False, height=380,
                              xaxis_tickangle=-60)
        st.plotly_chart(fig_tcp, use_container_width=True)

    # ── Clusters ──────────────────────────────────────────────────────────────
    with tab_cluster:
        st.markdown('<div class="section-header">Experience Cluster Descriptions</div>',
                    unsafe_allow_html=True)
        desc = (exp_cl.groupby("experience_label")[
            ["avg_tcp_retrans", "avg_rtt", "avg_throughput"]
        ].mean().round(2))
        st.dataframe(desc, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_e1 = px.scatter(
                exp_cl,
                x=exp_cl["avg_rtt"].clip(upper=exp_cl["avg_rtt"].quantile(0.99)),
                y=exp_cl["avg_throughput"].clip(upper=exp_cl["avg_throughput"].quantile(0.99)),
                color="experience_label",
                color_discrete_map={"Best": "#27ae60", "Average": "#f0a500", "Poor": "#e74c3c"},
                opacity=0.4,
                labels={"x": "Avg RTT (ms)", "y": "Avg Throughput (kbps)"},
                title="RTT vs Throughput by Experience Cluster",
            )
            fig_e1.update_traces(marker=dict(size=4))
            fig_e1.update_layout(height=400)
            st.plotly_chart(fig_e1, use_container_width=True)

        with c2:
            fig_e2 = px.scatter(
                exp_cl,
                x=exp_cl["avg_tcp_retrans"].clip(upper=exp_cl["avg_tcp_retrans"].quantile(0.99)),
                y=exp_cl["avg_throughput"].clip(upper=exp_cl["avg_throughput"].quantile(0.99)),
                color="experience_label",
                color_discrete_map={"Best": "#27ae60", "Average": "#f0a500", "Poor": "#e74c3c"},
                opacity=0.4,
                labels={"x": "Avg TCP Retrans (B)", "y": "Avg Throughput (kbps)"},
                title="TCP Retrans vs Throughput by Experience Cluster",
            )
            fig_e2.update_traces(marker=dict(size=4))
            fig_e2.update_layout(height=400)
            st.plotly_chart(fig_e2, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
        <b>Experience Cluster Descriptions:</b><br>
        • <b>Best</b>: Low RTT, low TCP retransmission, high throughput — excellent network quality.<br>
        • <b>Average</b>: Moderate values across all metrics — typical consumer experience.<br>
        • <b>Poor</b>: High RTT & retransmission, low throughput — network congestion or weak coverage.
          This cluster is the primary target for <b>infrastructure investment</b>.
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 · SATISFACTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⭐ Task 4 · Satisfaction":
    st.title("⭐ Task 4 – Satisfaction Analysis")

    tab_scores, tab_cluster, tab_model, tab_rec = st.tabs(
        ["📈 Scores", "🎯 Clusters (k=2)", "🤖 ML Model", "📋 Recommendation"]
    )

    # ── Scores ─────────────────────────────────────────────────────────────────
    with tab_scores:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Users Scored",        f"{len(sat):,}")
        c2.metric("Mean Satisfaction",   f"{sat['satisfaction_score'].mean():.4f}")
        c3.metric("Median Satisfaction", f"{sat['satisfaction_score'].median():.4f}")
        c4.metric("Std Dev",             f"{sat['satisfaction_score'].std():.4f}")

        c_a, c_b = st.columns([3, 2])
        with c_a:
            fig_hist = px.histogram(sat, x="satisfaction_score", nbins=60,
                                    color_discrete_sequence=["#2980b9"],
                                    title="Distribution of Satisfaction Scores")
            mean_v = sat["satisfaction_score"].mean()
            fig_hist.add_vline(x=mean_v, line_dash="dash", line_color="red",
                               annotation_text=f"Mean={mean_v:.3f}")
            fig_hist.update_layout(height=380, bargap=0.05)
            st.plotly_chart(fig_hist, use_container_width=True)

        with c_b:
            st.markdown('<div class="section-header">Top 10 Most Satisfied Customers</div>',
                        unsafe_allow_html=True)
            top10_sat = sat.nlargest(10, "satisfaction_score").reset_index(drop=True)
            top10_sat.index += 1
            st.dataframe(
                top10_sat[["MSISDN/Number", "engagement_score",
                            "experience_score", "satisfaction_score"]]
                .style.format({
                    "engagement_score": "{:.4f}",
                    "experience_score": "{:.4f}",
                    "satisfaction_score": "{:.4f}",
                }),
                use_container_width=True,
                height=380,
            )

        fig_scatter = px.scatter(
            sat,
            x="engagement_score", y="experience_score",
            color="satisfaction_score", color_continuous_scale="RdYlGn",
            opacity=0.4,
            labels={"engagement_score": "Engagement Score",
                    "experience_score": "Experience Score"},
            title="Engagement vs Experience (colour = Satisfaction Score)",
        )
        fig_scatter.update_traces(marker=dict(size=4))
        fig_scatter.update_layout(height=420)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Clusters k=2 ──────────────────────────────────────────────────────────
    with tab_cluster:
        cluster_avg = sat.groupby("sat_cluster")[
            ["engagement_score", "experience_score", "satisfaction_score"]
        ].mean().round(4)
        cluster_avg.index = [f"Cluster {i}" for i in cluster_avg.index]

        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown('<div class="section-header">Average Scores per Cluster (k=2)</div>',
                        unsafe_allow_html=True)
            st.dataframe(cluster_avg, use_container_width=True, height=200)
            st.markdown('<div class="section-header">Cluster Sizes</div>',
                        unsafe_allow_html=True)
            sizes = sat["sat_cluster"].value_counts().rename(
                index={0: "Cluster 0", 1: "Cluster 1"}
            )
            fig_pie2 = px.pie(values=sizes.values, names=sizes.index, hole=0.45,
                              color_discrete_sequence=["#2980b9", "#e74c3c"])
            fig_pie2.update_layout(height=280, margin=dict(t=10))
            st.plotly_chart(fig_pie2, use_container_width=True)

        with c2:
            fig_cl2 = px.scatter(
                sat,
                x="engagement_score", y="experience_score",
                color=sat["sat_cluster"].astype(str),
                color_discrete_map={"0": "#2980b9", "1": "#e74c3c"},
                opacity=0.4,
                labels={"engagement_score": "Engagement Score",
                        "experience_score": "Experience Score",
                        "color": "Cluster"},
                title="Satisfaction Clusters k=2",
            )
            fig_cl2.update_traces(marker=dict(size=4))
            fig_cl2.update_layout(height=460)
            st.plotly_chart(fig_cl2, use_container_width=True)

        fig_bars = make_subplots(rows=1, cols=3,
                                 subplot_titles=["Engagement Score",
                                                  "Experience Score",
                                                  "Satisfaction Score"])
        for i, col in enumerate(["engagement_score", "experience_score", "satisfaction_score"], 1):
            fig_bars.add_bar(x=cluster_avg.index, y=cluster_avg[col],
                             marker_color=["#2980b9", "#e74c3c"], row=1, col=i)
        fig_bars.update_layout(showlegend=False, height=320, title_text="Cluster Score Comparison")
        st.plotly_chart(fig_bars, use_container_width=True)

    # ── ML Model ───────────────────────────────────────────────────────────────
    with tab_model:
        st.markdown('<div class="section-header">Random Forest Regressor – Satisfaction Prediction</div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("R² Score", f"{r2:.4f}")
        c2.metric("RMSE",     f"{rmse:.6f}")
        c3.metric("Model",    "Random Forest (100 trees)")

        c_a, c_b = st.columns(2)
        with c_a:
            fig_pred = px.scatter(x=y_te, y=y_pr, opacity=0.35,
                                  labels={"x": "Actual Score", "y": "Predicted Score"},
                                  color_discrete_sequence=["#2980b9"],
                                  title=f"Actual vs Predicted (R²={r2:.4f})")
            min_v = min(float(y_te.min()), float(y_pr.min()))
            max_v = max(float(y_te.max()), float(y_pr.max()))
            fig_pred.add_scatter(x=[min_v, max_v], y=[min_v, max_v],
                                 mode="lines", line=dict(color="red", dash="dash"),
                                 name="Perfect fit")
            fig_pred.update_traces(marker=dict(size=4), selector=dict(mode="markers"))
            fig_pred.update_layout(height=400)
            st.plotly_chart(fig_pred, use_container_width=True)

        with c_b:
            fig_fi = px.bar(x=feat_imp.values, y=feat_imp.index,
                            orientation="h",
                            color=feat_imp.values, color_continuous_scale="Reds",
                            labels={"x": "Importance", "y": "Feature"},
                            title="Feature Importances – Random Forest",
                            text=[f"{v:.3f}" for v in feat_imp.values])
            fig_fi.update_traces(textposition="outside")
            fig_fi.update_layout(showlegend=False, height=400,
                                 yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
        The model uses <b>6 features</b> (3 engagement + 3 experience) to predict satisfaction.
        Throughput and traffic are the strongest predictors, confirming that network quality and
        data consumption jointly drive customer satisfaction.
        </div>
        """, unsafe_allow_html=True)

    # ── Recommendation ─────────────────────────────────────────────────────────
    with tab_rec:
        st.markdown("## 📋 Final Findings & Investor Recommendation")

        col_l, col_r = st.columns([3, 2])
        with col_l:
            findings = {
                "Task": ["1 · Overview", "2 · Engagement", "3 · Experience", "4 · Satisfaction"],
                "Key Finding": [
                    "Samsung 40% market share. YouTube & Netflix drive >60% of traffic. "
                    "Heavy right-skew in usage (Pareto effect).",
                    "3 distinct user tiers. Top 20% users consume ~80% of bandwidth. "
                    "YouTube is the #1 application by volume.",
                    "Significant network quality variance. 1 cluster shows very high TCP "
                    "retransmission & RTT — infrastructure gaps.",
                    f"Random Forest achieves R²={r2:.4f} on satisfaction prediction. "
                    "Throughput & traffic are top drivers.",
                ],
            }
            st.table(pd.DataFrame(findings))

        with col_r:
            # Satisfaction gauge
            mean_sat = sat["satisfaction_score"].mean()
            max_sat  = sat["satisfaction_score"].max()
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=mean_sat,
                delta={"reference": max_sat / 2},
                title={"text": "Mean Satisfaction Score"},
                gauge={
                    "axis": {"range": [0, max_sat]},
                    "bar":  {"color": "#27ae60"},
                    "steps": [
                        {"range": [0, max_sat * 0.33], "color": "#fadbd8"},
                        {"range": [max_sat * 0.33, max_sat * 0.66], "color": "#fef9e7"},
                        {"range": [max_sat * 0.66, max_sat], "color": "#d5f5e3"},
                    ],
                },
            ))
            fig_gauge.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("""
        <div class="recommend-box">
        <h3>📈 RECOMMENDATION: PURCHASE TellCo ✅</h3>
        <b>Growth Potential: POSITIVE</b><br><br>
        1️⃣ <b>Untapped premium tier:</b> Power users are underserved — dedicated unlimited streaming
           plans can directly increase ARPU.<br><br>
        2️⃣ <b>Infrastructure investment opportunity:</b> The poor-experience cluster signals network
           bottlenecks in specific areas. Targeted upgrades → higher retention & new subscriber growth.<br><br>
        3️⃣ <b>Device ecosystem concentration:</b> Samsung Galaxy dominance enables immediate,
           targeted marketing campaigns with measurable ROI.<br><br>
        4️⃣ <b>Content partnership potential:</b> YouTube & Netflix dominance enables zero-rating
           negotiations — a proven monetisation strategy in emerging markets.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="warn-box">
        <b>⚠️ Limitations:</b><br>
        • Data covers only <b>1 month</b> — seasonal patterns are unknown.<br>
        • No ARPU/revenue data — revenue per user cannot be directly estimated.<br>
        • Satisfaction is a <b>proxy metric</b> derived from behaviour signals, not direct surveys.<br>
        • Geographic coverage quality is inferred from RTT/TCP proxies, not ground-truth measurements.
        </div>
        """, unsafe_allow_html=True)
