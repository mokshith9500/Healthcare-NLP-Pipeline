"""
ClinsightAI — Production Dashboard
NLP-Based Healthcare Review Intelligence Platform
Hackathon Winner — CU Boulder DASA
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinsightAI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0a0f1e;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Hero */
.hero-bar {
    background: linear-gradient(135deg, #0f1729 0%, #0d2137 50%, #0f1729 100%);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero-bar::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #38bdf8);
}
.hero-title {
    font-size: 28px;
    font-weight: 700;
    color: #f0f9ff;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 4px;
    font-family: 'DM Mono', monospace;
}
.badge-row {
    display: flex;
    gap: 8px;
    margin-top: 14px;
    flex-wrap: wrap;
}
.badge {
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.3);
    color: #38bdf8;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-green {
    background: rgba(34,197,94,0.12);
    border-color: rgba(34,197,94,0.3);
    color: #22c55e;
}
.badge-purple {
    background: rgba(129,140,248,0.12);
    border-color: rgba(129,140,248,0.3);
    color: #818cf8;
}

/* Metric Cards */
.metric-card {
    background: #0d1424;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 20px 22px;
    transition: border-color 0.2s;
}
.metric-card:hover {
    border-color: rgba(56,189,248,0.3);
}
.metric-label {
    font-size: 11px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
}
.metric-value {
    font-size: 36px;
    font-weight: 700;
    color: #f0f9ff;
    line-height: 1;
}
.metric-delta {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 6px;
}

/* Risk Cards */
.risk-card {
    background: #0d1424;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 20px;
    height: 100%;
    transition: all 0.2s;
}
.risk-card.systemic {
    border-color: rgba(239,68,68,0.4);
    background: linear-gradient(135deg, #0d1424, #1a0d0d);
}
.risk-card.moderate {
    border-color: rgba(245,158,11,0.3);
}
.risk-card.low {
    border-color: rgba(34,197,94,0.3);
}
.risk-title {
    font-size: 16px;
    font-weight: 600;
    color: #f0f9ff;
    margin-bottom: 4px;
}
.risk-sub {
    font-size: 12px;
    color: #64748b;
    margin-bottom: 14px;
    font-family: 'DM Mono', monospace;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    margin-top: 8px;
    align-items: center;
}
.stat-key {
    font-size: 11px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.stat-val {
    font-size: 14px;
    font-weight: 600;
    color: #e2e8f0;
    font-family: 'DM Mono', monospace;
}
.stat-val.negative { color: #ef4444; }
.stat-val.positive { color: #22c55e; }

/* Section Headers */
.section-header {
    font-size: 18px;
    font-weight: 700;
    color: #f0f9ff;
    letter-spacing: -0.3px;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 20px;
}
.section-caption {
    font-size: 13px;
    color: #64748b;
    font-family: 'DM Mono', monospace;
    margin-top: -14px;
    margin-bottom: 18px;
}

/* Evidence quotes */
.quote-card {
    background: rgba(56,189,248,0.05);
    border-left: 3px solid #38bdf8;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin: 8px 0;
    font-size: 13px;
    color: #cbd5e1;
    font-style: italic;
}

/* KPI items */
.kpi-item {
    background: rgba(129,140,248,0.08);
    border: 1px solid rgba(129,140,248,0.2);
    border-radius: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 13px;
    color: #a5b4fc;
    font-family: 'DM Mono', monospace;
}

/* RAG chat */
.chat-bubble-user {
    background: rgba(56,189,248,0.1);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 12px 12px 0 12px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e0f2fe;
    font-size: 14px;
    text-align: right;
}
.chat-bubble-ai {
    background: #0d1424;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px 12px 12px 0;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e2e8f0;
    font-size: 14px;
}

/* Divider */
.divider {
    border: none;
    height: 1px;
    background: rgba(255,255,255,0.07);
    margin: 28px 0;
}

/* Scrollable table override */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* Override default Streamlit metric */
[data-testid="metric-container"] {
    background: #0d1424;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 16px 20px;
}
</style>
""", unsafe_allow_html=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "outputs" / "clinsightai_report.json"
EXEC_PATH = ROOT / "outputs" / "executive_summary.txt"
KEYWORDS_PATH = ROOT / "outputs" / "keywords_map.json"

# ── Load Report ───────────────────────────────────────────────────────────────
@st.cache_data
def load_report():
    if not REPORT_PATH.exists():
        return None
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    theme_df = pd.DataFrame(report["theme_analysis"])
    roadmap_df = pd.DataFrame(report["improvement_roadmap"])

    # Load keywords
    if KEYWORDS_PATH.exists():
        kw_map = json.loads(KEYWORDS_PATH.read_text())
        kw_df = pd.DataFrame(list(kw_map.items()), columns=["cluster_id", "top_keywords"])
        kw_df["cluster_id"] = kw_df["cluster_id"].astype(int)
        theme_df = theme_df.merge(kw_df, on="cluster_id", how="left")
    else:
        theme_df["top_keywords"] = ""

    return report, theme_df, roadmap_df


# ── Check for report ──────────────────────────────────────────────────────────
result = load_report()
if result is None:
    st.markdown("""
    <div class="hero-bar">
        <p class="hero-title">🏥 ClinsightAI</p>
        <p class="hero-sub">Pipeline not yet run</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("No report found at `outputs/clinsightai_report.json`")
    st.info("Run the pipeline first: `python run_pipeline.py`")
    st.stop()

report, theme_df, roadmap_df = result
summary = report["clinic_summary"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.caption("Adjust analysis parameters")

    st.markdown("---")
    st.markdown("**Roadmap Filter**")
    effort_filter = st.selectbox(
        "Effort bucket",
        ["All", "Quick win", "High-effort improvement", "Reinforce & monitor"],
        label_visibility="collapsed"
    )

    st.markdown("**Theme Filter**")
    min_freq = st.slider("Min frequency (%)", 0.0, 30.0, 0.0, 0.5)
    only_negative = st.checkbox("Negative drivers only", value=False)

    st.markdown("---")
    st.markdown("**Systemic Risk Definition**")
    st.caption("A theme is systemic if it meets BOTH thresholds")
    sys_freq = st.slider("Frequency threshold (%)", 0.0, 25.0, 10.0, 0.5)
    sys_impact = st.slider("|Impact| threshold", 0.0, 2.0, 0.4, 0.05)

    st.markdown("---")
    st.markdown("**About**")
    st.caption(
        "ClinsightAI won 1st place at the CU Boulder DASA Hackathon. "
        "Built with Sentence-BERT, HDBSCAN, FAISS, LangChain, and Claude."
    )

# ── Apply Filters ─────────────────────────────────────────────────────────────
filtered_df = theme_df.copy()
filtered_df = filtered_df[filtered_df["frequency_percentage"] >= min_freq]
if only_negative:
    filtered_df = filtered_df[filtered_df["rating_impact"] < 0]

filtered_df["systemic_flag"] = (
    (filtered_df["frequency_percentage"] > sys_freq) &
    (filtered_df["rating_impact"].abs() > sys_impact)
)

# ── Hero ──────────────────────────────────────────────────────────────────────
model_perf = summary.get("model_performance", {})
acc_str = f"{model_perf.get('accuracy', 0)*100:.1f}% RF accuracy" if model_perf else ""

st.markdown(f"""
<div class="hero-bar">
  <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
    <div>
      <p class="hero-title">🏥 ClinsightAI — Review Intelligence</p>
      <p class="hero-sub">Sentence-BERT + HDBSCAN + FAISS + Claude RAG · {summary.get('total_reviews_analyzed', 0):,} reviews analyzed</p>
      <div class="badge-row">
        <span class="badge">🏆 Hackathon Winner</span>
        <span class="badge badge-green">Responsible AI</span>
        <span class="badge badge-purple">Production RAG</span>
        <span class="badge">{acc_str}</span>
      </div>
    </div>
    <div style="text-align:right; color:#475569; font-size:12px; font-family:'DM Mono',monospace;">
      {summary.get('themes_discovered', 0)} themes discovered<br>
      {summary.get('total_reviews_analyzed', 0):,} reviews processed<br>
      Overall: {summary.get('overall_rating_mean', 0)}/5 ⭐
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPI Row ───────────────────────────────────────────────────────────────────
risks = summary.get("primary_risk_themes", [])
drivers = summary.get("primary_growth_drivers", [])
neg_share = (theme_df["rating_impact"] < 0).mean()
systemic_count = filtered_df["systemic_flag"].sum()

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Overall Rating", f"{summary['overall_rating_mean']}/5 ⭐")
with col2:
    st.metric("Total Reviews", f"{summary.get('total_reviews_analyzed', 0):,}")
with col3:
    st.metric("Themes Found", summary.get("themes_discovered", 0))
with col4:
    st.metric("Risk Themes", f"{len(risks)} identified", delta=f"{int(neg_share*100)}% negative")
with col5:
    st.metric("Systemic Issues", int(systemic_count), delta="needs immediate action" if systemic_count > 0 else "none critical")

# ── Risk Snapshot ─────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">🚨 Risk Snapshot — Top 3 Threats</p>', unsafe_allow_html=True)
st.markdown('<p class="section-caption">Ranked by risk score = frequency × |rating impact| × ML importance</p>', unsafe_allow_html=True)

top3 = filtered_df.sort_values("risk_score", ascending=False).head(3)

if len(top3) > 0:
    cols = st.columns(3)
    for i, (_, row) in enumerate(top3.iterrows()):
        with cols[i]:
            is_systemic = bool(row.get("systemic_flag", False))
            risk_class = "systemic" if is_systemic else ("moderate" if row["risk_score"] > 0.05 else "low")
            badge_text = "⚠ SYSTEMIC" if is_systemic else "● Monitored"
            impact_class = "negative" if row["rating_impact"] < 0 else "positive"
            impact_sign = "+" if row["rating_impact"] >= 0 else ""

            st.markdown(f"""
            <div class="risk-card {risk_class}">
                <div class="risk-title">{row['theme']}</div>
                <div class="risk-sub">{badge_text} · Cluster {row['cluster_id']}</div>
                <div class="stat-row">
                    <span class="stat-key">Risk Score</span>
                    <span class="stat-val">{row['risk_score']:.4f}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-key">Frequency</span>
                    <span class="stat-val">{row['frequency_percentage']:.1f}% of reviews</span>
                </div>
                <div class="stat-row">
                    <span class="stat-key">Rating Impact</span>
                    <span class="stat-val {impact_class}">{impact_sign}{row['rating_impact']:.2f} ⭐</span>
                </div>
                <div class="stat-row">
                    <span class="stat-key">ML Importance</span>
                    <span class="stat-val">{row.get('ml_importance', 0):.4f}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-key">Confidence</span>
                    <span class="stat-val">{row['confidence_score']:.1%}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ── Risk Quadrant Map ─────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">📊 Risk Quadrant Map</p>', unsafe_allow_html=True)
st.markdown('<p class="section-caption">Top-right = high frequency + high risk = fix immediately · Size = review count</p>', unsafe_allow_html=True)

plot_df = filtered_df.copy()
plot_df["Risk Level"] = plot_df["systemic_flag"].map(
    {True: "Systemic", False: "Monitored"}
)
plot_df["Impact Direction"] = plot_df["rating_impact"].apply(
    lambda x: "Negative" if x < 0 else "Positive"
)

color_map = {
    "Systemic": "#ef4444",
    "Monitored": "#f59e0b",
}

fig = go.Figure()

for risk_level, color in color_map.items():
    subset = plot_df[plot_df["Risk Level"] == risk_level]
    if len(subset) == 0:
        continue
    fig.add_trace(go.Scatter(
        x=subset["frequency_percentage"],
        y=subset["risk_score"],
        mode="markers+text",
        name=risk_level,
        marker=dict(
            size=subset["review_count"].apply(lambda x: max(12, min(40, x / 20))),
            color=color,
            opacity=0.85,
            line=dict(width=1.5, color="rgba(255,255,255,0.3)")
        ),
        text=subset["theme"].apply(lambda t: t.split("&")[0].strip()[:15]),
        textposition="top center",
        textfont=dict(size=10, color="#94a3b8"),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Frequency: %{x:.1f}%<br>"
            "Risk Score: %{y:.4f}<br>"
            "<extra></extra>"
        ),
        customdata=subset["theme"],
    ))

# Quadrant lines
fig.add_vline(x=sys_freq, line_dash="dash", line_color="rgba(148,163,184,0.3)", line_width=1)
fig.add_hline(y=float(plot_df["risk_score"].median()) if len(plot_df) > 0 else 0,
              line_dash="dash", line_color="rgba(148,163,184,0.3)", line_width=1)

fig.update_layout(
    plot_bgcolor="#0a0f1e",
    paper_bgcolor="#0a0f1e",
    font=dict(color="#94a3b8", family="DM Sans"),
    xaxis=dict(
        title="Frequency (% of reviews)",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
        color="#64748b",
        title_font=dict(size=12),
    ),
    yaxis=dict(
        title="Risk Score",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
        color="#64748b",
        title_font=dict(size=12),
    ),
    legend=dict(
        bgcolor="rgba(13,20,36,0.8)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
        font=dict(size=12),
    ),
    height=480,
    margin=dict(l=20, r=20, t=20, b=20),
    annotations=[
        dict(x=0.97, y=0.97, xref="paper", yref="paper",
             text="⚠ ACT NOW", showarrow=False,
             font=dict(color="#ef4444", size=11)),
        dict(x=0.03, y=0.03, xref="paper", yref="paper",
             text="✓ MONITOR", showarrow=False,
             font=dict(color="#22c55e", size=11)),
    ]
)
st.plotly_chart(fig, use_container_width=True)

# ── Risk Table ────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">📋 Full Risk & Impact Table</p>', unsafe_allow_html=True)

display_cols = [
    "systemic_flag", "theme", "frequency_percentage", "review_count",
    "average_rating", "rating_impact", "ml_importance", "risk_score", "confidence_score"
]
available_cols = [c for c in display_cols if c in filtered_df.columns]

table_df = filtered_df[available_cols].sort_values("risk_score", ascending=False).copy()
table_df.columns = [c.replace("_", " ").title() for c in table_df.columns]

st.dataframe(
    table_df,
    use_container_width=True,
    height=350,
    column_config={
        "Systemic Flag": st.column_config.CheckboxColumn("Systemic"),
        "Frequency Percentage": st.column_config.NumberColumn("Freq %", format="%.1f%%"),
        "Rating Impact": st.column_config.NumberColumn("Rating Impact", format="%+.3f"),
        "Risk Score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=1, format="%.4f"),
        "Confidence Score": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.1%"),
    }
)

# ── Theme Drill-Down ──────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">🔍 Theme Drill-Down</p>', unsafe_allow_html=True)
st.markdown('<p class="section-caption">Select any theme to see evidence, KPIs, and Claude-generated insight</p>', unsafe_allow_html=True)

themes_available = filtered_df["theme"].tolist()
if not themes_available:
    st.warning("No themes match filters. Adjust sidebar controls.")
    st.stop()

selected_theme = st.selectbox("Select theme", themes_available, index=0, label_visibility="collapsed")
row = filtered_df[filtered_df["theme"] == selected_theme].iloc[0].to_dict()

left, right = st.columns([1, 1], gap="large")

with left:
    is_systemic = bool(row.get("systemic_flag", False))
    if is_systemic:
        st.error(f"⚠ **SYSTEMIC ISSUE** — {selected_theme}")
        st.caption("Meets both frequency and impact thresholds. Requires immediate operational action.")
    else:
        st.info(f"ℹ **Monitored Theme** — {selected_theme}")

    # Metrics
    impact = row.get("rating_impact", 0)
    impact_color = "🔴" if impact < -0.5 else ("🟡" if impact < 0 else "🟢")

    cols = st.columns(2)
    cols[0].metric("Frequency", f"{row.get('frequency_percentage', 0):.1f}%")
    cols[1].metric("Avg Rating", f"{row.get('average_rating', 0):.2f}/5")
    cols2 = st.columns(2)
    cols2[0].metric("Rating Impact", f"{impact:+.3f} ⭐")
    cols2[1].metric("Risk Score", f"{row.get('risk_score', 0):.4f}")

    st.markdown("**Why ClinsightAI identified this theme:**")
    st.markdown(f"<div class='chat-bubble-ai'>{row.get('why_identified', 'N/A')}</div>",
                unsafe_allow_html=True)

    st.markdown("**Top Keywords:**")
    keywords = str(row.get("top_keywords", "")).split(", ")
    kw_html = " ".join(f"<span class='badge'>{k}</span>" for k in keywords[:8] if k)
    st.markdown(f"<div class='badge-row'>{kw_html}</div>", unsafe_allow_html=True)

with right:
    st.markdown("**Patient Evidence (real quotes):**")
    for sample in row.get("evidence_samples", [])[:3]:
        st.markdown(f"<div class='quote-card'>❝ {sample} ❞</div>", unsafe_allow_html=True)

    st.markdown("**KPIs to Track Improvement:**")
    for kpi in row.get("suggested_kpis", []):
        st.markdown(f"<div class='kpi-item'>📊 {kpi}</div>", unsafe_allow_html=True)

# ── Claude RAG Q&A ────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">🤖 Ask Claude — RAG-Powered Insights</p>', unsafe_allow_html=True)
st.markdown('<p class="section-caption">Ask any question. Claude retrieves relevant patient reviews and answers with evidence.</p>', unsafe_allow_html=True)

# Check API key
api_key = os.getenv("ANTHROPIC_API_KEY", "")
if not api_key:
    st.warning(
        "⚠ Set `ANTHROPIC_API_KEY` in your `.env` file to enable Claude Q&A. "
        "Get a free key at [console.anthropic.com](https://console.anthropic.com)."
    )
else:
    # Suggested questions
    suggested = [
        "Why are patients giving low ratings for wait times?",
        "What are patients saying about billing problems?",
        "Which aspects of care are patients most satisfied with?",
        "What is the single most impactful change we could make?",
    ]

    st.markdown("**Quick questions:**")
    q_cols = st.columns(2)
    for i, q in enumerate(suggested):
        if q_cols[i % 2].button(q, key=f"q_{i}", use_container_width=True):
            st.session_state["rag_question"] = q

    # Manual input
    user_q = st.text_input(
        "Or ask your own question:",
        value=st.session_state.get("rag_question", ""),
        placeholder="e.g. What do patients say about the emergency room experience?",
        label_visibility="visible"
    )

    if st.button("🔍 Get Insight", type="primary") and user_q.strip():
        with st.spinner("Retrieving relevant reviews and generating insight..."):
            try:
                sys.path.insert(0, str(ROOT))
                from pipeline.rag_engine import get_rag_engine
                rag = get_rag_engine()
                answer = rag.answer(user_q, theme_context=f"Focus on: {selected_theme}")

                st.markdown(f"<div class='chat-bubble-user'>{user_q}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='chat-bubble-ai'>{answer}</div>", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"RAG error: {e}")
                st.caption("Make sure the pipeline has been run and ANTHROPIC_API_KEY is set.")

# ── Improvement Roadmap ───────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">🗺 Improvement Roadmap</p>', unsafe_allow_html=True)

roadmap_show = roadmap_df.copy()
if effort_filter != "All":
    roadmap_show = roadmap_show[roadmap_show["effort_bucket"] == effort_filter]

roadmap_show = roadmap_show.sort_values("priority")

# Color-coded effort badges
effort_colors = {
    "Quick win": "#22c55e",
    "High-effort improvement": "#ef4444",
    "Reinforce & monitor": "#38bdf8",
}

for _, r in roadmap_show.iterrows():
    effort = r.get("effort_bucket", "")
    color = effort_colors.get(effort, "#94a3b8")
    lift = r.get("expected_rating_lift", 0)

    with st.expander(
        f"Priority {int(r['priority'])}: {r['theme']} "
        f"| {effort} | +{lift:.3f}⭐ lift"
    ):
        st.markdown(r.get("recommendation", ""))

        st.markdown("**KPIs to track:**")
        for kpi in r.get("kpis_to_track", []):
            st.checkbox(kpi, key=f"kpi_{r['theme']}_{kpi}")

# ── Rating Impact Bar Chart ───────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">📈 Rating Impact by Theme</p>', unsafe_allow_html=True)

impact_df = filtered_df.sort_values("rating_impact").copy()
impact_df["color"] = impact_df["rating_impact"].apply(
    lambda x: "#ef4444" if x < -0.3 else ("#f59e0b" if x < 0 else "#22c55e")
)

fig2 = go.Figure(go.Bar(
    x=impact_df["rating_impact"],
    y=impact_df["theme"],
    orientation="h",
    marker_color=impact_df["color"],
    marker_line=dict(width=0),
    hovertemplate="<b>%{y}</b><br>Impact: %{x:+.3f}⭐<extra></extra>",
))
fig2.update_layout(
    plot_bgcolor="#0a0f1e",
    paper_bgcolor="#0a0f1e",
    font=dict(color="#94a3b8", family="DM Sans"),
    xaxis=dict(
        title="Rating Impact vs Overall Average",
        gridcolor="rgba(255,255,255,0.05)",
        zeroline=True,
        zerolinecolor="rgba(255,255,255,0.2)",
        zerolinewidth=2,
        color="#64748b",
    ),
    yaxis=dict(color="#94a3b8"),
    height=max(300, len(impact_df) * 40),
    margin=dict(l=20, r=20, t=10, b=20),
)
st.plotly_chart(fig2, use_container_width=True)

# ── Export ────────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">💾 Export</p>', unsafe_allow_html=True)

ec1, ec2, ec3 = st.columns(3)
with ec1:
    st.download_button(
        "📥 Download Full JSON Report",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name="clinsightai_report.json",
        mime="application/json",
        use_container_width=True,
    )
with ec2:
    if EXEC_PATH.exists():
        st.download_button(
            "📄 Executive Summary (TXT)",
            data=EXEC_PATH.read_text(encoding="utf-8"),
            file_name="executive_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.button("📄 Executive Summary — Run pipeline first", disabled=True, use_container_width=True)
with ec3:
    csv_export = filtered_df[[c for c in display_cols if c in filtered_df.columns]].to_csv(index=False)
    st.download_button(
        "📊 Theme Analysis (CSV)",
        data=csv_export,
        file_name="clinsightai_themes.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="divider"></div>
<div style="text-align:center; color:#334155; font-size:12px; font-family:'DM Mono',monospace; padding:8px;">
  ClinsightAI · Sentence-BERT + HDBSCAN + FAISS + Claude · 🏆 CU Boulder DASA Hackathon Winner
</div>
""", unsafe_allow_html=True)
