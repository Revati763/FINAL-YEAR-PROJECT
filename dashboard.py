"""
dashboard.py — Job Automation Risk Assessment Dashboard (English)
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Job Automation Risk Dashboard",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
body {
    background-color: #07121F;
    color: #E2E8F0;
}
.stApp, .css-1y4p8pa, .css-18ni7ap {
    background-color: #07121F !important;
}
.block-container {
    padding-top: 1.5rem;
    background-color: #07121F;
    color: #E2E8F0;
}
.stMetric {
    background: #112A44;
    color: #E2E8F0;
    padding: 14px;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.35);
}
.stSidebar {
    background-color: #091726 !important;
    color: #E2E8F0;
}
h1, h2, h3, h4, h5, h6, p, span, label {
    color: #E2E8F0 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    fact_path  = Path("output/fact_job_risk_metrics.csv")
    job_path   = Path("output/dim_job_info.csv")
    skill_path = Path("output/dim_skill_set.csv")

    if not fact_path.exists():
        st.error("❌ CSV files not found in output/ folder. Please run  python main.py  first.")
        st.stop()

    fact   = pd.read_csv(fact_path)
    jobs   = pd.read_csv(job_path)
    skills = pd.read_csv(skill_path)

    df = fact.merge(jobs,   on="Job_ID", how="left")
    df = df.merge(skills, on="Job_ID", how="left")

    # Rename Risk_Score to Automation_Risk_Score to match dashboard references
    df = df.rename(columns={"Risk_Score": "Automation_Risk_Score"})

    return df

df = load_data()

# ── Skill Columns ─────────────────────────────────────────────────────────────
SKILL_COLS = [c for c in [
    "Emotional_Intelligence", "Complex_Problem_Solving",
    "AI_Tool_Proficiency", "Critical_Thinking",
    "Creativity", "Social_Perceptiveness", "Adaptability"
] if c in df.columns]

SKILL_LABELS = {
    "Emotional_Intelligence":  "Emotional Intelligence",
    "Complex_Problem_Solving": "Complex Problem Solving",
    "AI_Tool_Proficiency":     "AI Tool Proficiency",
    "Critical_Thinking":       "Critical Thinking",
    "Creativity":              "Creativity",
    "Social_Perceptiveness":   "Social Perceptiveness",
    "Adaptability":            "Adaptability",
}

SKILL_TIPS = {
    "Emotional_Intelligence":  "Take an Emotional Intelligence course on Coursera or LinkedIn Learning. Practice active listening and empathy in daily interactions.",
    "Complex_Problem_Solving": "Solve logic puzzles, case studies, and brain teasers. Read books on structured problem-solving frameworks.",
    "AI_Tool_Proficiency":     "Learn ChatGPT, GitHub Copilot, and other AI tools. Free tutorials are available on YouTube — search 'AI tools for beginners'.",
    "Critical_Thinking":       "Read news daily and form your own opinions. Always ask 'Why?' and 'What if?' before accepting any information.",
    "Creativity":              "Pick up a new hobby — design, writing, or coding. Challenge yourself with open-ended projects and creative exercises.",
    "Social_Perceptiveness":   "Join group discussions and team projects. Practice reading body language and understanding others' perspectives.",
    "Adaptability":            "Learn one new software or tool every month. Embrace change and volunteer for new responsibilities at work.",
}

THEME_BG = "#07121F"
THEME_PAPER = "#0F1F38"
THEME_CARD = "#112A44"
THEME_FONT = "#E2E8F0"
THEME_SUCCESS = "#2A9D8F"
THEME_WARNING = "#F4A261"
THEME_DANGER = "#E63946"
THEME_INFO = "#457B9D"
THEME_MUTED = "#94A3B8"


def apply_plotly_theme(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_BG,
        plot_bgcolor=THEME_BG,
        font=dict(color=THEME_FONT),
        legend=dict(font=dict(color=THEME_FONT), title_font=dict(color=THEME_FONT))
    )
    return fig


# ── Helper: Risk Color & Label ─────────────────────────────────────────────────
def risk_color_label(score):
    if score >= 70:   return THEME_DANGER, "🔴 HIGH RISK"
    elif score >= 40: return THEME_WARNING, "🟠 MEDIUM RISK"
    else:             return THEME_SUCCESS, "🟢 LOW RISK"

# ── Sidebar Navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Job Automation\n### Risk Dashboard")
    st.markdown("---")
    page = st.radio(
        "Navigate to",
        ["🏠 Job Risk Analyzer", "📊 Skill Recommender", "📈 Full Overview"]
    )
    st.markdown("---")
    st.markdown(f"**Total Jobs Loaded:** {len(df)}")
    st.markdown(f"**Avg Risk Score:** {df['Automation_Risk_Score'].mean():.1f} / 100")
    st.caption("v1.0 | O*NET Data + Random Forest ML")

job_names = sorted(df["Job_Title"].dropna().unique().tolist())

# Initialise shared variables to fix Pylance "undefined variable" warnings.
selected_name: str   = job_names[0] if job_names else ""
risk_score:    float = 0.0
resil:         float = 0.0
color:         str   = THEME_SUCCESS
label:         str   = "LOW RISK"


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — JOB RISK ANALYZER
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Job Risk Analyzer":

    st.title("🏠 Job Risk Analyzer")
    st.markdown("Select a job title below to see its **Automation Risk Score**, **Resiliency**, and key insights.")
    st.markdown("---")

    # ── Job Selection Dropdown ─────────────────────────────
    col_sel, col_badge = st.columns([2, 1])

    with col_sel:
        selected_name = st.selectbox(
            "🔍 Search and Select a Job Title",
            options=job_names,
            help="Type to search for any job — e.g. Accountant, Cashier, Software Engineer"
        )

    # Get data row for selected job
    row        = df[df["Job_Title"] == selected_name].iloc[0]
    risk_score = float(row["Automation_Risk_Score"])
    resil      = float(row["Resiliency_Score"])
    nvi        = float(row["Net_Vulnerability_Index"])
    sector     = str(row.get("Industry_Sector", "—"))
    wage       = row.get("Median_Annual_Wage_USD", 0)
    vuln       = str(row.get("Vulnerability_Label", "—"))
    risk_band  = str(row.get("Risk_Band", "—"))
    color, label = risk_color_label(risk_score)

    # Risk Badge
    with col_badge:
        st.markdown(f"""
        <div style='background:{color}; padding:18px; border-radius:14px;
                    text-align:center; margin-top:6px;
                    box-shadow: 0 4px 14px rgba(0,0,0,0.18)'>
            <div style='color:{THEME_FONT}; font-size:19px; font-weight:700'>{label}</div>
            <div style='color:{THEME_FONT}; font-size:40px; font-weight:900; line-height:1.1'>{risk_score:.1f}</div>
            <div style='color:{THEME_FONT}; font-size:13px; opacity:0.85'>out of 100</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Info Metric Cards ──────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏭 Industry Sector", sector)
    c2.metric("💰 Median Annual Wage", f"${int(wage):,}" if wage else "—")
    c3.metric("🛡️ Resiliency Score", f"{resil:.1f} / 100")
    c4.metric("⚠️ Vulnerability Status", vuln)

    st.markdown("---")

    # ── Gauge + Bar Charts ─────────────────────────────────
    g1, g2 = st.columns(2)

    with g1:
        st.subheader("📊 Automation Risk Gauge")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": selected_name, "font": {"size": 13}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar":  {"color": color, "thickness": 0.25},
                "steps": [
                    {"range": [0,  40], "color": "#0F2D4D"},
                    {"range": [40, 70], "color": "#193656"},
                    {"range": [70,100], "color": "#3D1A28"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 4},
                    "thickness": 0.75,
                    "value": risk_score
                }
            }
        ))
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            height=300,
            margin=dict(t=50, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with g2:
        st.subheader("⚖️ Risk vs Resiliency Comparison")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=["Automation Risk", "Resiliency Score"],
            y=[risk_score, resil],
            marker_color=[color, THEME_MUTED],
            text=[f"{risk_score:.1f}", f"{resil:.1f}"],
            textposition="outside",
            width=0.45
        ))
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            yaxis=dict(range=[0, 115], title="Score (0–100)"),
            height=300,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Net Vulnerability Index Box ────────────────────────
    st.markdown("---")
    nvi_color = THEME_DANGER if nvi > 0 else THEME_SUCCESS
    nvi_msg   = (
        "⚠️ <b>Automation risk exceeds resiliency</b> — this job is at significant risk."
        if nvi > 0 else
        "✅ <b>Resiliency exceeds automation risk</b> — this worker is in a relatively safe position."
    )
    st.markdown(f"""
    <div style='background:{THEME_CARD}; padding:18px; border-radius:12px;
                border-left:6px solid {nvi_color};
                box-shadow:0 2px 8px rgba(0,0,0,0.18)'>
        <b style='font-size:17px; color:{THEME_FONT}'>Net Vulnerability Index (NVI):
        <span style='color:{nvi_color}'> {nvi:+.1f}</span></b><br>
        <span style='color:#CBD5E1; font-size:14px'>
            Formula: Automation Risk ({risk_score:.1f}) − Resiliency ({resil:.1f}) = {nvi:+.1f}<br>
            {nvi_msg}
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Risk Level Explanation ─────────────────────────────
    st.subheader("📘 What do the Risk Levels mean?")
    r1, r2, r3 = st.columns(3)
    r1.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:10px; border-left:5px solid {THEME_SUCCESS}'>
        <b style='color:{THEME_FONT}'>🟢 LOW RISK (0 – 40)</b><br><br>
        <span style='color:#CBD5E1'>This job is difficult to automate.<br>
        The worker is currently safe from displacement.</span>
    </div>""", unsafe_allow_html=True)
    r2.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:10px; border-left:5px solid {THEME_WARNING}'>
        <b style='color:{THEME_FONT}'>🟠 MEDIUM RISK (40 – 70)</b><br><br>
        <span style='color:#CBD5E1'>Some tasks may be automated soon.<br>
        Upskilling is recommended now.</span>
    </div>""", unsafe_allow_html=True)
    r3.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:10px; border-left:5px solid {THEME_DANGER}'>
        <b style='color:{THEME_FONT}'>🔴 HIGH RISK (70 – 100)</b><br><br>
        <span style='color:#CBD5E1'>This job has a very high probability<br>
        of being automated in the near future.</span>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SKILL RECOMMENDER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Skill Recommender":

    st.title("📊 Skill Recommender")
    st.markdown("Select a job to see its skill profile and get **personalized learning recommendations**.")
    st.markdown("---")

    selected_name = st.selectbox(
        "🔍 Search and Select a Job Title",
        options=job_names,
        help="Type to search — e.g. Data Entry Clerk, Accountant, Financial Analyst"
    )

    row        = df[df["Job_Title"] == selected_name].iloc[0]
    risk_score = float(row["Automation_Risk_Score"])
    resil      = float(row["Resiliency_Score"])
    color, label = risk_color_label(risk_score)

    st.markdown(f"""
    <div style='background:{color}; padding:11px 22px; border-radius:9px;
                display:inline-block; margin-bottom:18px'>
        <b style='color:{THEME_FONT}; font-size:16px'>
            {selected_name} &nbsp;|&nbsp; {label} &nbsp;|&nbsp;
            Risk: {risk_score:.1f} / 100 &nbsp;|&nbsp; Resiliency: {resil:.1f} / 100
        </b>
    </div>
    """, unsafe_allow_html=True)

    # Build skill dataframe
    skill_data = [{
        "col":   c,
        "Skill": SKILL_LABELS.get(c, c.replace("_", " ")),
        "Score": round(float(row.get(c, 0)), 1)
    } for c in SKILL_COLS]
    skill_df   = pd.DataFrame(skill_data).sort_values("Score")
    avg_scores = {c: float(df[c].mean()) for c in SKILL_COLS}

    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("🕸️ Skill Radar Chart")
        labels = [SKILL_LABELS.get(c, c) for c in SKILL_COLS]
        job_v  = [float(row.get(c, 0)) for c in SKILL_COLS]
        avg_v  = [avg_scores[c]         for c in SKILL_COLS]

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=job_v + [job_v[0]], theta=labels + [labels[0]],
            fill="toself", name=selected_name,
            line_color=color, fillcolor=color, opacity=0.4
        ))
        fig_r.add_trace(go.Scatterpolar(
            r=avg_v + [avg_v[0]], theta=labels + [labels[0]],
            fill="toself", name="Dataset Average",
            line_color=THEME_INFO, fillcolor=THEME_INFO, opacity=0.2
        ))
        fig_r.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=THEME_MUTED)),
            showlegend=True, height=400,
            legend=dict(orientation="h", y=-0.18)
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with c_right:
        st.subheader("📊 Skill Score Breakdown")
        bar_colors = skill_df["Score"].apply(
            lambda x: THEME_SUCCESS if x >= 60 else (THEME_WARNING if x >= 35 else THEME_DANGER)
        ).tolist()
        fig_sb = go.Figure(go.Bar(
            x=skill_df["Score"],
            y=skill_df["Skill"],
            orientation="h",
            marker_color=bar_colors,
            text=skill_df["Score"].astype(str),
            textposition="outside"
        ))
        fig_sb.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            xaxis=dict(range=[0, 115], title="Score (0–100)", gridcolor=THEME_MUTED),
            yaxis=dict(tickfont=dict(color=THEME_FONT), titlefont=dict(color=THEME_FONT)),
            height=400,
            margin=dict(l=10, r=50, t=10, b=10),
            showlegend=False
        )
        st.plotly_chart(fig_sb, use_container_width=True)

    # ── Recommendations ────────────────────────────────────
    st.markdown("---")
    st.subheader("💡 Your Personalized Skill Recommendations")

    weak   = skill_df[skill_df["Score"] < 40]
    medium = skill_df[(skill_df["Score"] >= 40) & (skill_df["Score"] < 65)]
    strong = skill_df[skill_df["Score"] >= 65]

    if not weak.empty:
        st.markdown("#### 🔴 Urgent — Needs Immediate Improvement (Score < 40)")
        for _, r in weak.iterrows():
            st.markdown(f"""
                <div style='background:{THEME_CARD}; padding:14px; border-radius:10px;
                            margin:8px 0; border-left:5px solid {THEME_DANGER}'>
                    <b style='color:{THEME_FONT}'>❗ {r['Skill']} &nbsp; ({r['Score']:.0f} / 100)</b><br>
                    <span style='color:#CBD5E1'>{SKILL_TIPS.get(r['col'], 'Focus on improving this skill.')}</span>
                </div>""", unsafe_allow_html=True)

    if not medium.empty:
        st.markdown("#### 🟠 Moderate — Room for Improvement (Score 40–65)")
        for _, r in medium.iterrows():
            st.markdown(f"""
            <div style='background:{THEME_CARD}; padding:14px; border-radius:10px;
                        margin:8px 0; border-left:5px solid {THEME_WARNING}'>
                <b style='color:{THEME_FONT}'>⚡ {r['Skill']} &nbsp; ({r['Score']:.0f} / 100)</b><br>
                <span style='color:#CBD5E1'>{SKILL_TIPS.get(r['col'], 'Polish this skill further.')}</span>
            </div>""", unsafe_allow_html=True)

    if not strong.empty:
        names = ", ".join(strong["Skill"].tolist())
        st.markdown(f"""
        <div style='background:{THEME_CARD}; padding:14px; border-radius:10px;
                    margin:8px 0; border-left:5px solid {THEME_SUCCESS}'>
            <b style='color:{THEME_FONT}'>✅ Your Strengths (Score &gt; 65)</b><br>""")
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — FULL OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Full Overview":

    st.title("📈 Full Overview — All Jobs")
    st.markdown("A complete snapshot of automation risk across all jobs and sectors.")
    st.markdown("---")

    # ── KPI Cards ──────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📋 Total Jobs Analyzed",   len(df))
    k2.metric("⚡ Average Risk Score",    f"{df['Automation_Risk_Score'].mean():.1f} / 100")
    k3.metric("🛡️ Average Resiliency",   f"{df['Resiliency_Score'].mean():.1f} / 100")
    k4.metric("🚨 Critical Risk Jobs",    int((df["Risk_Band"] == "Critical").sum()))

    st.markdown("---")
    col1, col2 = st.columns(2)

    # ── Pie Chart ──────────────────────────────────────────
    with col1:
        st.subheader("🥧 Risk Band Distribution")
        band_df = df["Risk_Band"].value_counts().reset_index()
        band_df.columns = ["Risk Band", "Number of Jobs"]
        fig_pie = px.pie(
            band_df,
            names="Risk Band",
            values="Number of Jobs",
            color="Risk Band",
            color_discrete_map={
                "Critical": THEME_DANGER,
                "High":     THEME_WARNING,
                "Medium":   THEME_SUCCESS,
                "Low":      THEME_INFO
            },
            hole=0.42
        )
        fig_pie.update_traces(textinfo="label+percent", textfont_size=13)
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            height=370,
            margin=dict(t=20, b=30)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Sector Bar Chart ───────────────────────────────────
    with col2:
        st.subheader("🏭 Average Risk by Industry Sector")
        sector_df = (
            df.groupby("Industry_Sector")["Automation_Risk_Score"]
            .mean()
            .reset_index()
            .sort_values("Automation_Risk_Score", ascending=True)
            .rename(columns={
                "Industry_Sector":       "Sector",
                "Automation_Risk_Score": "Avg Risk Score"
            })
        )
        fig_sec = px.bar(
            sector_df,
            x="Avg Risk Score",
            y="Sector",
            orientation="h",
            color="Avg Risk Score",
            color_continuous_scale=[THEME_SUCCESS, THEME_WARNING, THEME_DANGER],
            range_color=[0, 100],
            text=sector_df["Avg Risk Score"].round(1)
        )
        fig_sec.update_traces(textposition="outside")
        fig_sec.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME_BG,
            plot_bgcolor=THEME_BG,
            font_color=THEME_FONT,
            height=370,
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=60)
        )
        st.plotly_chart(fig_sec, use_container_width=True)

    st.markdown("---")

    # ── Scatter Plot ───────────────────────────────────────
    st.subheader("🔵 Risk vs Resiliency — All Jobs")
    scatter_df = df[[
        "Job_Title", "Automation_Risk_Score", "Resiliency_Score",
        "Risk_Band", "Industry_Sector", "Net_Vulnerability_Index"
    ]].dropna()

    fig_sc = px.scatter(
        scatter_df,
        x="Automation_Risk_Score",
        y="Resiliency_Score",
        color="Risk_Band",
        hover_name="Job_Title",
        hover_data={
            "Industry_Sector":         True,
            "Net_Vulnerability_Index": True,
            "Risk_Band":               False
        },
        color_discrete_map={
            "Critical": THEME_DANGER,
            "High":     THEME_WARNING,
            "Medium":   THEME_SUCCESS,
            "Low":      THEME_INFO
        },
        height=460,
        labels={
            "Automation_Risk_Score":   "Automation Risk Score →",
            "Resiliency_Score":        "← Resiliency Score",
            "Industry_Sector":         "Sector",
            "Net_Vulnerability_Index": "NVI"
        }
    )
    fig_sc.add_vline(x=50, line_dash="dash", line_color=THEME_MUTED, opacity=0.6,
                     annotation_text="Risk = 50", annotation_position="top")
    fig_sc.add_hline(y=50, line_dash="dash", line_color=THEME_MUTED, opacity=0.6,
                     annotation_text="Resilience = 50", annotation_position="right")
    fig_sc.update_traces(marker=dict(size=9, opacity=0.82))
    fig_sc.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_BG,
        plot_bgcolor=THEME_BG,
        font_color=THEME_FONT,
        legend=dict(title="Risk Band", orientation="h", y=-0.15)
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("---")

    # ── Top 10 Table ───────────────────────────────────────
    st.subheader("🚨 Top 10 Most Vulnerable Jobs")
    top10 = (
        df.nlargest(10, "Net_Vulnerability_Index")[[
            "Job_Title", "Industry_Sector",
            "Automation_Risk_Score", "Resiliency_Score",
            "Net_Vulnerability_Index", "Risk_Band"
        ]]
        .reset_index(drop=True)
        .rename(columns={
            "Job_Title":               "Job Title",
            "Industry_Sector":         "Sector",
            "Automation_Risk_Score":   "Risk Score",
            "Resiliency_Score":        "Resiliency Score",
            "Net_Vulnerability_Index": "NVI",
            "Risk_Band":               "Risk Level"
        })
    )
    top10.index = top10.index + 1

    def highlight_band(val):
        colors = {
            "Critical": f"background-color:{THEME_DANGER}; color:{THEME_DANGER}; font-weight:bold",
            "High":     f"background-color:{THEME_WARNING}; color:{THEME_WARNING}; font-weight:bold",
            "Medium":   f"background-color:{THEME_INFO}; color:{THEME_SUCCESS}",
            "Low":      "background-color:#0D283E; color:#8AC7FF"
        }
        return colors.get(val, "")

    st.dataframe(
        top10.style
             .applymap(highlight_band, subset=["Risk Level"])
             .format({"Risk Score": "{:.1f}", "Resiliency Score": "{:.1f}", "NVI": "{:+.1f}"}),
        use_container_width=True,
        height=390
    )

    st.markdown("---")

    # ── Summary Cards ──────────────────────────────────────
    st.subheader("📌 Key Takeaways")
    total    = len(df)
    high_pct = round((df["Automation_Risk_Score"] >= 70).sum() / total * 100, 1)
    low_pct  = round((df["Automation_Risk_Score"] < 40).sum()  / total * 100, 1)
    top_sec  = df.groupby("Industry_Sector")["Automation_Risk_Score"].mean().idxmax()
    safe_sec = df.groupby("Industry_Sector")["Automation_Risk_Score"].mean().idxmin()

    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:12px;
                border-left:5px solid {THEME_DANGER}; box-shadow:0 2px 8px rgba(0,0,0,0.18)'>
        <b style='font-size:28px; color:{THEME_DANGER}'>{high_pct}%</b><br>
        <span style='color:#CBD5E1'>of jobs are at <b>High Risk</b></span>
    </div>""", unsafe_allow_html=True)
    s2.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:12px;
                border-left:5px solid {THEME_SUCCESS}; box-shadow:0 2px 8px rgba(0,0,0,0.18)'>
        <b style='font-size:28px; color:{THEME_SUCCESS}'>{low_pct}%</b><br>
        <span style='color:#CBD5E1'>of jobs are currently <b>Safe</b></span>
    </div>""", unsafe_allow_html=True)
    s3.markdown(f"""
    <div style='background:{THEME_CARD}; padding:16px; border-radius:12px;
                border-left:5px solid {THEME_DANGER}; box-shadow:0 2px 8px rgba(0,0,0,0.18)'>
        <b style='font-size:17px; color:{THEME_DANGER}'>{top_sec}</b><br>
        <span style='color:#CBD5E1'>Most <b>At-Risk</b> Sector</span>
    </div>""", unsafe_allow_html=True)
    s4.markdown(f"""
    <div style='background:white; padding:16px; border-radius:12px;
                border-left:5px solid #2A9D8F; box-shadow:0 2px 8px rgba(0,0,0,0.06)'>
        <b style='font-size:17px; color:#2A9D8F'>{safe_sec}</b><br>
        <span>Most <b>Resilient</b> Sector</span>
    </div>""", unsafe_allow_html=True)