"""
dashboard.py — Job Automation Risk Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Job Automation Risk Dashboard",
    page_icon="🤖",
    layout="wide"
)
st.markdown("""
<style>
.block-container { padding-top: 1.5rem; }
.stMetric {
    background: white;
    padding: 14px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)


# ── Load Data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    fact_path  = Path("output/fact_job_risk_metrics.csv")
    job_path   = Path("output/dim_job_info.csv")
    skill_path = Path("output/dim_skill_set.csv")

    if not fact_path.exists():
        st.error("❌ CSV files not found in output/ folder. Please run  python main.py  first.")
        st.stop()

    fact  = pd.read_csv(fact_path)
    jobs  = pd.read_csv(job_path)
    skills = pd.read_csv(skill_path)

    # Merge all on Job_ID
    df = fact.merge(jobs,   on="Job_ID", how="left")
    df = df.merge(skills, on="Job_ID", how="left")

    # Rename Risk_Score to Automation_Risk_Score to match dashboard references
    df = df.rename(columns={"Risk_Score": "Automation_Risk_Score"})

    return df

df = load_data()

# ── Skill columns list ────────────────────────────────────
SKILL_COLS = [
    "Emotional_Intelligence",
    "Complex_Problem_Solving",
    "AI_Tool_Proficiency",
    "Critical_Thinking",
    "Creativity",
    "Social_Perceptiveness",
    "Adaptability"
]
SKILL_COLS = [c for c in SKILL_COLS if c in df.columns]

# ── Risk Color Helper ─────────────────────────────────────
def risk_color(score):
    if score >= 70:
        return "#E63946", "🔴 HIGH RISK"
    elif score >= 40:
        return "#F4A261", "🟠 MEDIUM RISK"
    else:
        return "#2A9D8F", "🟢 LOW RISK"

# ── Sidebar Navigation ────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/robot.png", width=80)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Page Select",
    ["🏠 Job Risk Analyzer", "📊 Skill Recommender", "📈 Full Overview"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Job Automation Risk System v1.0")

job_names = sorted(df["Job_Title"].dropna().unique().tolist())

# ════════════════════════════════════════════════════════════
# PAGE 1 — JOB RISK ANALYZER
# ════════════════════════════════════════════════════════════
if page == "🏠 Job Risk Analyzer":

    st.title("🏠 Job Risk Analyzer")
    st.markdown("Select a job title below to see its **Automation Risk Score**, **Resiliency**, and key insights")
    st.markdown("---")

    # ── Job Selection by NAME (not ID) ──
    col1, col2 = st.columns([2, 1])

    with col1:
        selected_name = st.selectbox(
            "🔍Search and Select a Job Title",
            options=job_names,
            index=0
        )

    # Get selected job row
    row = df[df["Job_Title"] == selected_name].iloc[0]
    risk_score    = float(row.get("Automation_Risk_Score", 0))
    resil_score   = float(row.get("Resiliency_Score", 0))
    nvi           = float(row.get("Net_Vulnerability_Index", 0))
    risk_band     = row.get("Risk_Band", "Unknown")
    sector        = row.get("Industry_Sector", "Unknown")
    wage          = row.get("Median_Annual_Wage_USD", 0)
    vuln_label    = row.get("Vulnerability_Label", "Unknown")

    color, label = risk_color(risk_score)

    with col2:
        st.markdown(f"""
        <div style='background-color:{color};padding:18px;border-radius:12px;text-align:center;margin-top:8px'>
            <h2 style='color:white;margin:0'>{label}</h2>
            <h1 style='color:white;margin:0'>{risk_score:.1f} / 100</h1>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Job Info Cards ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏭 Sector", sector)
    c2.metric("💰 Median Wage", f"${int(wage):,}" if wage else "N/A")
    c3.metric("🛡️ Resiliency Score", f"{resil_score:.1f}")
    c4.metric("⚠️ Vulnerability", vuln_label)

    st.markdown("---")

    # ── Risk Gauge ──
    col_g, col_b = st.columns(2)

    with col_g:
        st.subheader("Automation Risk Gauge")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_score,
            title={"text": selected_name, "font": {"size": 14}},
            delta={"reference": 50, "increasing": {"color": "#E63946"}, "decreasing": {"color": "#2A9D8F"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40],  "color": "#d4edda"},
                    {"range": [40, 70], "color": "#fff3cd"},
                    {"range": [70, 100],"color": "#f8d7da"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": risk_score
                }
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=40, b=0))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_b:
        st.subheader("Risk vs Resiliency")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=["Automation Risk", "Resiliency Score"],
            y=[risk_score, resil_score],
            marker_color=[color, "#457B9D"],
            text=[f"{risk_score:.1f}", f"{resil_score:.1f}"],
            textposition="outside"
        ))
        fig_bar.update_layout(
            yaxis_range=[0, 110],
            height=280,
            margin=dict(t=20, b=20),
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Risk Band explanation ──
    st.markdown("---")
    st.subheader("📘 What do the Risk Levels mean?")
    r1, r2, r3 = st.columns(3)
    r1.markdown("""
    <div style='background:#d4edda;padding:14px;border-radius:10px;border-left:5px solid #2A9D8F'>
    <b>🟢 LOW RISK (0–40)</b><br>
    This job is difficult to automate.<br>
    The worker is currently safe from displacement.
    </div>""", unsafe_allow_html=True)
    r2.markdown("""
    <div style='background:#fff3cd;padding:14px;border-radius:10px;border-left:5px solid #F4A261'>
    <b>🟠 MEDIUM RISK (40–70)</b><br>
    Some tasks may be automated soon.<br>
     Upskilling is recommended now.
    </div>""", unsafe_allow_html=True)
    r3.markdown("""
    <div style='background:#f8d7da;padding:14px;border-radius:10px;border-left:5px solid #E63946'>
    <b>🔴 HIGH RISK (70–100)</b><br>
    This job has a very high probability<br>
    of being automated in the near future.
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE 2 — SKILL RECOMMENDER
# ════════════════════════════════════════════════════════════
elif page == "📊 Skill Recommender":

    st.title("📊 Skill Recommender")
    st.markdown("Select a job to see its skill profile and get **personalized learning recommendations**.")
    st.markdown("---")

    selected_name = st.selectbox(
        "🔍 Search and Select a Job Title",
        options=job_names,
        index=0
    )

    row        = df[df["Job_Title"] == selected_name].iloc[0]
    risk_score = float(row["Automation_Risk_Score"])
    resil      = float(row["Resiliency_Score"])
    color, label = risk_color(risk_score)

    st.markdown(f"""
    <div style='background:{color};padding:10px 20px;border-radius:8px;display:inline-block;margin-bottom:16px'>
    <b style='color:white;font-size:16px'>{selected_name} — {label} ({risk_score:.1f}/100)</b>
    </div>
    """, unsafe_allow_html=True)

    # ── Skill scores for this job ──
    skill_data = {col: float(row.get(col, 0)) for col in SKILL_COLS}
    skill_df = pd.DataFrame({
        "Skill": list(skill_data.keys()),
        "Score": list(skill_data.values())
    }).sort_values("Score")

    # Average across all jobs
    avg_scores = {col: float(df[col].mean()) for col in SKILL_COLS}

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🕸️ Skill Radar Chart")
        categories = SKILL_COLS
        job_vals   = [float(row.get(c, 0)) for c in categories]
        avg_vals   = [avg_scores[c] for c in categories]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=job_vals + [job_vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=selected_name,
            line_color=color,
            fillcolor=color,
            opacity=0.4
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=avg_vals + [avg_vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Dataset Average",
            line_color="#457B9D",
            fillcolor="#457B9D",
            opacity=0.2
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            height=380
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_right:
        st.subheader("📊 Skill Score Breakdown")
        skill_df["Color"] = skill_df["Score"].apply(
            lambda x: "#2A9D8F" if x >= 60 else ("#F4A261" if x >= 35 else "#E63946")
        )
        fig_bar = go.Figure(go.Bar(
            x=skill_df["Score"],
            y=skill_df["Skill"],
            orientation="h",
            marker_color=skill_df["Color"],
            text=skill_df["Score"].round(1),
            textposition="outside"
        ))
        fig_bar.update_layout(
            xaxis_range=[0, 110],
            height=380,
            margin=dict(l=10, r=40, t=10, b=10),
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Skill Recommendations ──
    st.markdown("---")
    st.subheader("💡 Your Personalized Skill Recommendations")

    weak_skills   = skill_df[skill_df["Score"] < 40]["Skill"].tolist()
    medium_skills = skill_df[(skill_df["Score"] >= 40) & (skill_df["Score"] < 65)]["Skill"].tolist()
    strong_skills = skill_df[skill_df["Score"] >= 65]["Skill"].tolist()

    # Skill tips dictionary
    tips = {
        "Emotional_Intelligence":  "Take an Emotional Intelligence course on Coursera. Practice talking and listening to people.",
        "Complex_Problem_Solving": "Solve puzzles, case studies, and logical thinking games.",
        "AI_Tool_Proficiency":     "Learn to use ChatGPT, GitHub Copilot. Free tutorials are available on YouTube.",
        "Critical_Thinking":       "Read the newspaper daily and question everything.",
        "Creativity":              "Try new projects. Take up design, writing, or problem-solving challenges.",
        "Social_Perceptiveness":   "Take part in team projects. Build the habit of listening to others.",
        "Adaptability":            "Learn new software. Don't be afraid of change, try new things.",
    }

    if weak_skills:
        st.markdown("#### 🔴 Urgent — Needs Immediate Improvement (Score < 40)")
        for s in weak_skills:
            st.markdown(f"""
            <div style='background:#f8d7da;padding:12px;border-radius:8px;margin:6px 0;border-left:4px solid #E63946'>
            <b>{s.replace("_"," ")}</b> — {tips.get(s, "Work on this skill.")}
            </div>""", unsafe_allow_html=True)

    if medium_skills:
        st.markdown("#### 🟠 Moderate — Room for Improvement (Score 40–65)")
        for s in medium_skills:
            st.markdown(f"""
            <div style='background:#fff3cd;padding:12px;border-radius:8px;margin:6px 0;border-left:4px solid #F4A261'>
            <b>{s.replace("_"," ")}</b> — {tips.get(s, "Polish this skill further.")}
            </div>""", unsafe_allow_html=True)

    if strong_skills:
        st.markdown("#### 🟢 Your Strengths (Score > 65)")
        st.success(f"✅ {', '.join([s.replace('_',' ') for s in strong_skills])} — you're doing well in these skills. Keep them up!")


# ════════════════════════════════════════════════════════════
# PAGE 3 — FULL OVERVIEW
# ════════════════════════════════════════════════════════════
elif page == "📈 Full Overview":

    st.title("📈 Full Overview")
    st.markdown("A complete snapshot of automation risk across all jobs.")
    st.markdown("---")

    # ── Top KPI Cards ──
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📋 Total Jobs", len(df))
    k2.metric("⚡ Avg Risk Score", f"{df['Automation_Risk_Score'].mean():.1f}")
    k3.metric("🛡️ Avg Resiliency", f"{df['Resiliency_Score'].mean():.1f}")
    critical_count = (df["Risk_Band"] == "Critical").sum()
    k4.metric("🚨 Critical Risk Jobs", int(critical_count))

    st.markdown("---")

    col1, col2 = st.columns(2)

    # ── Risk Band Pie Chart ──
    with col1:
        st.subheader("Risk Band Distribution")
        band_counts = df["Risk_Band"].value_counts().reset_index()
        band_counts.columns = ["Risk_Band", "Count"]
        color_map = {
            "Critical": "#E63946",
            "High":     "#F4A261",
            "Medium":   "#2A9D8F",
            "Low":      "#457B9D"
        }
        fig_pie = px.pie(
            band_counts,
            names="Risk_Band",
            values="Count",
            color="Risk_Band",
            color_discrete_map=color_map,
            hole=0.4
        )
        fig_pie.update_layout(height=340)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Sector Risk Bar ──
    with col2:
        st.subheader("Sector-wise Average Risk")
        if "Industry_Sector" in df.columns:
            sector_df = (
                df.groupby("Industry_Sector")["Automation_Risk_Score"]
                .mean()
                .reset_index()
                .sort_values("Automation_Risk_Score", ascending=True)
            )
            fig_sec = px.bar(
                sector_df,
                x="Automation_Risk_Score",
                y="Industry_Sector",
                orientation="h",
                color="Automation_Risk_Score",
                color_continuous_scale=["#2A9D8F", "#F4A261", "#E63946"],
                range_color=[0, 100],
                text=sector_df["Automation_Risk_Score"].round(1)
            )
            fig_sec.update_layout(height=340, showlegend=False, coloraxis_showscale=False)
            fig_sec.update_traces(textposition="outside")
            st.plotly_chart(fig_sec, use_container_width=True)

    st.markdown("---")

    # ── Scatter: Risk vs Resiliency ──
    st.subheader("Risk vs Resiliency — All Jobs")
    fig_scatter = px.scatter(
        df,
        x="Automation_Risk_Score",
        y="Resiliency_Score",
        color="Risk_Band",
        hover_name="Job_Title",
        hover_data={"Industry_Sector": True, "Net_Vulnerability_Index": True},
        color_discrete_map={
            "Critical": "#E63946",
            "High":     "#F4A261",
            "Medium":   "#2A9D8F",
            "Low":      "#457B9D"
        },
        size_max=12,
        height=450,
        labels={
            "Automation_Risk_Score": "Automation Risk Score →",
            "Resiliency_Score": "← Resiliency Score"
        }
    )
    fig_scatter.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig_scatter.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig_scatter.update_traces(marker=dict(size=9, opacity=0.8))
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # ── Top 10 Most Vulnerable Table ──
    st.subheader("🚨 Top 10 Most Vulnerable Jobs")
    top10 = df.nlargest(10, "Net_Vulnerability_Index")[
        ["Job_Title", "Industry_Sector", "Automation_Risk_Score",
         "Resiliency_Score", "Net_Vulnerability_Index", "Risk_Band"]
    ].reset_index(drop=True)
    top10.index += 1

    def color_band(val):
        colors = {"Critical": "background-color:#f8d7da",
                  "High":     "background-color:#fff3cd",
                  "Medium":   "background-color:#d4edda",
                  "Low":      "background-color:#cce5ff"}
        return colors.get(val, "")

    st.dataframe(
        top10.style.applymap(color_band, subset=["Risk_Band"])
               .format({"Automation_Risk_Score": "{:.1f}",
                        "Resiliency_Score": "{:.1f}",
                        "Net_Vulnerability_Index": "{:+.1f}"}),
        use_container_width=True
    )
