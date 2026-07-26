import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="Job Automation Risk Dashboard",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Job Automation Risk & Resiliency Dashboard")
st.markdown("AI-Powered Risk Assessment using Random Forest Model")

# ===============================
# Load Data
# ===============================
@st.cache_data
def load_data():
    df_jobs = pd.read_csv("output/dim_job_info.csv")
    df_skills = pd.read_csv("output/dim_skill_set.csv")
    df_metrics = pd.read_csv("output/fact_job_risk_metrics.csv")

    df = df_jobs.merge(df_metrics, on="Job_ID")
    df = df.merge(df_skills, on="Job_ID")

    return df

df = load_data()

# ===============================
# Sidebar
# ===============================
st.sidebar.header("🔎 Select Job")
job_list = sorted(df["Job_Title"].unique())
selected_job = st.sidebar.selectbox("Choose Occupation", job_list)

job_data = df[df["Job_Title"] == selected_job].iloc[0]

# ===============================
# Risk & Resiliency Display
# ===============================
col1, col2, col3 = st.columns(3)

col1.metric("Automation Risk Score", f"{job_data['Risk_Score']:.1f} / 100")
col2.metric("Resiliency Score", f"{job_data['Resiliency_Score']:.1f} / 100")
col3.metric("Net Vulnerability Index", f"{job_data['Net_Vulnerability_Index']:.1f}")

st.divider()

# ===============================
# Risk Distribution Chart
# ===============================
st.subheader("📊 Overall Risk Distribution")

fig_risk = px.histogram(
    df,
    x="Risk_Score",
    nbins=20,
    title="Distribution of Automation Risk Scores"
)

st.plotly_chart(fig_risk, use_container_width=True)

# ===============================
# Feature Importance Chart
# ===============================
st.subheader("📈 Skill Profile of Selected Job")

skill_columns = [
    "Critical_Thinking",
    "Complex_Problem_Solving",
    "Emotional_Intelligence",
    "Creativity",
    "Social_Perceptiveness",
    "Adaptability",
    "AI_Tool_Proficiency"
]

skill_data = pd.DataFrame({
    "Skill": skill_columns,
    "Score": [job_data[col] for col in skill_columns]
})

fig_skills = px.bar(
    skill_data,
    x="Skill",
    y="Score",
    title=f"Skill Breakdown: {selected_job}"
)

st.plotly_chart(fig_skills, use_container_width=True)

# ===============================
# Top Vulnerable Jobs
# ===============================
st.subheader("🚨 Top 5 Most Vulnerable Jobs")

top_vulnerable = df.sort_values(
    "Net_Vulnerability_Index", ascending=False
).head(5)[
    ["Job_Title", "Risk_Score", "Resiliency_Score", "Net_Vulnerability_Index"]
]

st.dataframe(top_vulnerable, use_container_width=True)

# ===============================
# Top Resilient Jobs
# ===============================
st.subheader("🛡 Top 5 Most Resilient Jobs")

top_resilient = df.sort_values(
    "Net_Vulnerability_Index", ascending=True
).head(5)[
    ["Job_Title", "Risk_Score", "Resiliency_Score", "Net_Vulnerability_Index"]
]

st.dataframe(top_resilient, use_container_width=True)

# ===============================
# Sector Risk Analysis
# ===============================
if "Sector" in df.columns:
    st.subheader("🏢 Sector-wise Average Risk")

    sector_avg = df.groupby("Sector")["Risk_Score"].mean().reset_index()

    fig_sector = px.bar(
        sector_avg,
        x="Sector",
        y="Risk_Score",
        title="Average Risk by Sector"
    )

    st.plotly_chart(fig_sector, use_container_width=True)

st.success("Dashboard Loaded Successfully ✅")