import pandas as pd
import numpy as np
import os

from risk_model import RiskScorer
from resiliency_model import ResiliencyPredictor


# =====================================================
# Step 1 — Generate Synthetic O*NET Style Dataset
# =====================================================

def generate_dataset(n_jobs=120):
    np.random.seed(42)

    job_titles = [
        "Registered Nurse", "Medical Coder", "Radiologist", "Pharmacist",
        "Physical Therapist", "Medical Transcriptionist", "Surgeon", "Lab Technician",
        "Home Health Aide", "Mental Health Counselor",
        "Financial Analyst", "Loan Officer", "Accountant", "Tax Preparer",
        "Investment Banker", "Credit Analyst", "Insurance Underwriter", "Actuary",
        "Bookkeeper", "Compliance Officer",
        "Assembly Line Worker", "CNC Operator", "Quality Control Inspector",
        "Welding Technician", "Process Engineer", "Supply Chain Manager",
        "Maintenance Technician", "Production Planner", "Packaging Operator",
        "Industrial Engineer",
        "Cashier", "Store Manager", "Inventory Specialist", "Sales Associate",
        "Visual Merchandiser", "E-commerce Specialist", "Buyer", "Loss Prevention Officer",
        "Customer Service Rep", "Retail Analyst",
        "Software Engineer", "Data Scientist", "DevOps Engineer", "Product Manager",
        "UX Designer", "Cybersecurity Analyst", "AI/ML Engineer", "Database Admin",
        "IT Support Specialist", "Cloud Architect",
        "Elementary Teacher", "University Professor", "Curriculum Developer",
        "Instructional Designer", "School Counselor", "Special Ed Teacher",
        "Tutor", "Education Administrator", "Academic Advisor", "Librarian",
        "Truck Driver", "Delivery Driver", "Airline Pilot", "Air Traffic Controller",
        "Logistics Coordinator", "Ship Captain", "Train Operator", "Dispatcher",
        "Fleet Manager", "Freight Broker",
        "Civil Engineer", "Architect", "Electrician", "Plumber",
        "Construction Manager", "Carpenter", "Surveyor", "HVAC Technician",
        "Structural Engineer", "Interior Designer",
        "Chef", "Restaurant Manager", "Barista", "Food Safety Inspector",
        "Nutritionist", "Catering Manager", "Baker", "Food Scientist",
        "Line Cook", "Food Delivery Driver",
        "Executive Assistant", "Office Manager", "Data Entry Clerk", "Receptionist",
        "HR Specialist", "Payroll Clerk", "Administrative Coordinator",
        "Records Manager", "Facilities Manager", "Procurement Specialist",
        "Lawyer", "Paralegal", "Legal Secretary", "Judge",
        "Contract Manager", "Compliance Analyst", "Court Reporter",
        "Patent Examiner", "Legal Researcher", "Mediator",
        "Graphic Designer", "Video Editor", "Copywriter", "Photographer",
        "Animator", "Art Director", "Content Creator", "Sound Engineer",
        "Game Designer", "Illustrator",
    ]
    sectors = ["Technology", "Finance", "Manufacturing",
               "Healthcare", "Education", "Administrative"]

    df = pd.DataFrame({
        "Job_ID": range(1, n_jobs + 1),
        "Job_Title": job_titles,
        "Sector": np.random.choice(sectors, n_jobs),
        "Median_Annual_Wage_USD": np.random.randint(28000, 180000, n_jobs),

        "Routine_Work": np.random.uniform(0, 100, n_jobs),
        "Data_Entry_Level": np.random.uniform(0, 100, n_jobs),

        "Critical_Thinking": np.random.uniform(20, 100, n_jobs),
        "Complex_Problem_Solving": np.random.uniform(20, 100, n_jobs),
        "Emotional_Intelligence": np.random.uniform(20, 100, n_jobs),
        "Creativity": np.random.uniform(20, 100, n_jobs),
        "Social_Perceptiveness": np.random.uniform(20, 100, n_jobs),
        "Adaptability": np.random.uniform(20, 100, n_jobs),
        "AI_Tool_Proficiency": np.random.uniform(10, 100, n_jobs)
    })

    return df


# =====================================================
# Step 1b — Derived Labels (Risk Band / Vulnerability)
# =====================================================

def add_derived_labels(df):
    def risk_band(score):
        if score < 30:
            return "Low"
        elif score < 60:
            return "Medium"
        elif score < 80:
            return "High"
        else:
            return "Critical"

    df["Risk_Band"] = df["Risk_Score"].apply(risk_band)
    df["Vulnerability_Label"] = np.where(
        df["Net_Vulnerability_Index"] > 0, "At Risk", "Resilient"
    )
    df["Industry_Sector"] = df["Sector"]
    return df


# =====================================================
# Step 2 — Export Power BI CSVs
# =====================================================

def export_tables(df):

    os.makedirs("output", exist_ok=True)

    dim_job_info = df[[
        "Job_ID", "Job_Title", "Sector", "Industry_Sector",
        "Median_Annual_Wage_USD"
    ]]

    dim_skill_set = df[[
        "Job_ID",
        "Critical_Thinking",
        "Complex_Problem_Solving",
        "Emotional_Intelligence",
        "Creativity",
        "Social_Perceptiveness",
        "Adaptability",
        "AI_Tool_Proficiency"
    ]]

    fact_metrics = df[[
        "Job_ID",
        "Risk_Score",
        "Resiliency_Score",
        "Net_Vulnerability_Index",
        "Risk_Band",
        "Vulnerability_Label"
    ]]

    dim_job_info.to_csv("output/dim_job_info.csv", index=False)
    dim_skill_set.to_csv("output/dim_skill_set.csv", index=False)
    fact_metrics.to_csv("output/fact_job_risk_metrics.csv", index=False)

    print("Export completed successfully.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("Generating dataset...")
    df = generate_dataset()

    print("Scoring automation risk...")
    risk_model = RiskScorer()
    df = risk_model.score(df)

    print("Training resiliency model...")
    predictor = ResiliencyPredictor()
    df = predictor.train(df)

    df["Net_Vulnerability_Index"] = df["Risk_Score"] - df["Resiliency_Score"]

    print("Adding risk bands and vulnerability labels...")
    df = add_derived_labels(df)

    print("Exporting files...")
    export_tables(df)

    print("Process completed successfully.")


if __name__ == "__main__":
    main()