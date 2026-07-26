"""
============================================================
 data_loader.py — O*NET Data Ingestion & Preprocessing
 Job Automation Risk Assessment System
============================================================
"""

import os
import logging
import warnings
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _setup_dirs(cfg: dict) -> None:
    for d in ["data_dir", "output_dir", "models_dir"]:
        p = Path(cfg["paths"][d])
        p.mkdir(parents=True, exist_ok=True)
    # Also ensure the log file's parent directory exists
    log_file = cfg.get("logging", {}).get("log_file", "output/system.log")
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)


def generate_synthetic_onet(n_jobs: int = 120, seed: int = 42) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    sectors = [
        "Healthcare", "Finance", "Manufacturing", "Retail",
        "Technology", "Education", "Transportation", "Construction",
        "Food Service", "Administrative", "Legal", "Creative Arts"
    ]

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

    n = min(n_jobs, len(job_titles))
    selected = job_titles[:n]

    sector_map = {}
    per_sector = n // len(sectors)
    for i, sector in enumerate(sectors):
        for j in range(per_sector):
            idx = i * per_sector + j
            if idx < n:
                sector_map[selected[idx]] = sector
    for title in selected:
        if title not in sector_map:
            sector_map[title] = rng.choice(sectors)

    occ_ids = [f"OCC-{1000 + i}" for i in range(n)]

    occupations = pd.DataFrame({
        "O*NET_SOC_Code": occ_ids,
        "Title": selected,
        "Sector": [sector_map[t] for t in selected],
        "Total_Workers_000s": rng.integers(10, 3000, n),
        "Median_Annual_Wage": rng.integers(28000, 180000, n),
        "Education_Level": rng.choice(
            ["High School", "Associate's", "Bachelor's", "Master's", "Doctoral"],
            n, p=[0.25, 0.15, 0.35, 0.15, 0.10]
        ),
    })

    skill_names = [
        "Active Listening", "Critical Thinking", "Speaking", "Reading Comprehension",
        "Mathematics", "Writing", "Science", "Active Learning",
        "Monitoring", "Social Perceptiveness", "Coordination", "Persuasion",
        "Instructing", "Service Orientation", "Complex Problem Solving",
        "Operations Analysis", "Technology Design", "Equipment Selection",
        "Installation", "Programming", "Operations Monitoring",
        "Quality Control Analysis", "Judgment and Decision Making",
        "Systems Analysis", "Systems Evaluation", "Time Management",
        "Management of Financial Resources", "Management of Material Resources",
        "Troubleshooting", "Repairing",
    ]

    skills_rows = []
    for occ_id in occ_ids:
        for skill in skill_names:
            skills_rows.append({
                "O*NET_SOC_Code": occ_id,
                "Element_Name": skill,
                "Scale_Name": "Importance",
                "Data_Value": round(rng.uniform(1.0, 5.0), 2),
            })
    skills_df = pd.DataFrame(skills_rows)

    task_templates = [
        ("enter data into systems", True, False),
        ("record patient information", True, False),
        ("process routine transactions", True, False),
        ("schedule and coordinate appointments", True, False),
        ("operate and monitor equipment", True, False),
        ("input financial data", False, True),
        ("update database records", False, True),
        ("transcribe audio or written material", False, True),
        ("verify and reconcile account entries", False, True),
        ("analyze complex problems", False, False),
        ("develop strategic plans", False, False),
        ("design innovative solutions", False, False),
        ("mentor and coach team members", False, False),
        ("communicate with stakeholders", False, False),
        ("conduct research and synthesize findings", False, False),
    ]

    tasks_rows = []
    for occ_id in occ_ids:
        sampled = rng.choice(len(task_templates), size=rng.integers(4, 9), replace=False)
        for idx in sampled:
            task_text, is_routine, is_data_entry = task_templates[idx]
            tasks_rows.append({
                "O*NET_SOC_Code": occ_id,
                "Task": task_text,
                "Task_Type": "Core",
                "Is_Routine": is_routine,
                "Is_Data_Entry": is_data_entry,
            })
    tasks_df = pd.DataFrame(tasks_rows)

    return {"occupations": occupations, "skills": skills_df, "tasks": tasks_df}


class OnetDataLoader:
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = _load_config(config_path)
        _setup_dirs(self.cfg)          # dirs created BEFORE logging setup
        self._setup_logging()
        self.raw: Dict[str, pd.DataFrame] = {}
        self.prepared: Optional[pd.DataFrame] = None

    def _setup_logging(self):
        log_cfg = self.cfg.get("logging", {})
        log_file = log_cfg.get("log_file", "output/system.log")
        # Ensure parent exists (safety net)
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=getattr(logging, log_cfg.get("level", "INFO")),
            format=log_cfg.get("format", "%(asctime)s | %(levelname)s | %(message)s"),
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file),
            ],
        )

    def load_raw(self) -> Dict[str, pd.DataFrame]:
        paths = self.cfg["paths"]
        files = {
            "occupations": paths.get("onet_occupations_file"),
            "skills":      paths.get("onet_skills_file"),
            "tasks":       paths.get("onet_tasks_file"),
        }
        all_present = all(f and Path(f).exists() for f in files.values())

        if all_present:
            logger.info("Loading O*NET data from CSV files...")
            self.raw = {key: pd.read_csv(path) for key, path in files.items()}
        else:
            logger.warning("O*NET CSV files not found — using synthetic data.")
            self.raw = generate_synthetic_onet()

        for name, df in self.raw.items():
            logger.info(f"  {name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
        return self.raw

    def _clean_occupations(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip().str.replace(" ", "_")
        df = df.drop_duplicates(subset=["O*NET_SOC_Code"])
        df["Title"] = df["Title"].str.strip().str.title()
        df["Median_Annual_Wage"] = (
            pd.to_numeric(df.get("Median_Annual_Wage", 50000), errors="coerce")
            .fillna(50000)
        )
        return df

    def _clean_skills(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip().str.replace(" ", "_")
        df = df[df["Scale_Name"] == "Importance"].copy()
        df["Data_Value"] = pd.to_numeric(df["Data_Value"], errors="coerce").fillna(0)
        pivot = (
            df.pivot_table(
                index="O*NET_SOC_Code",
                columns="Element_Name",
                values="Data_Value",
                aggfunc="mean",
            ).reset_index()
        )
        pivot.columns.name = None
        pivot.columns = (
            ["O*NET_SOC_Code"]
            + ["Skill_" + c.replace(" ", "_") for c in pivot.columns[1:]]
        )
        return pivot

    def _clean_tasks(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip().str.replace(" ", "_")

        routine_kw   = self.cfg["risk_model"]["routine_keywords"]
        data_entry_kw = self.cfg["risk_model"]["data_entry_keywords"]

        if "Is_Routine" not in df.columns:
            df["Is_Routine"] = df["Task"].apply(
                lambda t: any(kw in str(t).lower() for kw in routine_kw)
            )
        if "Is_Data_Entry" not in df.columns:
            df["Is_Data_Entry"] = df["Task"].apply(
                lambda t: any(kw in str(t).lower() for kw in data_entry_kw)
            )

        df["Is_Routine"]    = df["Is_Routine"].astype(bool)
        df["Is_Data_Entry"] = df["Is_Data_Entry"].astype(bool)

        agg = (
            df.groupby("O*NET_SOC_Code")
            .agg(
                Total_Tasks=("Task", "count"),
                Routine_Task_Count=("Is_Routine", "sum"),
                Data_Entry_Task_Count=("Is_Data_Entry", "sum"),
            ).reset_index()
        )
        agg["Routine_Task_Ratio"] = (
            agg["Routine_Task_Count"] / agg["Total_Tasks"].replace(0, np.nan)
        ).fillna(0).clip(0, 1)
        agg["Data_Entry_Ratio"] = (
            agg["Data_Entry_Task_Count"] / agg["Total_Tasks"].replace(0, np.nan)
        ).fillna(0).clip(0, 1)
        return agg

    def _engineer_resiliency_proxies(self, df: pd.DataFrame) -> pd.DataFrame:
        mapping = {
            "Emotional_Intelligence":  ["Skill_Social_Perceptiveness", "Skill_Service_Orientation"],
            "Complex_Problem_Solving": ["Skill_Complex_Problem_Solving", "Skill_Critical_Thinking"],
            "AI_Tool_Proficiency":     ["Skill_Programming", "Skill_Technology_Design"],
            "Critical_Thinking":       ["Skill_Critical_Thinking", "Skill_Judgment_and_Decision_Making"],
            "Creativity":              ["Skill_Active_Learning", "Skill_Systems_Analysis"],
            "Social_Perceptiveness":   ["Skill_Social_Perceptiveness", "Skill_Coordination"],
            "Adaptability":            ["Skill_Active_Learning", "Skill_Monitoring"],
        }
        rng = np.random.default_rng(99)
        for feature, sources in mapping.items():
            available = [s for s in sources if s in df.columns]
            if available:
                df[feature] = df[available].mean(axis=1)
            else:
                df[feature] = rng.uniform(1.5, 5.0, len(df))
            df[feature] = ((df[feature] - 1) / 4 * 100).clip(0, 100).round(2)
        return df

    def load_and_prepare(self) -> pd.DataFrame:
        if not self.raw:
            self.load_raw()

        logger.info("Cleaning datasets...")
        occ    = self._clean_occupations(self.raw["occupations"])
        tasks  = self._clean_tasks(self.raw["tasks"])
        skills = self._clean_skills(self.raw["skills"])

        logger.info("Merging datasets...")
        df = occ.merge(tasks,  on="O*NET_SOC_Code", how="left")
        df = df.merge(skills, on="O*NET_SOC_Code", how="left")

        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(0)

        logger.info("Engineering resiliency proxy features...")
        df = self._engineer_resiliency_proxies(df)

        self.prepared = df
        logger.info(f"Prepared dataset: {df.shape[0]} jobs x {df.shape[1]} features")
        return df

    def get_feature_summary(self) -> pd.DataFrame:
        if self.prepared is None:
            raise RuntimeError("Call load_and_prepare() first.")
        cols = ["Routine_Task_Ratio", "Data_Entry_Ratio",
                "Emotional_Intelligence", "Complex_Problem_Solving", "AI_Tool_Proficiency"]
        return self.prepared[[c for c in cols if c in self.prepared.columns]].describe().round(3)


