"""Column definitions + preprocessing, based on the REAL CSV (alzheimers_disease_data.csv).

Dataset facts (inspected): 2149 rows, 35 columns, binary target `Diagnosis` (0/1),
no missing values. `PatientID` is an identifier and `DoctorInCharge` is a constant
("XXXConfid"), so both are excluded from model inputs.
"""
from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Diagnosis"
EXCLUDED = ["PatientID", "DoctorInCharge"]

NUMERIC = [
    "Age", "EducationLevel", "BMI", "AlcoholConsumption", "PhysicalActivity",
    "DietQuality", "SleepQuality", "SystolicBP", "DiastolicBP", "CholesterolTotal",
    "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides", "MMSE",
    "FunctionalAssessment", "ADL",
]
BINARY = [
    "Gender", "Smoking", "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes",
    "Depression", "HeadInjury", "Hypertension", "MemoryComplaints", "BehavioralProblems",
    "Confusion", "Disorientation", "PersonalityChanges", "DifficultyCompletingTasks",
    "Forgetfulness",
]
CATEGORICAL = ["Ethnicity"]  # integer codes 0-3, no natural order -> one-hot
FEATURES = NUMERIC + BINARY + CATEGORICAL

# Human-readable meaning of coded values (from the Kaggle dataset description).
CODE_LABELS = {
    "Gender": {0: "Male", 1: "Female"},
    "Ethnicity": {0: "Caucasian", 1: "African American", 2: "Asian", 3: "Other"},
    "EducationLevel": {0: "None", 1: "High School", 2: "Bachelor's", 3: "Higher"},
}

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), NUMERIC),
            ("bin", Pipeline([("imp", SimpleImputer(strategy="most_frequent"))]), BINARY),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
