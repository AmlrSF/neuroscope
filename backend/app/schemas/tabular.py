from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Flag = Literal[0, 1]

class TabularInput(BaseModel):
    """Exactly the 32 model features of alzheimers_disease_data.csv (no ID, no DoctorInCharge)."""
    model_config = ConfigDict(extra="forbid")
    Age: int = Field(ge=18, le=120)
    Gender: Flag = Field(description="0 = Male, 1 = Female")
    Ethnicity: int = Field(ge=0, le=3, description="0 Caucasian, 1 African American, 2 Asian, 3 Other")
    EducationLevel: int = Field(ge=0, le=3, description="0 None, 1 High School, 2 Bachelor's, 3 Higher")
    BMI: float = Field(ge=10, le=60)
    Smoking: Flag
    AlcoholConsumption: float = Field(ge=0, le=40, description="Units per week")
    PhysicalActivity: float = Field(ge=0, le=10, description="Hours per week")
    DietQuality: float = Field(ge=0, le=10)
    SleepQuality: float = Field(ge=0, le=10)
    FamilyHistoryAlzheimers: Flag
    CardiovascularDisease: Flag
    Diabetes: Flag
    Depression: Flag
    HeadInjury: Flag
    Hypertension: Flag
    SystolicBP: int = Field(ge=60, le=250)
    DiastolicBP: int = Field(ge=30, le=150)
    CholesterolTotal: float = Field(ge=50, le=500)
    CholesterolLDL: float = Field(ge=10, le=400)
    CholesterolHDL: float = Field(ge=5, le=150)
    CholesterolTriglycerides: float = Field(ge=20, le=800)
    MMSE: float = Field(ge=0, le=30)
    FunctionalAssessment: float = Field(ge=0, le=10)
    MemoryComplaints: Flag
    BehavioralProblems: Flag
    ADL: float = Field(ge=0, le=10)
    Confusion: Flag
    Disorientation: Flag
    PersonalityChanges: Flag
    DifficultyCompletingTasks: Flag
    Forgetfulness: Flag

class TabularOutput(BaseModel):
    probabilities: dict[str, float]
    predicted_class: int
    predicted_label: str
    model: str
    model_version: str
    warnings: list[str]
    explanation: dict
    disclaimer: str
