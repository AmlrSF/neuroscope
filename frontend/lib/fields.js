const n = (name, min, max, def, int = false) => ({ name, type: "n", min, max, def, int });
const s = (name, options, def = 0) => ({ name, type: "s", options, def });
const b = (name, def = 0) => ({ name, type: "s", options: [[0, "No"], [1, "Yes"]], def });

export const GROUPS = {
  Demographics: [
    n("Age", 60, 90, 72, true),
    s("Gender", [[0, "Male"], [1, "Female"]], 1),
    s("Ethnicity", [[0, "Caucasian"], [1, "African American"], [2, "Asian"], [3, "Other"]]),
    s("EducationLevel", [[0, "None"], [1, "High school"], [2, "Bachelor"], [3, "Higher"]], 1),
  ],
  Lifestyle: [
    n("BMI", 15, 40, 26), b("Smoking"), n("AlcoholConsumption", 0, 20, 5),
    n("PhysicalActivity", 0, 10, 4), n("DietQuality", 0, 10, 5), n("SleepQuality", 4, 10, 7),
  ],
  "Medical history": [
    b("FamilyHistoryAlzheimers"), b("CardiovascularDisease"), b("Diabetes"),
    b("Depression"), b("HeadInjury"), b("Hypertension"),
  ],
  "Clinical measurements": [
    n("SystolicBP", 90, 180, 130, true), n("DiastolicBP", 60, 120, 80, true),
    n("CholesterolTotal", 150, 300, 200), n("CholesterolLDL", 50, 200, 110),
    n("CholesterolHDL", 20, 100, 55), n("CholesterolTriglycerides", 50, 400, 150),
  ],
  "Cognitive and function": [
    n("MMSE", 0, 30, 22), n("FunctionalAssessment", 0, 10, 5),
    b("MemoryComplaints", 1), b("BehavioralProblems"), n("ADL", 0, 10, 5),
  ],
  Symptoms: [
    b("Confusion"), b("Disorientation"), b("PersonalityChanges"),
    b("DifficultyCompletingTasks"), b("Forgetfulness", 1),
  ],
};
