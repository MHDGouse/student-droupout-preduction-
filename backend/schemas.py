"""
backend/schemas.py
------------------
Pydantic models for all FastAPI request and response bodies.
Field names are snake_case; they map to the original CSV column names
inside the prediction logic.
"""

from pydantic import BaseModel, Field
from typing import Literal


# ── Request ───────────────────────────────────────────────────────────────────

class StudentFeatures(BaseModel):
    """All 33 features needed to run a prediction."""

    # --- Enrolment / Application ---
    marital_status:                  int   = Field(..., example=1,    description="1=Single, 2=Married, …")
    application_mode:                int   = Field(..., example=8,    description="Application mode code")
    application_order:               int   = Field(..., example=5,    description="Application order (1–9)")
    course:                          int   = Field(..., example=2,    description="Course code")
    daytime_evening_attendance:      int   = Field(..., example=1,    description="1=Daytime, 0=Evening")
    previous_qualification:          int   = Field(..., example=1,    description="Previous qualification code")

    # --- Parents ---
    mothers_qualification:           int   = Field(..., example=13,   description="Mother's qualification code")
    fathers_qualification:           int   = Field(..., example=-1,   description="Father's qualification code (-1=Other)")
    mothers_occupation:              int   = Field(..., example=6,    description="Mother's occupation code")
    fathers_occupation:              int   = Field(..., example=10,   description="Father's occupation code")

    # --- Personal / Financial ---
    displaced:                       int   = Field(..., example=1,    description="1=Yes, 0=No")
    educational_special_needs:       int   = Field(..., example=0,    description="1=Yes, 0=No")
    debtor:                          int   = Field(..., example=0,    description="1=Yes, 0=No")
    tuition_fees_up_to_date:         int   = Field(..., example=1,    description="1=Yes, 0=No")
    gender:                          int   = Field(..., example=1,    description="1=Male, 0=Female")
    scholarship_holder:              int   = Field(..., example=0,    description="1=Yes, 0=No")
    age_at_enrollment:               int   = Field(..., example=20,   description="Age at enrollment")
    international:                   int   = Field(..., example=0,    description="1=Yes, 0=No")

    # --- Academic: 1st Semester ---
    cu_1st_sem_credited:             int   = Field(..., example=0,    description="Curricular units credited")
    cu_1st_sem_enrolled:             int   = Field(..., example=6,    description="Curricular units enrolled")
    cu_1st_sem_evaluations:          int   = Field(..., example=6,    description="Curricular units evaluated")
    cu_1st_sem_approved:             int   = Field(..., example=6,    description="Curricular units approved")
    cu_1st_sem_grade:                float = Field(..., example=13.5, description="Average grade (0–20)")
    cu_1st_sem_without_evaluations:  int   = Field(..., example=0,    description="Units without evaluation")

    # --- Academic: 2nd Semester ---
    cu_2nd_sem_credited:             int   = Field(..., example=0,    description="Curricular units credited")
    cu_2nd_sem_enrolled:             int   = Field(..., example=6,    description="Curricular units enrolled")
    cu_2nd_sem_evaluations:          int   = Field(..., example=6,    description="Curricular units evaluated")
    cu_2nd_sem_approved:             int   = Field(..., example=6,    description="Curricular units approved")
    cu_2nd_sem_grade:                float = Field(..., example=13.5, description="Average grade (0–20)")
    cu_2nd_sem_without_evaluations:  int   = Field(..., example=0,    description="Units without evaluation")

    # --- Macro-economic ---
    unemployment_rate:               float = Field(..., example=10.8, description="Unemployment rate (%)")
    inflation_rate:                  float = Field(..., example=1.4,  description="Inflation rate (%)")
    gdp:                             float = Field(..., example=1.74, description="GDP growth rate")

    def to_feature_dict(self) -> dict:
        """Map snake_case field names to original CSV column names."""
        return {
            "Marital status":                              self.marital_status,
            "Application mode":                            self.application_mode,
            "Application order":                           self.application_order,
            "Course":                                      self.course,
            "Daytime/evening attendance":                  self.daytime_evening_attendance,
            "Previous qualification":                      self.previous_qualification,
            "Mother's qualification":                      self.mothers_qualification,
            "Father's qualification":                      self.fathers_qualification,
            "Mother's occupation":                         self.mothers_occupation,
            "Father's occupation":                         self.fathers_occupation,
            "Displaced":                                   self.displaced,
            "Educational special needs":                   self.educational_special_needs,
            "Debtor":                                      self.debtor,
            "Tuition fees up to date":                     self.tuition_fees_up_to_date,
            "Gender":                                      self.gender,
            "Scholarship holder":                          self.scholarship_holder,
            "Age at enrollment":                           self.age_at_enrollment,
            "International":                               self.international,
            "Curricular units 1st sem (credited)":         self.cu_1st_sem_credited,
            "Curricular units 1st sem (enrolled)":         self.cu_1st_sem_enrolled,
            "Curricular units 1st sem (evaluations)":      self.cu_1st_sem_evaluations,
            "Curricular units 1st sem (approved)":         self.cu_1st_sem_approved,
            "Curricular units 1st sem (grade)":            self.cu_1st_sem_grade,
            "Curricular units 1st sem (without evaluations)": self.cu_1st_sem_without_evaluations,
            "Curricular units 2nd sem (credited)":         self.cu_2nd_sem_credited,
            "Curricular units 2nd sem (enrolled)":         self.cu_2nd_sem_enrolled,
            "Curricular units 2nd sem (evaluations)":      self.cu_2nd_sem_evaluations,
            "Curricular units 2nd sem (approved)":         self.cu_2nd_sem_approved,
            "Curricular units 2nd sem (grade)":            self.cu_2nd_sem_grade,
            "Curricular units 2nd sem (without evaluations)": self.cu_2nd_sem_without_evaluations,
            "Unemployment rate":                           self.unemployment_rate,
            "Inflation rate":                              self.inflation_rate,
            "GDP":                                         self.gdp,
        }


# ── Responses ─────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    prediction:            Literal["Dropout", "Graduate"]
    probability_dropout:   float
    probability_graduate:  float
    risk_level:            Literal["LOW RISK", "MEDIUM RISK", "HIGH RISK"]


class HealthResponse(BaseModel):
    status:  str
    message: str


class ModelInfoResponse(BaseModel):
    model_type:            str
    best_model_name:       str | None = None
    n_estimators:          int | None = None
    smote_applied:         bool
    n_training_samples:    int
    hold_out_accuracy:     float
    cv_accuracy_mean:      float
    cv_accuracy_std:       float
    precision:             float | None = None
    recall:                float | None = None
    f1_score:              float | None = None
    features:              list[str]
    raw_features:          list[str] | None = None
    engineered_features:   list[str] | None = None
    target_classes:        dict
    feature_importances:   dict[str, float] | None = None
    model_comparison:      dict | None = None
    best_params:           dict | None = None


class FeatureImportanceItem(BaseModel):
    feature:    str
    importance: float


class FeatureImportancesResponse(BaseModel):
    model_type:   str
    importances:  list[FeatureImportanceItem]

