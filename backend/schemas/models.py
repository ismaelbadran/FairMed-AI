"""Pydantic request schemas. Inputs are validated strictly; unknown fields are rejected."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelId = Literal["selected", "baseline", "oversampling", "smotenc", "class_weighting", "threshold", "final", "chosen"]


class PatientInput(BaseModel):
    """The 10 model features of the Kaggle Stroke Prediction Dataset (no name / id / contact data)."""
    model_config = ConfigDict(extra="forbid")

    age: float = Field(ge=0, le=120, allow_inf_nan=False, description="years")
    gender: Literal["Female", "Male", "Other"]
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=30, le=500, allow_inf_nan=False)
    bmi: float | None = Field(default=None, ge=8, le=100, allow_inf_nan=False, description="optional; missing values are imputed by the model pipeline")
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: ModelId = "chosen"
    patient: PatientInput


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient: PatientInput
    model_ids: list[ModelId] | None = Field(default=None, description="default: the chosen model and the five first-study approaches")


class ThresholdExperimentRequest(BaseModel):
    """What-if threshold experiment on the saved VALIDATION scores only (never test)."""
    model_config = ConfigDict(extra="forbid")
    model_id: ModelId = "baseline"
    kind: Literal["global", "gender", "age"] = "global"
    threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, description="for kind=global")
    default_threshold: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False, description="fallback for groups without an entry")
    group_thresholds: dict[str, float] | None = Field(default=None, description="for kind=gender|age: group -> threshold in [0,1]")

    @model_validator(mode="after")
    def _check(self):
        if self.kind == "global" and self.threshold is None:
            raise ValueError("threshold is required for kind='global'")
        if self.kind != "global":
            if not self.group_thresholds:
                raise ValueError("group_thresholds is required for kind='gender' or 'age'")
            allowed = {"gender": {"Female", "Male", "Other"}, "age": {"<60", "60-74", "75+"}}[self.kind]
            bad = set(self.group_thresholds) - allowed
            if bad:
                raise ValueError(f"unknown groups {sorted(bad)}; allowed: {sorted(allowed)}")
            if any((not 0 <= v <= 1) or v != v for v in self.group_thresholds.values()):
                raise ValueError("every group threshold must be a number in [0, 1]")
        return self
