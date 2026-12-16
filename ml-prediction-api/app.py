import os
from datetime import datetime, timezone
from joblib import load
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACT_PATH = os.getenv("MODEL_ARTIFACT_PATH", "model_artifact.joblib")

app = FastAPI(
    title="Student Exam Score Prediction API",
    version="1.0.0",
    description="FastAPI inference service for the Ridge regression exam score model.",
)


class PredictionRequest(BaseModel):
    study_hours_per_week: float = Field(..., ge=0.0, le=80.0, description="Weekly study hours (0-80)")
    attendance_pct: float = Field(..., ge=0.0, le=100.0, description="Attendance percentage (0-100)")
    practice_tests_completed: float = Field(..., ge=0.0, le=30.0, description="Completed practice tests (0-30)")


class PredictionResponse(BaseModel):
    predicted_exam_score: float
    expected_mae: float
    warnings: list[str]
    timestamp_utc: str


def _load_bundle() -> tuple[object, dict]:
    if not os.path.exists(ARTIFACT_PATH):
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact '{ARTIFACT_PATH}' not found. Run python train_model.py first.",
        )
    bundle = load(ARTIFACT_PATH)
    return bundle["pipeline"], bundle["metadata"]


@app.get("/health")
def health() -> dict:
    exists = os.path.exists(ARTIFACT_PATH)
    return {"status": "ok" if exists else "artifact_missing", "artifact_path": ARTIFACT_PATH}


@app.get("/model-info")
def model_info() -> dict:
    _, metadata = _load_bundle()
    return metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    pipeline, metadata = _load_bundle()

    row = {
        "study_hours_per_week": payload.study_hours_per_week,
        "attendance_pct": payload.attendance_pct,
        "practice_tests_completed": payload.practice_tests_completed,
    }

    warnings: list[str] = []
    for col, [low, high] in metadata.get("train_bounds", {}).items():
        val = row[col]
        if val < low or val > high:
            warnings.append(f"'{col}'={val} is outside training range [{low}, {high}].")

    df_input = pd.DataFrame([row], columns=metadata["features"])
    raw_pred = float(pipeline.predict(df_input)[0])
    bounded_pred = round(max(0.0, min(100.0, raw_pred)), 2)

    return PredictionResponse(
        predicted_exam_score=bounded_pred,
        expected_mae=float(metadata.get("mae", 0.0)),
        warnings=warnings,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
