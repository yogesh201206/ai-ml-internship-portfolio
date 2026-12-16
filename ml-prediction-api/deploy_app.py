import os
from datetime import datetime, timezone
from joblib import load
import pandas as pd
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ARTIFACT_PATH = os.getenv("MODEL_ARTIFACT_PATH", "model_artifact.joblib")

app = FastAPI(
    title="Deployed Student Exam Score Predictor",
    version="1.0.0",
    description="Reproducible ML model deployment with UI form, /predict endpoint, and input validation.",
)


class PredictPayload(BaseModel):
    study_hours_per_week: float = Field(..., ge=0.0, le=80.0)
    attendance_pct: float = Field(..., ge=0.0, le=100.0)
    practice_tests_completed: float = Field(..., ge=0.0, le=30.0)


def _load_model() -> tuple[object, dict]:
    """Load serialized model bundle; raise 503 if missing so callers get a clear message."""
    if not os.path.exists(ARTIFACT_PATH):
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact '{ARTIFACT_PATH}' missing. Run 'python train_model.py' first.",
        )
    bundle = load(ARTIFACT_PATH)
    return bundle["pipeline"], bundle["metadata"]


def _run_inference(hours: float, attendance: float, tests: float) -> dict:
    """Run model prediction, check training bounds, and clamp score to [0, 100]."""
    pipeline, metadata = _load_model()
    row = {
        "study_hours_per_week": hours,
        "attendance_pct": attendance,
        "practice_tests_completed": tests,
    }

    warnings: list[str] = []
    for col, [low, high] in metadata.get("train_bounds", {}).items():
        val = row[col]
        if val < low or val > high:
            warnings.append(f"'{col}'={val} is outside training range [{low}, {high}].")

    df_in = pd.DataFrame([row], columns=metadata["features"])
    raw_score = float(pipeline.predict(df_in)[0])
    bounded_score = round(max(0.0, min(100.0, raw_score)), 2)

    return {
        "predicted_exam_score": bounded_score,
        "expected_mae": float(metadata.get("mae", 0.0)),
        "warnings": warnings,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/health")
def health() -> dict:
    """Service and artifact readiness check."""
    ready = os.path.exists(ARTIFACT_PATH)
    return {"status": "healthy" if ready else "degraded", "artifact_ready": ready}


@app.post("/predict")
def predict_api(payload: PredictPayload) -> dict:
    """JSON inference endpoint."""
    return _run_inference(
        payload.study_hours_per_week,
        payload.attendance_pct,
        payload.practice_tests_completed,
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """Simple web UI for interactive browser testing."""
    return """
    <!DOCTYPE html>
    <html>
    <head><title>ML Predictor Deployment</title></head>
    <body style="font-family: sans-serif; max-width: 520px; margin: 40px auto;">
      <h2>Student Exam Score Predictor (Deployed Demo)</h2>
      <form action="/predict-form" method="post">
        <p><label>Study Hours/Week (0-80): <input type="number" step="any" name="study_hours_per_week" required></label></p>
        <p><label>Attendance % (0-100): <input type="number" step="any" name="attendance_pct" required></label></p>
        <p><label>Practice Tests (0-30): <input type="number" step="any" name="practice_tests_completed" required></label></p>
        <button type="submit">Predict Score</button>
      </form>
    </body>
    </html>
    """


@app.post("/predict-form", response_class=HTMLResponse)
def predict_form(
    study_hours_per_week: float = Form(...),
    attendance_pct: float = Form(...),
    practice_tests_completed: float = Form(...),
) -> str:
    """Handle form submissions from '/' with explicit range validation."""
    for name, val, lo, hi in [
        ("study_hours_per_week", study_hours_per_week, 0.0, 80.0),
        ("attendance_pct", attendance_pct, 0.0, 100.0),
        ("practice_tests_completed", practice_tests_completed, 0.0, 30.0),
    ]:
        if not (lo <= val <= hi):
            return f"<h3>Validation Error</h3><p>{name}={val} must be between {lo} and {hi}.</p><a href='/'>Back</a>"

    res = _run_inference(study_hours_per_week, attendance_pct, practice_tests_completed)
    warn_html = "".join(f"<li>{w}</li>" for w in res["warnings"]) or "<li>None</li>"
    return f"""
    <html><body style="font-family: sans-serif; max-width: 520px; margin: 40px auto;">
      <h2>Prediction Result</h2>
      <p><b>Predicted Exam Score:</b> {res['predicted_exam_score']} / 100</p>
      <p><b>Expected MAE:</b> ±{res['expected_mae']}</p>
      <p><b>Warnings:</b></p><ul>{warn_html}</ul>
      <a href="/">Try another input</a>
    </body></html>
    """
