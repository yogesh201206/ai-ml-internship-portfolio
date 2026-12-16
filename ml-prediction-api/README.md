### 2. `ml-prediction-api/README.md`

```markdown
# Student Exam Score Prediction API & Deployment (`ml-prediction-api`)

An end-to-end machine learning workflow in **Python**, **Scikit-learn**, and **FastAPI** that trains a regression pipeline, validates user inputs, serves REST endpoints, and provides an interactive browser UI.

## Features
- **Reproducible Training Pipeline (`train_model.py`):** Splits `student_performance.csv` (80/20), fits `StandardScaler` + `Ridge` regression, logs hold-out `MAE` and `R²`, and exports `model_artifact.joblib`.
- **Validated REST API (`app.py`):** Exposes `/health`, `/model-info`, and `/predict` with Pydantic schema and range validation (`HTTP 422` on invalid or missing fields).
- **Web Form + API Deployment (`deploy_app.py`):** Serves an HTML prediction form at `/` alongside `/predict` and `/health` endpoints.
- **Extrapolation & Artifact Safeguards:** Flags warnings when inputs fall outside training feature bounds and returns `HTTP 503` if the trained model file is missing.

## Files
- `student_performance.csv` — Documented 15-row sample dataset
- `train_model.py` — Trains and serializes the model bundle
- `app.py` — FastAPI REST inference service
- `deploy_app.py` — Web form + JSON API deployment app

## Prerequisites
- Python 3.10+
- Install dependencies:
  ```bash
