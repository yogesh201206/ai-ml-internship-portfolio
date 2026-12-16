import json
import os
from joblib import dump
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "study_hours_per_week",
    "attendance_pct",
    "practice_tests_completed",
]
TARGET_COL = "exam_score"


def main(csv_path: str = "student_performance.csv", artifact_path: str = "model_artifact.joblib") -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")

    df = pd.read_csv(csv_path).dropna(subset=FEATURE_COLS + [TARGET_COL]).reset_index(drop=True)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    metadata = {
        "model_type": "StandardScaler + Ridge",
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "train_bounds": {
            col: [float(X_train[col].min()), float(X_train[col].max())]
            for col in FEATURE_COLS
        },
    }

    dump({"pipeline": pipeline, "metadata": metadata}, artifact_path)
    with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {artifact_path} | MAE: {metadata['mae']} | R2: {metadata['r2']}")


if __name__ == "__main__":
    main()
