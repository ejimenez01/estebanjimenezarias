"""
monitoring/drift.py
MLflow experiment tracking + Evidently drift detection.

Usage:
  # Log a training run
  python monitoring/drift.py --mode log_training

  # Check for drift against a sample of recent predictions
  python monitoring/drift.py --mode check_drift
"""

import os
import sys
import argparse
import json
import pandas as pd
import numpy as np
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODELS_DIR   = "models"
MLFLOW_URI   = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT   = "phishing-email-detection"


# ---------------------------------------------------------------------------
# MLflow experiment tracking
# ---------------------------------------------------------------------------

def log_training_run(results_csv: str = "models/benchmark_results.csv"):
    """
    Log benchmark results from training to MLflow.
    Call this after src/train.py completes.
    """
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed — pip install mlflow")
        return

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    if not os.path.exists(results_csv):
        print(f"No benchmark CSV found at {results_csv}. Run src/train.py first.")
        return

    results = pd.read_csv(results_csv)

    with mlflow.start_run(run_name="benchmark_run"):
        # Log each model as a child run
        for _, row in results.iterrows():
            with mlflow.start_run(run_name=row["Model"], nested=True):
                mlflow.log_metrics({
                    "accuracy":  row["Accuracy"]  / 100,
                    "precision": row["Precision"] / 100,
                    "recall":    row["Recall"]    / 100,
                    "f1":        row["F1"]        / 100,
                    "train_time_s": row.get("Train_time_s", 0),
                })
                mlflow.log_param("model_name", row["Model"])

        # Log the best model artefact
        best_path = os.path.join(MODELS_DIR, "best_model.joblib")
        if os.path.exists(best_path):
            mlflow.log_artifact(best_path, artifact_path="model")
            mlflow.log_artifact(os.path.join(MODELS_DIR, "vectorizer.joblib"),
                                artifact_path="model")

        # Log plots
        for img in ["benchmark.png", "confusion_matrix.png"]:
            img_path = os.path.join(MODELS_DIR, img)
            if os.path.exists(img_path):
                mlflow.log_artifact(img_path, artifact_path="plots")

    print(f"Training run logged to MLflow at {MLFLOW_URI}")
    print(f"View at: {MLFLOW_URI}/#/experiments")


# ---------------------------------------------------------------------------
# Evidently drift detection
# ---------------------------------------------------------------------------

def check_drift(reference_csv: str = "data/Phishing_Email.csv",
                log_path: str = "monitoring/prediction_log.jsonl"):
    """
    Compare reference dataset distribution against recent predictions.
    Saves an HTML drift report.
    """
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.metrics import DatasetDriftMetric
    except ImportError:
        print("evidently not installed — pip install evidently")
        return

    # Load reference data (training distribution)
    if not os.path.exists(reference_csv):
        print(f"Reference CSV not found at {reference_csv}")
        return

    ref_df = pd.read_csv(reference_csv)
    ref_df.columns = [c.strip() for c in ref_df.columns]
    ref_df["is_phishing"] = (ref_df["Email Type"].str.strip() == "Phishing Email").astype(int)

    # Build structural feature reference
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.features import extract_structural_features
    ref_features = extract_structural_features(ref_df)
    ref_features["is_phishing"] = ref_df["is_phishing"].values

    # Load recent prediction log
    if not os.path.exists(log_path):
        print(f"No prediction log at {log_path} — run some predictions first")
        _create_synthetic_drift_demo(ref_features)
        return

    recent_rows = []
    with open(log_path) as f:
        for line in f:
            try:
                recent_rows.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    if len(recent_rows) < 10:
        print(f"Only {len(recent_rows)} predictions logged. Need ≥10 for drift analysis.")
        _create_synthetic_drift_demo(ref_features)
        return

    current_df = pd.DataFrame(recent_rows)
    current_df["is_phishing"] = (current_df["label"] == "Phishing Email").astype(int)
    # Keep only overlapping columns
    common_cols = [c for c in ref_features.columns if c in current_df.columns]
    if not common_cols:
        print("No overlapping columns between reference and current data.")
        return

    # Run Evidently report
    report = Report(metrics=[DataDriftPreset(), DatasetDriftMetric()])
    report.run(
        reference_data=ref_features[common_cols].sample(min(500, len(ref_features))),
        current_data=current_df[common_cols],
    )

    output_path = "monitoring/drift_report.html"
    os.makedirs("monitoring", exist_ok=True)
    report.save_html(output_path)
    print(f"Drift report saved → {output_path}")
    print("Open it in your browser: open monitoring/drift_report.html")


def _create_synthetic_drift_demo(ref_features: pd.DataFrame):
    """Create a demo drift report with synthetic 'current' data."""
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
    except ImportError:
        return

    print("Creating synthetic drift demo (no real predictions logged yet)…")
    # Simulate drift: new emails have more URLs (attacker pattern change)
    current = ref_features.sample(200, replace=True).copy()
    current["url_count"] = current["url_count"] * 2 + np.random.poisson(1, size=len(current))
    current["caps_ratio"] = np.clip(current["caps_ratio"] * 1.5, 0, 1)

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=ref_features.sample(min(500, len(ref_features))),
        current_data=current,
    )
    os.makedirs("monitoring", exist_ok=True)
    report.save_html("monitoring/drift_report_demo.html")
    print("Demo drift report saved → monitoring/drift_report_demo.html")


# ---------------------------------------------------------------------------
# Prediction logger (called from app/main.py)
# ---------------------------------------------------------------------------

def append_prediction_log(entry: dict, log_path: str = "monitoring/prediction_log.jsonl"):
    """Append a single prediction to the JSONL log file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitoring utilities")
    parser.add_argument(
        "--mode",
        choices=["log_training", "check_drift"],
        required=True,
        help="log_training: log benchmark to MLflow | check_drift: run Evidently report",
    )
    args = parser.parse_args()

    if args.mode == "log_training":
        log_training_run()
    elif args.mode == "check_drift":
        check_drift()
