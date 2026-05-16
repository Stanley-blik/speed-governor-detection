from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "max_speed",
    "sustained_speed_ratio",
    "accel_spike_count",
    "speed_variance",
    "governor_breach_duration",
    "speed_percentile_95",
]


def load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run src/train.py first.")
    return joblib.load(path)


def predict(model, features_path: str) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    values = features[FEATURE_COLUMNS]
    raw_scores = model.score_samples(values)
    predictions = (model.predict(values) == -1).astype(int)
    score_min, score_max = raw_scores.min(), raw_scores.max()
    scale = score_max - score_min
    confidence = np.where(scale == 0, 0.0, (1.0 - (raw_scores - score_min) / scale)).round(4)
    results = features[["ride_id"]].copy()
    results["verdict"] = np.where(predictions == 1, "TAMPERED", "NORMAL")
    results["confidence"] = confidence
    results["anomaly_score"] = raw_scores.round(6)
    return results


def export(results: pd.DataFrame, output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SpeedSentinel inference on a feature matrix.")
    parser.add_argument("--features", default="data/processed/features.csv")
    parser.add_argument("--model", default="model/isoforest.joblib")
    parser.add_argument("--output", default="results/metrics/predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model)
    results = predict(model, args.features)
    path = export(results, args.output)
    tampered = (results["verdict"] == "TAMPERED").sum()
    print(f"Scored {len(results)} rides — {tampered} flagged as TAMPERED -> {path}")


if __name__ == "__main__":
    main()
