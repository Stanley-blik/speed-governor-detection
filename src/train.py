from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "max_speed",
    "sustained_speed_ratio",
    "accel_spike_count",
    "speed_variance",
    "governor_breach_duration",
    "speed_percentile_95",
]


def train(features_path: str, contamination: float = 0.3, random_state: int = 42) -> IsolationForest:
    features = pd.read_csv(features_path)
    missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    model = IsolationForest(contamination=contamination, random_state=random_state)
    model.fit(features[FEATURE_COLUMNS])
    return model


def save_model(model: IsolationForest, output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and serialize the SpeedSentinel Isolation Forest model.")
    parser.add_argument("--features", default="data/processed/features.csv")
    parser.add_argument("--output", default="model/isoforest.joblib")
    parser.add_argument("--contamination", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = train(args.features, contamination=args.contamination)
    path = save_model(model, args.output)
    print(f"Model saved to {path}")


if __name__ == "__main__":
    main()
