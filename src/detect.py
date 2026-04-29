from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = [
    "max_speed",
    "sustained_speed_ratio",
    "accel_spike_count",
    "speed_variance",
    "governor_breach_duration",
    "speed_percentile_95",
]


def load_feature_matrix(input_path: str) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    required = ["ride_id", "is_tampered", *FEATURE_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return frame[required].copy()


def compute_zscores(frame: pd.DataFrame) -> pd.DataFrame:
    scored = frame.copy()
    for column in FEATURE_COLUMNS:
        mean = scored[column].mean()
        std = scored[column].std()
        if std == 0 or np.isnan(std):
            scored[f"{column}_zscore"] = 0.0
        else:
            scored[f"{column}_zscore"] = (scored[column] - mean) / std
    return scored


def apply_zscore_threshold(scored: pd.DataFrame, threshold: float = 2.5) -> pd.DataFrame:
    results = scored.copy()
    zscore_columns = [f"{column}_zscore" for column in FEATURE_COLUMNS]
    results["zscore_max_abs"] = results[zscore_columns].abs().max(axis=1)
    results["zscore_flagged"] = results["zscore_max_abs"] > threshold
    trigger_columns = []
    for _, row in results.iterrows():
        triggered = [
            column for column in FEATURE_COLUMNS if abs(row[f"{column}_zscore"]) > threshold
        ]
        trigger_columns.append(",".join(triggered) if triggered else "")
    results["zscore_trigger_features"] = trigger_columns
    results["zscore_prediction"] = results["zscore_flagged"].astype(int)
    return results
