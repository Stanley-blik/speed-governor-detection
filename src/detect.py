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
