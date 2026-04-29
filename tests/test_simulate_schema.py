from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "ride_id",
    "timestamp",
    "speed_kmh",
    "acceleration_ms2",
    "is_tampered",
]


def main() -> int:
    dataset_path = Path("data/simulated/rides_raw.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Expected dataset at {dataset_path}")

    frame = pd.read_csv(dataset_path)
    assert frame.columns.tolist() == EXPECTED_COLUMNS, frame.columns.tolist()
    assert pd.api.types.is_string_dtype(frame["ride_id"])
    assert pd.api.types.is_float_dtype(frame["timestamp"])
    assert pd.api.types.is_float_dtype(frame["speed_kmh"])
    assert pd.api.types.is_float_dtype(frame["acceleration_ms2"])
    assert pd.api.types.is_bool_dtype(frame["is_tampered"])
    assert frame["ride_id"].nunique() == 500
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
