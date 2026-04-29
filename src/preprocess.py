from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "ride_id",
    "timestamp",
    "speed_kmh",
    "acceleration_ms2",
    "is_tampered",
]


@dataclass(slots=True)
class ValidationResult:
    frame: pd.DataFrame
    errors: list[str]


def load_raw_csv(input_path: str) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    extra = [column for column in frame.columns if column not in EXPECTED_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing columns: {missing}")
        if extra:
            details.append(f"unexpected columns: {extra}")
        raise ValueError("; ".join(details))
    return frame[EXPECTED_COLUMNS].copy()
