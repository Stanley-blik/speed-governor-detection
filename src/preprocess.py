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


def prepare_timestamps(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["timestamp"] = prepared["timestamp"].astype(float)
    prepared = prepared.sort_values(["ride_id", "timestamp"]).reset_index(drop=True)
    ride_duration = prepared.groupby("ride_id")["timestamp"].transform(lambda series: series.max() - series.min())
    prepared["ride_duration_seconds"] = ride_duration.astype(float)
    return prepared


def split_by_ride(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {ride_id: ride.copy() for ride_id, ride in frame.groupby("ride_id", sort=True)}


def summarize_ride_durations(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby("ride_id", as_index=False)
        .agg(
            ride_start=("timestamp", "min"),
            ride_end=("timestamp", "max"),
            ride_duration_seconds=("ride_duration_seconds", "max"),
        )
        .sort_values("ride_id")
        .reset_index(drop=True)
    )
    return summary


def drop_speed_outliers(frame: pd.DataFrame, max_speed_kmh: float = 200.0) -> pd.DataFrame:
    return frame.loc[frame["speed_kmh"].between(0.0, max_speed_kmh)].copy()


def detect_time_gaps(frame: pd.DataFrame, max_gap_seconds: float = 5.0) -> pd.DataFrame:
    checked = frame.copy()
    checked["time_gap_seconds"] = checked.groupby("ride_id")["timestamp"].diff().fillna(1.0)
    gap_flags = checked.groupby("ride_id")["time_gap_seconds"].transform(lambda series: bool((series > max_gap_seconds).any()))
    checked["has_large_gap"] = gap_flags
    return checked


def drop_duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop_duplicates(subset=EXPECTED_COLUMNS).reset_index(drop=True)


def filter_short_rides(frame: pd.DataFrame, min_duration_seconds: float = 60.0) -> pd.DataFrame:
    valid_rides = frame.groupby("ride_id")["ride_duration_seconds"].max()
    keep_ids = valid_rides.loc[valid_rides >= min_duration_seconds].index
    return frame.loc[frame["ride_id"].isin(keep_ids)].reset_index(drop=True)


def add_minmax_normalized_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in ["speed_kmh", "acceleration_ms2"]:
        minimum = normalized[column].min()
        maximum = normalized[column].max()
        scale = maximum - minimum
        normalized[f"{column}_minmax"] = 0.0 if scale == 0 else (normalized[column] - minimum) / scale
    return normalized


def add_ride_level_zscores(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in ["speed_kmh", "acceleration_ms2"]:
        grouped = normalized.groupby("ride_id")[column]
        means = grouped.transform("mean")
        stds = grouped.transform("std").fillna(0.0)
        normalized[f"{column}_zscore"] = ((normalized[column] - means) / stds.replace(0.0, 1.0)).fillna(0.0)
    return normalized


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return add_ride_level_zscores(add_minmax_normalized_columns(frame))


def feature_max_speed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("ride_id", as_index=False)["speed_kmh"].max().rename(columns={"speed_kmh": "max_speed"})


def feature_sustained_speed_ratio(frame: pd.DataFrame, threshold_kmh: float = 80.0) -> pd.DataFrame:
    ratio = (
        frame.assign(is_above_limit=frame["speed_kmh"] > threshold_kmh)
        .groupby("ride_id", as_index=False)["is_above_limit"]
        .mean()
        .rename(columns={"is_above_limit": "sustained_speed_ratio"})
    )
    return ratio


def feature_accel_spike_count(frame: pd.DataFrame, threshold_ms2: float = 3.0) -> pd.DataFrame:
    spikes = (
        frame.assign(is_spike=frame["acceleration_ms2"] > threshold_ms2)
        .groupby("ride_id", as_index=False)["is_spike"]
        .sum()
        .rename(columns={"is_spike": "accel_spike_count"})
    )
    return spikes


def feature_speed_variance(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("ride_id", as_index=False)["speed_kmh"]
        .var()
        .fillna(0.0)
        .rename(columns={"speed_kmh": "speed_variance"})
    )


def feature_governor_breach_duration(frame: pd.DataFrame, threshold_kmh: float = 80.0) -> pd.DataFrame:
    breaches = (
        frame.assign(governor_breach_seconds=(frame["speed_kmh"] > threshold_kmh).astype(float))
        .groupby("ride_id", as_index=False)["governor_breach_seconds"]
        .sum()
        .rename(columns={"governor_breach_seconds": "governor_breach_duration"})
    )
    return breaches


def feature_speed_percentile_95(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("ride_id", as_index=False)["speed_kmh"]
        .quantile(0.95)
        .rename(columns={"speed_kmh": "speed_percentile_95"})
    )


def assemble_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    base = frame.groupby("ride_id", as_index=False)["is_tampered"].max()
    features = base.merge(feature_max_speed(frame), on="ride_id")
    features = features.merge(feature_sustained_speed_ratio(frame), on="ride_id")
    features = features.merge(feature_accel_spike_count(frame), on="ride_id")
    features = features.merge(feature_speed_variance(frame), on="ride_id")
    features = features.merge(feature_governor_breach_duration(frame), on="ride_id")
    features = features.merge(feature_speed_percentile_95(frame), on="ride_id")
    return features.sort_values("ride_id").reset_index(drop=True)


def preprocess_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = prepare_timestamps(frame)
    prepared = drop_speed_outliers(prepared)
    prepared = detect_time_gaps(prepared)
    prepared = drop_duplicate_rows(prepared)
    prepared = filter_short_rides(prepared)
    cleaned = normalize_frame(prepared)
    features = assemble_feature_matrix(cleaned)
    return cleaned, features


def export_frame(frame: pd.DataFrame, output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw SpeedSentinel telemetry.")
    parser.add_argument("--input", default="data/simulated/rides_raw.csv", help="Path to raw telemetry CSV.")
    parser.add_argument(
        "--clean_output",
        default="data/processed/rides_clean.csv",
        help="Path to cleaned telemetry CSV.",
    )
    parser.add_argument(
        "--features_output",
        default="data/processed/features.csv",
        help="Path to ride-level feature matrix CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_raw_csv(args.input)
    cleaned, features = preprocess_frame(raw)
    clean_path = export_frame(cleaned, args.clean_output)
    feature_path = export_frame(features, args.features_output)
    print(f"Cleaned telemetry rows: {len(cleaned)} -> {clean_path}")
    print(f"Feature rows: {len(features)} -> {feature_path}")


if __name__ == "__main__":
    main()
