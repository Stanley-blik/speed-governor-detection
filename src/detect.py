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
    results["zscore_trigger_features"] = results["zscore_trigger_features"].fillna("")
    results["zscore_prediction"] = results["zscore_flagged"].astype(int)
    return results


def fit_isolation_forest(frame: pd.DataFrame, contamination: float = 0.3, random_state: int = 42) -> tuple[IsolationForest, pd.DataFrame]:
    model = IsolationForest(contamination=contamination, random_state=random_state)
    values = frame[FEATURE_COLUMNS]
    model.fit(values)
    results = frame.copy()
    raw_predictions = model.predict(values)
    results["isoforest_raw_score"] = model.score_samples(values)
    results["isoforest_prediction"] = (raw_predictions == -1).astype(int)
    score_min = results["isoforest_raw_score"].min()
    score_max = results["isoforest_raw_score"].max()
    scale = score_max - score_min
    if scale == 0:
        results["isoforest_confidence"] = 0.0
    else:
        normalized = (results["isoforest_raw_score"] - score_min) / scale
        results["isoforest_confidence"] = (1.0 - normalized).round(6)
    return model, results


def run_dbscan(frame: pd.DataFrame, eps: float = 1.6, min_samples: int = 10) -> pd.DataFrame:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(frame[FEATURE_COLUMNS])
    results = frame.copy()
    results["dbscan_cluster"] = labels
    results["dbscan_prediction"] = (labels == -1).astype(int)
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(frame[FEATURE_COLUMNS])
    results["pca_component_1"] = components[:, 0]
    results["pca_component_2"] = components[:, 1]
    cluster_summary = []
    grouped = results.groupby("dbscan_cluster")
    for cluster_label, cluster_frame in grouped:
        cluster_summary.append(
            {
                "dbscan_cluster": cluster_label,
                "cluster_size": int(len(cluster_frame)),
                "cluster_mean_max_speed": cluster_frame["max_speed"].mean(),
                "cluster_mean_breach_duration": cluster_frame["governor_breach_duration"].mean(),
            }
        )
    summary = pd.DataFrame(cluster_summary)
    return results.merge(summary, on="dbscan_cluster", how="left")


def apply_ensemble(frame: pd.DataFrame) -> pd.DataFrame:
    results = frame.copy()
    vote_columns = ["zscore_prediction", "isoforest_prediction", "dbscan_prediction"]
    results["ensemble_votes"] = results[vote_columns].sum(axis=1)
    results["ensemble_prediction"] = (results["ensemble_votes"] >= 2).astype(int)
    results["final_verdict"] = np.where(results["ensemble_prediction"] == 1, "TAMPERED", "NORMAL")
    return results


def export_frame(frame: pd.DataFrame, output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SpeedSentinel anomaly detection models.")
    parser.add_argument("--input", default="data/processed/features.csv")
    parser.add_argument("--method", default="all", choices=["all", "zscore", "isoforest", "dbscan", "ensemble"])
    parser.add_argument("--output", default="results/metrics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_feature_matrix(args.input)
    zscore = apply_zscore_threshold(compute_zscores(frame))
    export_frame(zscore, f"{args.output}/zscore_results.csv")
    _, isoforest = fit_isolation_forest(frame)
    export_frame(isoforest, f"{args.output}/isoforest_results.csv")
    dbscan = run_dbscan(frame)
    export_frame(dbscan, f"{args.output}/dbscan_results.csv")
    merged = zscore.merge(
        isoforest[["ride_id", "isoforest_raw_score", "isoforest_prediction", "isoforest_confidence"]],
        on="ride_id",
    ).merge(
        dbscan[
            [
                "ride_id",
                "dbscan_cluster",
                "dbscan_prediction",
                "pca_component_1",
                "pca_component_2",
                "cluster_size",
                "cluster_mean_max_speed",
                "cluster_mean_breach_duration",
            ]
        ],
        on="ride_id",
    )
    ensemble = apply_ensemble(merged)
    export_frame(ensemble, f"{args.output}/ensemble_results.csv")
    print(f"Detection outputs written to {args.output}")


if __name__ == "__main__":
    main()
