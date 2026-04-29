from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold


FEATURE_COLUMNS = [
    "max_speed",
    "sustained_speed_ratio",
    "accel_spike_count",
    "speed_variance",
    "governor_breach_duration",
    "speed_percentile_95",
]


def load_results(metrics_dir: str) -> dict[str, pd.DataFrame]:
    base = Path(metrics_dir)
    return {
        "zscore": pd.read_csv(base / "zscore_results.csv"),
        "isoforest": pd.read_csv(base / "isoforest_results.csv"),
        "dbscan": pd.read_csv(base / "dbscan_results.csv"),
        "ensemble": pd.read_csv(base / "ensemble_results.csv"),
    }


def build_evaluation_summary(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ensemble = results["ensemble"]
    truth = ensemble["is_tampered"].astype(int)
    rows = []
    model_specs = [
        ("Z-Score Baseline", results["zscore"]["zscore_prediction"], results["zscore"]["zscore_max_abs"]),
        ("Isolation Forest", results["isoforest"]["isoforest_prediction"], -results["isoforest"]["isoforest_raw_score"]),
        ("DBSCAN", results["dbscan"]["dbscan_prediction"], results["dbscan"]["dbscan_prediction"]),
        ("Ensemble", ensemble["ensemble_prediction"], ensemble["ensemble_votes"]),
    ]
    for model_name, predictions, scores in model_specs:
        tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
        roc_auc = roc_auc_score(truth, scores) if len(np.unique(truth)) > 1 else np.nan
        rows.append(
            {
                "model": model_name,
                "precision": precision_score(truth, predictions, zero_division=0),
                "recall": recall_score(truth, predictions, zero_division=0),
                "f1_score": f1_score(truth, predictions, zero_division=0),
                "roc_auc": roc_auc,
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            }
        )
    return pd.DataFrame(rows)


def run_isoforest_cross_validation(features: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    values = features[FEATURE_COLUMNS]
    truth = features["is_tampered"].astype(int)
    rows = []
    for fold_index, (train_index, test_index) in enumerate(kfold.split(values), start=1):
        train_values = values.iloc[train_index]
        test_values = values.iloc[test_index]
        test_truth = truth.iloc[test_index]
        model = IsolationForest(contamination=0.3, random_state=42)
        model.fit(train_values)
        predictions = (model.predict(test_values) == -1).astype(int)
        rows.append({"fold": fold_index, "f1_score": f1_score(test_truth, predictions, zero_division=0)})
    report = pd.DataFrame(rows)
    report["mean_f1"] = report["f1_score"].mean()
    report["std_f1"] = report["f1_score"].std(ddof=0)
    return report


def export_frame(frame: pd.DataFrame, output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate SpeedSentinel model outputs.")
    parser.add_argument("--features", default="data/processed/features.csv")
    parser.add_argument("--metrics_dir", default="results/metrics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = load_results(args.metrics_dir)
    evaluation = build_evaluation_summary(results)
    export_frame(evaluation, f"{args.metrics_dir}/evaluation_summary.csv")
    features = pd.read_csv(args.features)
    cv_report = run_isoforest_cross_validation(features)
    export_frame(cv_report, f"{args.metrics_dir}/cv_report.csv")
    print("Validation outputs written to results/metrics")


if __name__ == "__main__":
    main()
