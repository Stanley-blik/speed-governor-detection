from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


FIGURE_STYLE = "whitegrid"


def export_current_figure(output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    return path


def load_inputs(base_dir: str = ".") -> dict[str, pd.DataFrame]:
    root = Path(base_dir)
    return {
        "raw": pd.read_csv(root / "data/simulated/rides_raw.csv"),
        "features": pd.read_csv(root / "data/processed/features.csv"),
        "zscore": pd.read_csv(root / "results/metrics/zscore_results.csv"),
        "isoforest": pd.read_csv(root / "results/metrics/isoforest_results.csv"),
        "dbscan": pd.read_csv(root / "results/metrics/dbscan_results.csv"),
        "ensemble": pd.read_csv(root / "results/metrics/ensemble_results.csv"),
        "evaluation": pd.read_csv(root / "results/metrics/evaluation_summary.csv"),
        "cv": pd.read_csv(root / "results/metrics/cv_report.csv"),
    }


def plot_sample_ride(raw: pd.DataFrame, tampered: bool, output_dir: Path, filename: str) -> None:
    ride_id = raw.loc[raw["is_tampered"] == tampered, "ride_id"].iloc[0]
    ride = raw.loc[raw["ride_id"] == ride_id]
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=ride, x="timestamp", y="speed_kmh", linewidth=1.2)
    plt.axhline(80.0, color="crimson", linestyle="--", linewidth=1.0, label="Governor limit")
    plt.title(f"Ride profile: {ride_id}")
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (km/h)")
    plt.legend()
    export_current_figure(output_dir, filename)


def plot_true_label_scatter(features: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=features,
        x="max_speed",
        y="governor_breach_duration",
        hue="is_tampered",
        palette={False: "#1f77b4", True: "#d62728"},
        alpha=0.75,
    )
    plt.title("Feature space by true tamper label")
    export_current_figure(output_dir, "feature_space_true_labels.png")


def plot_isoforest_scatter(ensemble: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=ensemble,
        x="max_speed",
        y="governor_breach_duration",
        hue="isoforest_prediction",
        palette={0: "#2ca02c", 1: "#ff7f0e"},
        alpha=0.75,
    )
    plt.title("Feature space by Isolation Forest prediction")
    export_current_figure(output_dir, "feature_space_isoforest.png")


def plot_dbscan_clusters(dbscan: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=dbscan,
        x="pca_component_1",
        y="pca_component_2",
        hue="dbscan_cluster",
        palette="tab10",
        alpha=0.8,
    )
    plt.title("DBSCAN clusters in PCA space")
    export_current_figure(output_dir, "dbscan_pca_clusters.png")


def plot_anomaly_score_distribution(isoforest: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 4))
    sns.histplot(isoforest["isoforest_raw_score"], bins=30, kde=True, color="#4c78a8")
    plt.title("Isolation Forest anomaly score distribution")
    plt.xlabel("Raw anomaly score")
    export_current_figure(output_dir, "anomaly_score_distribution.png")


def plot_roc_curve(ensemble: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    RocCurveDisplay.from_predictions(
        ensemble["is_tampered"].astype(int),
        -ensemble["isoforest_raw_score"],
        ax=ax,
    )
    ax.set_title("Isolation Forest ROC curve")
    export_current_figure(output_dir, "isoforest_roc_curve.png")


def plot_confusion_matrices(ensemble: pd.DataFrame, output_dir: Path) -> None:
    truth = ensemble["is_tampered"].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    model_specs = [
        ("Z-Score", ensemble["zscore_prediction"]),
        ("Isolation Forest", ensemble["isoforest_prediction"]),
        ("DBSCAN", ensemble["dbscan_prediction"]),
    ]
    for axis, (title, prediction) in zip(axes, model_specs):
        ConfusionMatrixDisplay.from_predictions(truth, prediction, ax=axis, colorbar=False)
        axis.set_title(title)
    export_current_figure(output_dir, "confusion_matrices.png")


def plot_f1_comparison(evaluation: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 4))
    sns.barplot(data=evaluation, x="model", y="f1_score", hue="model", palette="crest", legend=False)
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.title("F1-score comparison across models")
    export_current_figure(output_dir, "f1_comparison.png")


def plot_cv_boxplot(cv_report: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(6, 4))
    sns.boxplot(y=cv_report["f1_score"], color="#72b7b2")
    sns.stripplot(y=cv_report["f1_score"], color="#1f1f1f", size=6)
    plt.ylim(0, 1)
    plt.title("Isolation Forest cross-validation F1")
    export_current_figure(output_dir, "cv_f1_boxplot.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SpeedSentinel visualizations.")
    parser.add_argument("--base_dir", default=".")
    parser.add_argument("--output_dir", default="results/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sns.set_theme(style=FIGURE_STYLE)
    inputs = load_inputs(args.base_dir)
    output_dir = Path(args.output_dir)
    plot_sample_ride(inputs["raw"], tampered=False, output_dir=output_dir, filename="sample_normal_ride.png")
    plot_sample_ride(inputs["raw"], tampered=True, output_dir=output_dir, filename="sample_tampered_ride.png")
    plot_true_label_scatter(inputs["features"], output_dir)
    plot_isoforest_scatter(inputs["ensemble"], output_dir)
    plot_dbscan_clusters(inputs["dbscan"], output_dir)
    plot_anomaly_score_distribution(inputs["isoforest"], output_dir)
    plot_roc_curve(inputs["ensemble"], output_dir)
    plot_confusion_matrices(inputs["ensemble"], output_dir)
    plot_f1_comparison(inputs["evaluation"], output_dir)
    plot_cv_boxplot(inputs["cv"], output_dir)
    print(f"Figures written to {output_dir}")


if __name__ == "__main__":
    main()
