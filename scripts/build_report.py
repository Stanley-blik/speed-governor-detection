from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIGURES_DIR = ROOT / "results/figures"
METRICS_DIR = ROOT / "results/metrics"


def add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, title, fontsize=20, fontweight="bold")
    y = 0.88
    for line in lines:
        fig.text(0.08, y, line, fontsize=11, va="top")
        y -= 0.035
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf: PdfPages, title: str, image_path: Path) -> None:
    image = mpimg.imread(image_path)
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.imshow(image)
    ax.axis("off")
    fig.suptitle(title, fontsize=18, y=0.97)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    evaluation = pd.read_csv(METRICS_DIR / "evaluation_summary.csv")
    cv = pd.read_csv(METRICS_DIR / "cv_report.csv")
    pdf_path = REPORT_DIR / "SpeedSentinel_Report.pdf"
    best_model = evaluation.sort_values("f1_score", ascending=False).iloc[0]

    with PdfPages(pdf_path) as pdf:
        add_text_page(
            pdf,
            "SpeedSentinel Report",
            [
                "Abstract",
                "SpeedSentinel investigates speed governor tampering detection in Kenyan motorcycles using synthetic telemetry and anomaly detection models.",
                "",
                "Methodology",
                "The pipeline simulates ride telemetry, preprocesses it into ride-level features, and evaluates Z-score thresholding, Isolation Forest, DBSCAN, and an ensemble voter.",
                "",
                "Results",
                f"Best model by F1-score: {best_model['model']} ({best_model['f1_score']:.3f}).",
                f"Isolation Forest cross-validation mean F1: {cv['mean_f1'].iloc[0]:.3f} with std {cv['std_f1'].iloc[0]:.3f}.",
                "",
                "Discussion",
                "Isolation Forest and the ensemble outperform the statistical baseline on the current synthetic dataset, but the target F1-score threshold of 0.85 has not yet been reached.",
                "",
                "Conclusion",
                "The project demonstrates a viable research prototype and a deployment path for edge-based tamper screening, with field validation remaining the primary next step.",
            ],
        )
        add_image_page(pdf, "Sample Tampered Ride", FIGURES_DIR / "sample_tampered_ride.png")
        add_image_page(pdf, "Model F1 Comparison", FIGURES_DIR / "f1_comparison.png")
        add_image_page(pdf, "Isolation Forest ROC Curve", FIGURES_DIR / "isoforest_roc_curve.png")

    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
