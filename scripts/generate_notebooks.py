from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
BOOTSTRAP = (
    "from pathlib import Path\n"
    "import sys\n"
    "ROOT = Path.cwd().resolve().parent\n"
    "if str(ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(ROOT))\n"
)


def write_notebook(path: Path, cells: list[nbf.NotebookNode]) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3.14"}
    path.write_text(nbf.writes(notebook), encoding="utf-8")


def notebook_01() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# SpeedSentinel Notebook 01\n\nThis notebook introduces the research context and generates the synthetic telemetry dataset used by the project."
        ),
        nbf.v4.new_code_cell(
            BOOTSTRAP
            + "from src.simulate import generate_batch\n"
            "import pandas as pd\n"
            "rows = generate_batch(n_rides=500, tamper_ratio=0.3, seed=42)\n"
            "df = pd.DataFrame(rows)\n"
            "df.head()"
        ),
        nbf.v4.new_code_cell("df.shape"),
        nbf.v4.new_code_cell("df['is_tampered'].value_counts().rename({False: 'normal', True: 'tampered'})"),
        nbf.v4.new_code_cell(
            "sample_ids = {\n"
            "    'normal': df.loc[df['is_tampered'] == False, 'ride_id'].iloc[0],\n"
            "    'tampered': df.loc[df['is_tampered'] == True, 'ride_id'].iloc[0],\n"
            "}\n"
            "sample_ids"
        ),
    ]
    write_notebook(NOTEBOOKS / "01_data_simulation.ipynb", cells)


def notebook_02() -> None:
    cells = [
        nbf.v4.new_markdown_cell("# SpeedSentinel Notebook 02\n\nThis notebook runs preprocessing and inspects the engineered feature space."),
        nbf.v4.new_code_cell(
            BOOTSTRAP
            + "from src.preprocess import load_raw_csv, preprocess_frame\n"
            "raw = load_raw_csv(ROOT / 'data/simulated/rides_raw.csv')\n"
            "cleaned, features = preprocess_frame(raw)\n"
            "cleaned.shape, features.shape"
        ),
        nbf.v4.new_code_cell("features.describe().T"),
        nbf.v4.new_code_cell("features.corr(numeric_only=True)"),
        nbf.v4.new_markdown_cell(
            "The synthetic tampered rides separate most clearly on maximum speed, breach duration, and 95th percentile speed."
        ),
    ]
    write_notebook(NOTEBOOKS / "02_eda_preprocessing.ipynb", cells)


def notebook_03() -> None:
    cells = [
        nbf.v4.new_markdown_cell("# SpeedSentinel Notebook 03\n\nThis notebook compares the anomaly detection models and their unified verdict."),
        nbf.v4.new_code_cell(
            BOOTSTRAP
            + "import pandas as pd\n"
            "zscore = pd.read_csv(ROOT / 'results/metrics/zscore_results.csv')\n"
            "isoforest = pd.read_csv(ROOT / 'results/metrics/isoforest_results.csv')\n"
            "dbscan = pd.read_csv(ROOT / 'results/metrics/dbscan_results.csv')\n"
            "ensemble = pd.read_csv(ROOT / 'results/metrics/ensemble_results.csv')\n"
            "zscore[['ride_id','zscore_prediction','zscore_trigger_features']].head()"
        ),
        nbf.v4.new_code_cell("isoforest[['ride_id','isoforest_raw_score','isoforest_prediction']].head()"),
        nbf.v4.new_code_cell("dbscan[['ride_id','dbscan_cluster','dbscan_prediction']].head()"),
        nbf.v4.new_code_cell("ensemble[['ride_id','ensemble_votes','ensemble_prediction','final_verdict']].head()"),
    ]
    write_notebook(NOTEBOOKS / "03_anomaly_detection.ipynb", cells)


def notebook_04() -> None:
    cells = [
        nbf.v4.new_markdown_cell("# SpeedSentinel Notebook 04\n\nThis notebook reviews validation metrics, cross-validation stability, and deployment considerations."),
        nbf.v4.new_code_cell(
            BOOTSTRAP
            + "import pandas as pd\n"
            "evaluation = pd.read_csv(ROOT / 'results/metrics/evaluation_summary.csv')\n"
            "cv = pd.read_csv(ROOT / 'results/metrics/cv_report.csv')\n"
            "evaluation"
        ),
        nbf.v4.new_code_cell("cv"),
        nbf.v4.new_markdown_cell(
            "Isolation Forest and the ensemble currently outperform the z-score baseline and DBSCAN on the synthetic dataset, though the F1 score remains below the target threshold of 0.85."
        ),
        nbf.v4.new_markdown_cell(
            "## Limitations\n\nThe current validation is simulation-bound and assumes consistent sensor quality, meaning field deployment will require new calibration and robustness checks."
        ),
    ]
    write_notebook(NOTEBOOKS / "04_validation_results.ipynb", cells)


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()


if __name__ == "__main__":
    main()
