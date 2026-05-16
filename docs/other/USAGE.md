# Usage

## Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Generate Raw Telemetry

```bash
.venv/bin/python src/simulate.py --n_rides 500 --tamper_ratio 0.3 --output data/simulated/rides_raw.csv
```

## Preprocess and Build Features

```bash
.venv/bin/python src/preprocess.py \
  --input data/simulated/rides_raw.csv \
  --clean_output data/processed/rides_clean.csv \
  --features_output data/processed/features.csv
```

## Run Detection and Validation

```bash
.venv/bin/python src/detect.py --input data/processed/features.csv --output results/metrics
.venv/bin/python src/validate.py --features data/processed/features.csv --metrics_dir results/metrics
```

## Train and Serialize the Model

```bash
.venv/bin/python src/train.py --features data/processed/features.csv --output model/isoforest.joblib
```

## Run Inference on New Data

```bash
.venv/bin/python src/predict.py --features data/processed/features.csv --model model/isoforest.joblib
```

Output is written to `results/metrics/predictions.csv` with columns: `ride_id`, `verdict`, `confidence`, `anomaly_score`.

## Generate Figures and Report

```bash
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python src/visualize.py --base_dir . --output_dir results/figures
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python scripts/build_report.py
```

## Regenerate Notebooks

```bash
.venv/bin/python scripts/generate_notebooks.py
```
