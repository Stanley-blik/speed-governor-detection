# 🏍️ SpeedSentinel
### Detecting Speed Governor Tampering in Kenyan Motorcycles Using Data-Driven Methods

<p align="center">
  <img src="https://img.shields.io/badge/status-active%20research-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/language-Python-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/domain-road%20safety-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ML-anomaly%20detection-orange?style=for-the-badge" />
</p>

---

## 📌 Overview

Kenya records over **3,000 motorcycle-related fatalities annually**, with boda bodas (motorcycle taxis) accounting for a disproportionate share. A significant contributing factor is the tampering of mandatory speed governors — devices legally required to cap speeds at **80 km/h** — which are routinely bypassed or disabled, allowing motorcycles to exceed safe operating speeds.

**SpeedSentinel** is a data-driven research system that detects speed governor tampering through anomaly detection on motorcycle speed and acceleration telemetry. The system is designed to be lightweight, interpretable, and deployable on low-cost hardware — making it viable for real-world enforcement in the Kenyan context.

---

## ❓ Research Question

> *How can abnormal speed patterns in Kenyan motorcycles be detected to identify tampering of speed governors and reduce accident risk?*

---

## 🏗️ System Architecture

```
Raw Telemetry (GPS + Accelerometer)
        │
        ▼
┌─────────────────────┐
│   Data Ingestion    │  ← Field data or simulated datasets
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Preprocessing      │  ← Cleaning, normalization, feature extraction
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Anomaly Detection  │  ← Isolation Forest · Z-score · DBSCAN
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Flagging & Report  │  ← Tampered / Not tampered + confidence score
└─────────────────────┘
```

---

## 📂 Repository Structure

```
SpeedSentinel/
├── data/
│   ├── raw/                    # Raw telemetry (real or simulated)
│   ├── processed/              # Cleaned, normalized datasets
│   └── simulated/              # Synthetic datasets with known labels
│
├── notebooks/
│   ├── 01_data_simulation.ipynb
│   ├── 02_eda_preprocessing.ipynb
│   ├── 03_anomaly_detection.ipynb
│   └── 04_validation_results.ipynb
│
├── src/
│   ├── simulate.py             # Synthetic data generator
│   ├── preprocess.py           # Cleaning & feature engineering
│   ├── detect.py               # Core anomaly detection logic
│   ├── train.py                # Train and serialize the Isolation Forest model
│   ├── predict.py              # Run inference using a saved model
│   ├── validate.py             # Evaluation & cross-validation
│   └── visualize.py            # Plotting utilities
│
├── model/
│   └── isoforest.joblib        # Serialized Isolation Forest (GitHub Release asset)
│
├── docs/other/
│   ├── METHODOLOGY.md
│   ├── DATASET.md
│   ├── RESULTS.md
│   ├── ROADMAP.md
│   ├── DEPLOYMENT.md
│   └── REFERENCES.md
│
├── results/
│   ├── figures/                # Anomaly plots, speed profiles
│   └── metrics/                # Evaluation reports (CSV)
│
├── report/
│   └── SpeedSentinel_Report.pdf
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔬 Methodology

### 1. Data Collection
Telemetry is collected via GPS and accelerometer sensors recording:
- Speed (km/h) over time
- Acceleration/deceleration patterns
- Riding event markers (start, stop, sustained high speed)

Where field data is unavailable, realistic datasets are generated synthetically using established boda boda riding profiles with and without governor constraints.

### 2. Feature Engineering
Key features extracted per riding segment:
| Feature | Description |
|---|---|
| `max_speed` | Peak speed in segment |
| `sustained_speed_ratio` | % of time above 80 km/h |
| `accel_spike_count` | Number of sharp acceleration events |
| `speed_variance` | Consistency of speed profile |
| `governor_breach_duration` | Cumulative seconds above limit |

### 3. Anomaly Detection Models
Three approaches are implemented and compared:

| Method | Type | Best For |
|---|---|---|
| **Z-Score Thresholding** | Statistical | Fast, interpretable baseline |
| **Isolation Forest** | Unsupervised ML | High-dimensional pattern detection |
| **DBSCAN** | Clustering | Grouping anomalous riding profiles |

### 4. Validation
Models are evaluated on held-out labeled data using:
- Precision, Recall, F1-Score
- ROC-AUC curve
- Confusion matrix analysis

---

## 🚀 Getting Started

### Prerequisites
```
Python 3.9+
```

### Installation
```bash
git clone https://github.com/Stanley-blik/speed-governor-detection.git
cd speed-governor-detection
pip install -r requirements.txt
```

### Run Detection
```bash
# Simulate a dataset
python src/simulate.py --output data/simulated/rides_raw.csv

# Preprocess and extract features
python src/preprocess.py --input data/simulated/rides_raw.csv

# Run full anomaly detection (Z-Score · Isolation Forest · DBSCAN · Ensemble)
python src/detect.py --input data/processed/features.csv --output results/metrics

# Train and serialize the Isolation Forest model
python src/train.py --features data/processed/features.csv --output model/isoforest.joblib

# Run inference on new data using the saved model
python src/predict.py --features data/processed/features.csv --model model/isoforest.joblib

# Visualize results
python src/visualize.py
```

---

## 📊 Results

Full results and figures are documented in [docs/other/RESULTS.md](docs/other/RESULTS.md).

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Z-Score Baseline | 0.976 | 0.273 | 0.427 | 0.778 |
| Isolation Forest | 0.780 | 0.780 | 0.780 | 0.907 |
| DBSCAN | 0.300 | 1.000 | 0.462 | 0.500 |
| Ensemble | 0.780 | 0.780 | 0.780 | 0.855 |

Isolation Forest achieves the strongest balanced performance (F1: 0.78, AUC: 0.91). Cross-validation over 5 folds yields a mean F1 of 0.783 (±0.069), confirming stability on the synthetic dataset.

---

## 🌍 Real-World Impact

A production version of this system could be deployed as:
- An onboard IoT device (e.g., Raspberry Pi Zero) logging and flagging rides in real time
- A backend service ingesting telemetry from fleet management systems
- A regulatory tool for NTSA (National Transport and Safety Authority) enforcement

---

## 👥 Researchers

| Name | Role |
|---|---|
| **Denzel Limbe** | Lead Researcher · Algorithm Design · Report |
| **Stanley Isaac** | Co-Researcher · Data Engineering · System Architecture |

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

This research is motivated by the urgent need to reduce road fatalities in Kenya, and is dedicated to all families affected by preventable boda boda accidents.

---

## 📎 Cite This Work

If you reference this project in academic work, please cite it as:

```
Limbe, D. & Isaac, S. (2026). SpeedSentinel: Detecting Speed Governor Tampering
in Kenyan Motorcycles Using Data-Driven Methods. GitHub.
https://github.com/Stanley-blik/speed-governor-detection
```

---

<p align="center">
  <sub>Built with purpose. Grounded in data. For safer roads.</sub>
</p>
