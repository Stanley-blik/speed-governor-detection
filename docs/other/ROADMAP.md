# 🗺️ SpeedSentinel — Project Roadmap

> This roadmap outlines the full architectural build of SpeedSentinel from the ground up.
> Each phase contains milestones. Each milestone contains commits — the atomic units of progress.
> All commits should follow the convention: `type(scope): description`

---

## Phase 0 — Repository Foundation

> Establish the skeleton everything else builds on.

### 0.1 — Repo Initialization
- `chore(repo): initialize repository with .gitignore for Python projects`
- `chore(repo): add MIT LICENSE with correct copyright attribution`
- `docs(repo): add top-level README.md with project overview and badges`
- `chore(repo): add requirements.txt with core dependencies (pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter)`

### 0.2 — Directory Architecture
- `chore(structure): scaffold /data directory with raw/, processed/, simulated/ subdirectories`
- `chore(structure): scaffold /src directory with empty module files (simulate.py, preprocess.py, detect.py, visualize.py)`
- `chore(structure): scaffold /notebooks directory with numbered placeholder .ipynb files`
- `chore(structure): scaffold /results directory with figures/ and metrics/ subdirectories`
- `chore(structure): scaffold /docs directory with other/ subdirectory`
- `chore(structure): add .gitkeep files to empty directories to preserve structure in git`

### 0.3 — Documentation Foundation
- `docs(roadmap): add /docs/other/ROADMAP.md with full architectural plan`
- `docs(repo): add /docs/other/METHODOLOGY.md stub with research question and approach`
- `chore(repo): add /docs/other/CONTRIBUTORS.md with researcher roles`

---

## Phase 1 — Data Simulation Engine

> Build the synthetic data generator that produces realistic boda boda telemetry.
> This is the foundation of all downstream analysis.

### 1.1 — Riding Profile Design
- `feat(simulate): define RidingProfile dataclass with speed limit, ride duration, and tamper flag`
- `feat(simulate): implement normal governed profile — speed capped at 80 km/h with realistic variance`
- `feat(simulate): implement tampered profile — speed exceeding 80 km/h with configurable cap (100–130 km/h)`
- `feat(simulate): implement idle and low-speed phases to mirror real urban riding patterns`

### 1.2 — Telemetry Generation
- `feat(simulate): implement time-series generator that produces (timestamp, speed, acceleration) tuples`
- `feat(simulate): add gaussian noise to speed readings to simulate sensor imprecision`
- `feat(simulate): implement acceleration derivation from speed-time delta`
- `feat(simulate): add randomized event markers (stop, start, sharp brake, pothole response)`

### 1.3 — Dataset Assembly
- `feat(simulate): implement batch generator — configurable N rides, configurable tamper ratio`
- `feat(simulate): assign unique ride_id to each simulated ride session`
- `feat(simulate): export simulated dataset to /data/simulated/rides_raw.csv`
- `feat(simulate): add CLI argument parser to simulate.py (--n_rides, --tamper_ratio, --output)`
- `test(simulate): verify output schema matches expected columns and dtypes`

---

## Phase 2 — Data Preprocessing Pipeline

> Clean, normalize, and structure the raw telemetry into analysis-ready format.

### 2.1 — Data Ingestion
- `feat(preprocess): implement CSV loader with schema validation and error reporting`
- `feat(preprocess): add ride_id grouping to isolate individual sessions`
- `feat(preprocess): implement timestamp parsing and ride duration calculation`

### 2.2 — Cleaning
- `feat(preprocess): implement outlier removal — drop physically impossible speed values (>200 km/h)`
- `feat(preprocess): implement gap detection — flag rides with missing time intervals > 5s`
- `feat(preprocess): implement duplicate row detection and removal`
- `feat(preprocess): add ride length filter — discard rides shorter than 60 seconds (insufficient data)`

### 2.3 — Normalization
- `feat(preprocess): implement min-max normalization on speed and acceleration columns`
- `feat(preprocess): implement ride-level z-score normalization for relative pattern comparison`
- `feat(preprocess): export cleaned dataset to /data/processed/rides_clean.csv`

### 2.4 — Feature Engineering
- `feat(preprocess): compute max_speed per ride`
- `feat(preprocess): compute sustained_speed_ratio — fraction of ride time above 80 km/h`
- `feat(preprocess): compute accel_spike_count — number of acceleration events exceeding 3 m/s²`
- `feat(preprocess): compute speed_variance per ride session`
- `feat(preprocess): compute governor_breach_duration — cumulative seconds above 80 km/h`
- `feat(preprocess): compute speed_percentile_95 — 95th percentile speed per ride`
- `feat(preprocess): assemble feature matrix and export to /data/processed/features.csv`

---

## Phase 3 — Anomaly Detection Layer

> Implement and configure the three detection models against the feature matrix.

### 3.1 — Baseline: Z-Score Thresholding
- `feat(detect): implement z-score calculator on feature matrix columns`
- `feat(detect): implement threshold-based flagging — flag rides with z-score > 2.5 on key features`
- `feat(detect): implement per-feature contribution report — which feature triggered the flag`
- `feat(detect): export z-score results to /results/metrics/zscore_results.csv`

### 3.2 — Primary Model: Isolation Forest
- `feat(detect): implement IsolationForest wrapper with configurable contamination parameter`
- `feat(detect): fit model on full feature matrix`
- `feat(detect): extract anomaly scores and binary predictions per ride`
- `feat(detect): implement confidence score mapping from raw anomaly scores`
- `feat(detect): export isolation forest results to /results/metrics/isoforest_results.csv`

### 3.3 — Clustering: DBSCAN
- `feat(detect): implement DBSCAN pipeline with configurable eps and min_samples`
- `feat(detect): map cluster labels — label -1 (noise) as tampered`
- `feat(detect): implement cluster profile summary — describe each cluster's speed characteristics`
- `feat(detect): export DBSCAN results to /results/metrics/dbscan_results.csv`

### 3.4 — Ensemble Flagging
- `feat(detect): implement ensemble voter — ride flagged if ≥ 2 of 3 models agree`
- `feat(detect): add final_verdict column (TAMPERED / NORMAL) to unified results`
- `feat(detect): export ensemble results to /results/metrics/ensemble_results.csv`
- `feat(detect): add CLI argument parser to detect.py (--input, --method, --output)`

---

## Phase 4 — Validation & Evaluation

> Measure how well the system performs against ground truth labels.

### 4.1 — Ground Truth Setup
- `feat(validate): extract true labels from simulated dataset tamper flag`
- `feat(validate): merge ground truth labels with model predictions by ride_id`

### 4.2 — Metrics Computation
- `feat(validate): compute precision, recall, F1-score for each model`
- `feat(validate): compute ROC-AUC score for Isolation Forest and Z-score`
- `feat(validate): generate confusion matrix for each model`
- `feat(validate): export all metrics to /results/metrics/evaluation_summary.csv`

### 4.3 — Cross-Validation
- `feat(validate): implement k-fold cross validation (k=5) on Isolation Forest`
- `feat(validate): compute mean and std of F1 across folds`
- `feat(validate): export cross-validation report to /results/metrics/cv_report.csv`

---

## Phase 5 — Visualization Layer

> Produce the figures that go into the report and make the repo visually compelling.

### 5.1 — Speed Profile Plots
- `feat(visualize): plot speed-time curve for a sample normal ride`
- `feat(visualize): plot speed-time curve for a sample tampered ride`
- `feat(visualize): overlay governor limit (80 km/h) line on speed plots`
- `feat(visualize): export figures to /results/figures/`

### 5.2 — Anomaly Visualizations
- `feat(visualize): scatter plot of rides in feature space — color by tamper label`
- `feat(visualize): scatter plot of rides — color by Isolation Forest prediction`
- `feat(visualize): DBSCAN cluster plot in 2D PCA-reduced feature space`
- `feat(visualize): bar chart of anomaly score distribution across all rides`

### 5.3 — Evaluation Plots
- `feat(visualize): plot ROC curve for Isolation Forest`
- `feat(visualize): plot confusion matrices as heatmaps for all three models`
- `feat(visualize): plot F1 comparison bar chart across all models`
- `feat(visualize): plot cross-validation score distribution as boxplot`

---

## Phase 6 — Notebooks

> Wire all src/ modules into coherent, narrative-driven Jupyter notebooks.

### 6.1 — Notebook 01: Data Simulation
- `docs(nb01): write introduction and research context markdown cells`
- `feat(nb01): import and call simulate.py — generate 500 rides at 30% tamper ratio`
- `feat(nb01): display dataset head, shape, and label distribution`
- `feat(nb01): plot sample speed-time curves for governed and tampered rides side by side`

### 6.2 — Notebook 02: EDA & Preprocessing
- `feat(nb02): run full preprocessing pipeline via preprocess.py`
- `feat(nb02): plot feature distributions with histograms and KDE overlays`
- `feat(nb02): plot correlation heatmap of feature matrix`
- `feat(nb02): plot boxplots of each feature split by tamper label`
- `docs(nb02): add markdown observations summarizing key EDA findings`

### 6.3 — Notebook 03: Anomaly Detection
- `feat(nb03): run Z-score detection and display flagged rides table`
- `feat(nb03): run Isolation Forest and display anomaly scores`
- `feat(nb03): run DBSCAN and display cluster assignments`
- `feat(nb03): run ensemble voter and display final verdicts`
- `feat(nb03): display side-by-side speed plot of a correctly flagged tampered ride`

### 6.4 — Notebook 04: Validation & Results
- `feat(nb04): compute and display all metrics tables`
- `feat(nb04): plot all evaluation figures inline`
- `feat(nb04): write markdown summary of results and model comparison`
- `docs(nb04): add limitations section and real-world deployment considerations`

---

## Phase 7 — Report

> Compile findings into a standalone research report.

### 7.1 — Report Document
- `docs(report): write abstract and introduction`
- `docs(report): write methodology section covering all three models`
- `docs(report): write results section with figures embedded`
- `docs(report): write discussion — which model performs best and why`
- `docs(report): write conclusion and real-world deployment recommendations`
- `docs(report): export final report to /report/SpeedSentinel_Report.pdf`

---

## Phase 8 — Repo Polish

> Final pass to make the repo publication-ready.

### 8.1 — Final Cleanup
- `chore(repo): remove all .gitkeep files from populated directories`
- `chore(repo): verify requirements.txt is complete and pinned`
- `docs(repo): update README.md results table with final metrics`
- `chore(repo): add /docs/other/USAGE.md with full run instructions`
- `chore(repo): final review — consistent naming, no dead code, all outputs present`

---

*Last updated: April 2025 · Denzel Limbe & Stanley Isaac*
