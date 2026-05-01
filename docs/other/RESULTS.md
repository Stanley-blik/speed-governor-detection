# Results Tracking

## Status

Results are updated as experiments are completed. Last updated: 2026-04-30

## Dataset Summary

| Metric | Value |
| --- | --- |
| Total rides generated | 500 |
| Normal rides | 350 |
| Tampered rides | 150 |
| Tamper ratio | 30% |
| Ride duration range | 3 to 20 minutes |
| Features extracted | 6 |

## Model Performance

| Model | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | --- | --- | --- |
| Z-Score Baseline | 0.976 | 0.273 | 0.427 | 0.778 |
| Isolation Forest | 0.780 | 0.780 | 0.780 | 0.907 |
| DBSCAN | 0.300 | 1.000 | 0.462 | 0.500 |
| Ensemble | 0.780 | 0.780 | 0.780 | 0.855 |

## Cross-Validation (Isolation Forest)

- Folds: 5
- Mean F1: 0.783
- Std F1: 0.069

## Key Observations

- Isolation Forest and the ensemble tied for the strongest F1-score on the current synthetic dataset.
- DBSCAN detected every tampered ride but at the cost of flagging all normal rides, making it unsuitable on its own.
- The current pipeline remains below the research target of F1 ≥ 0.85, indicating further simulation and model tuning work is still needed.

## Figures

- `/results/figures/sample_normal_ride.png` — speed-time profile for a representative governed ride
- `/results/figures/sample_tampered_ride.png` — speed-time profile for a representative tampered ride
- `/results/figures/feature_space_true_labels.png` — ride distribution in feature space colored by ground truth tamper label
- `/results/figures/feature_space_isoforest.png` — ride distribution in feature space colored by Isolation Forest prediction
- `/results/figures/dbscan_pca_clusters.png` — DBSCAN cluster assignments projected into 2D PCA space
- `/results/figures/anomaly_score_distribution.png` — anomaly score distribution across the full ride population
- `/results/figures/isoforest_roc_curve.png` — ROC curve for Isolation Forest anomaly scoring
- `/results/figures/confusion_matrices.png` — confusion matrix summary across evaluated models
- `/results/figures/f1_comparison.png` — model-wise F1 comparison bar chart
- `/results/figures/cv_f1_boxplot.png` — boxplot of cross-validation F1 scores for Isolation Forest
