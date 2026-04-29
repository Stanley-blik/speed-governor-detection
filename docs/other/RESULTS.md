# Results Tracking

## Status

Results are updated as experiments are completed. Last updated: 2026-04-29

## Dataset Summary

| Metric | Value |
| --- | --- |
| Total rides generated | — |
| Normal rides | — |
| Tampered rides | — |
| Tamper ratio | — |
| Ride duration range | — |
| Features extracted | — |

## Model Performance

| Model | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | --- | --- | --- |
| Z-Score Baseline | — | — | — | — |
| Isolation Forest | — | — | — | — |
| DBSCAN | — | — | — | — |
| Ensemble | — | — | — | — |

## Cross-Validation (Isolation Forest)

- Folds: 5
- Mean F1: —
- Std F1: —

## Key Observations

<!-- Fill in after running notebook 04 -->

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
