# Research Methodology

## Research Question

How can abnormal speed patterns in Kenyan motorcycles be detected to identify tampering of speed governors and reduce accident risk?

## Problem Framing

Speed governor tampering is framed in this project as an anomaly detection problem rather than a conventional supervised classification task. That framing reflects the practical deployment environment: large, consistently labeled real-world datasets of tampered and non-tampered Kenyan motorcycles are unlikely to exist at sufficient scale.

In deployment, the system is expected to learn what governed riding behavior looks like and flag rides that deviate materially from that pattern. This makes unsupervised and semi-supervised approaches more realistic than assuming access to balanced, field-verified labels across all operating contexts.

Ground truth labels are therefore treated as a simulation artifact used for controlled validation. They support benchmarking and comparison during research, but they are not assumed to be available in real production settings.

## Why Synthetic Data

Real telemetry from Kenyan boda bodas is not publicly available in a form suitable for reproducible anomaly detection research. Synthetic data addresses that gap by enabling controlled experimentation with known ride states, reproducible scenarios, and explicit ground truth labels.

The simulation strategy is justified for four reasons:

- It enables known tamper labels for rigorous offline evaluation.
- It allows controlled variation of speed caps, ride durations, and stop-start urban patterns.
- It supports repeatable experiments across model versions and preprocessing choices.
- It incorporates realistic imperfections such as sensor noise, idle periods, and abrupt events rather than idealized trajectories.

Simulation parameters are grounded in the road safety context discussed in NTSA Kenya and WHO road safety reporting, while remaining transparent enough to revise once field telemetry becomes available.

## Model Selection Rationale

### Z-Score Thresholding

Z-score thresholding is included as the most interpretable baseline in the project. It offers a straightforward explanation to technical and non-technical stakeholders because it identifies rides whose feature values deviate materially from the observed population mean.

This baseline is valuable because it provides a simple reference point for the more advanced anomaly detection models. If complex methods fail to outperform this baseline, the added system complexity is difficult to justify.

Its main limitation is that it works best when features are approximately well-behaved statistically and is sensitive to heavy tails and outliers. It also evaluates deviations feature by feature, which can miss more complex multi-feature anomaly structure.

### Isolation Forest

Isolation Forest is the primary model because it was designed specifically for anomaly detection. Rather than learning a dense decision boundary between labeled classes, it recursively partitions the feature space using random splits and identifies anomalies as observations that become isolated in fewer splits than normal points.

This behavior is well aligned to SpeedSentinel because tampered rides are expected to occupy sparsely populated regions of the feature space defined by speed breaches, prolonged high-speed riding, and irregular acceleration behavior.

Isolation Forest is also attractive because:

- It handles multi-feature anomaly structure well.
- It does not require strong assumptions about feature distributions.
- It scales effectively for moderate tabular datasets.
- It produces anomaly scores that can be ranked and thresholded.

The contamination parameter is set to `0.3` during controlled experiments to align with the known simulation tamper ratio. That does not imply the production rate is known in advance; it is a validation-time configuration choice.

### DBSCAN

DBSCAN is included as a density-based alternative that does not require the number of clusters to be specified in advance. This is useful because ride behavior may form organically around a few dense patterns, while tampered or otherwise unusual rides may appear in low-density regions.

In this project, observations labeled `-1` by DBSCAN are treated as anomalies. That makes the method a natural complement to Isolation Forest because it identifies rides that do not fit any stable behavioral cluster.

Its main weakness is sensitivity to hyperparameters such as `eps` and `min_samples`. Poor parameter selection can either collapse meaningful structure into one cluster or over-fragment the data.

## Ensemble Strategy

The final system output is produced through majority voting across the three models: Z-score thresholding, Isolation Forest, and DBSCAN.

A ride is labeled `TAMPERED` if at least two of the three models agree that it is anomalous. Otherwise, it is labeled `NORMAL`.

This ensemble strategy is used to reduce dependence on any single modeling assumption. The baseline model contributes interpretability, Isolation Forest contributes strong general anomaly detection performance, and DBSCAN contributes density-aware structure. The combined decision is intended to lower false positives relative to single-model use while preserving sensitivity to truly abnormal rides.

## Evaluation Strategy

Ground truth labels from the simulation are used only during the validation phase. They are not part of the anomaly detection logic itself.

Model performance is evaluated using:

- Precision
- Recall
- F1-Score
- ROC-AUC

Isolation Forest is additionally evaluated with 5-fold cross-validation to estimate the stability of its performance across different train-test partitions.

The success threshold for the research prototype is an F1-Score of at least `0.85` on the held-out test set.

## Assumptions and Limitations

- Synthetic data cannot capture every real-world riding edge case, environmental condition, or adversarial adaptation.
- The system assumes speed governor tampering is the primary driver of persistent abnormal speed behavior, though other confounders may produce similar signatures.
- Reliable deployment depends on consistent sensor placement, calibration, and data quality.
- The current research phase does not include validation on real field telemetry, which remains the next major step toward operational credibility.
