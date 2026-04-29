# Deployment Architecture

## Overview

SpeedSentinel is designed as a research system with a path toward onboard deployment on boda bodas. The long-term goal is a self-contained edge device that detects likely speed governor tampering in real time without requiring continuous cloud connectivity.

## Hardware Target

- Raspberry Pi Zero 2W for low-cost, low-power onboard inference
- USB GPS module such as the u-blox NEO-6M for speed telemetry
- MPU-6050 accelerometer module for motion sensing
- microSD card for local ride log storage

## Software Stack on Device

- Python 3.9 as the lightweight runtime
- `scikit-learn` Isolation Forest model serialized with `joblib`
- `pandas` for local preprocessing and CSV handling
- `systemd` service for auto-start on device boot
- Local ride logs written to CSV, with flagged rides written to `tampered_log.csv`

## Data Flow

```text
GPS sensor
  -> speed readings
  -> local preprocessing
  -> Isolation Forest inference
     -> if TAMPERED: write to tampered_log.csv + trigger LED indicator
     -> if NORMAL: continue logging
```

## NTSA Integration Possibilities

- Flagged ride logs could be uploaded to an NTSA API endpoint through a 4G dongle.
- Uploads could occur in batches at the end of each ride session to reduce bandwidth dependency.
- Repeatedly flagged motorcycles could be prioritized for checkpoint inspection.
- A longer-term integration path could combine anomaly logs with number plate recognition workflows for enforcement support.

## Scalability

- Fleet management companies could integrate SpeedSentinel outputs through a REST API.
- A cloud backend such as Cloudflare Workers with D1 could aggregate ride summaries across many devices.
- Regulators or operators could use a dashboard showing tamper detection rates by operator, route, county, or region.

## Limitations in Deployment

- Installation would require a trained technician to ensure reliable sensor placement.
- Sensor alignment and placement materially affect data quality.
- An adversarial operator could remove, shield, or disable the device.
- The system is a screening tool and does not replace physical governor inspection.
