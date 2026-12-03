# 5G Network & Space Weather Data Science Pipeline

Modular Python pipeline refactored from the exploratory notebook for ingesting 5G cellular KPIs alongside geomagnetic indices (GFZ Kp & Kyoto Dst), performing leakage-free causal time-series alignment, auditing multicollinearity, and benchmarking SLA compliance classifiers.

## Project Structure

```text
telecom_space_weather_pipeline/
├── data/
│   ├── raw/                  # Cached WDC Kp and Kyoto HAPI Dst downloads
│   └── processed/            # Hourly Dst CSV and aligned modeling Parquet dataset
├── models/                   # Serialized best-performing scikit-learn pipeline (.joblib)
├── reports/                  # Feature audit CSV, correlation heatmap, and model benchmark table
├── src/
│   ├── config.py             # Paths, URLs, feature lists, and hyperparameters
│   ├── ingest.py             # Data acquisition & WDC/HAPI parsers
│   ├── features.py           # Causal as-of alignment & per-cell lag engineering
│   ├── eda.py                # Feature summary, collinearity checks, & heatmap generation
│   ├── train.py              # Chronological split, preprocessing, & model benchmarking
│   └── pipeline.py           # End-to-end CLI orchestrator
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt
python src/pipeline.py
```

Optional flags:
- `--force-download`: Refresh cached space weather files from GFZ and Kyoto WDC.
- `--skip-eda`: Bypass generating correlation plots and audit tables.
