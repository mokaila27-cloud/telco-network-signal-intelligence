# 5G Network & Space Weather Data Science Pipeline

An end-to-end Python data science and ML engineering pipeline for **Telco Network & Signal Intelligence**. It couples **5G cellular network KPIs** with **geomagnetic space weather indices ($K_p$ and $D_{st}$)** to predict Service Level Agreement (SLA) compliance and minority breach risk (`sla_compliant == 0` vs. `1`).

Refactored from exploratory notebooks into a modular, CLI-driven package with leakage-free causal time alignment, feature pruning and ablation analysis, SHAP explainability, a FastAPI inference service, Docker containerization, and automated `pytest` tests.

---

## Architecture & Data Strategy

* **Data Ingestion (`src/ingest.py`):** Fetches and caches 5G cellular network telemetry alongside GFZ $K_p$ (3-hour slots decoded from WDC codes) and Kyoto $D_{st}$ geomagnetic indices (with sentinel value handling and local caching in `data/raw/`).
* **Causal Time Alignment & Feature Engineering (`src/features.py`):** Aligns space weather time series to 5G timestamps using backward-looking `pd.merge_asof` joins so no future observations leak into historical windows, and computes per-cell lag features (e.g., `latency_ms_lag_1m`, `packet_loss_pct_lag_1m`, `prb_utilization_pct_lag_1m`, `dst_lag_1h`, `dst_lag_3h`, `kp_lag_3h`) isolated per cell.
* **Exploratory Audit (`src/eda.py`):** Generates feature summaries, collinearity diagnostics, and correlation heatmaps into `reports/`.
* **Model Training & Evaluation (`src/train.py`):** Performs a strictly chronological train/test split (`TRAIN_SPLIT_RATIO`), preprocesses numeric and categorical features inside `scikit-learn` pipelines (`ColumnTransformer`, imputation, scaling, and one-hot encoding), benchmarks candidate classifiers, persists the winning pipeline to `models/`, and hooks into SHAP attribution (`src/explain.py`).
* **Explainability (`src/explain.py`):** Uses `shap.TreeExplainer` on post-preprocessing features to export `shap_breach_attribution.csv`, `shap_beeswarm.png`, and `shap_waterfall_breach.png` in `reports/`, comparing global feature impact against SLA breach rows (`y_test == 0`).
* **Ablation Study (`src/ablation.py`):** Compares **5G KPIs only** against **5G + Space Weather** across models on a chronological holdout split and writes `reports/ablation_5g_vs_space_weather.csv`.
* **Inference API & Container (`src/api.py`, `docker/Dockerfile`):** Serves `/health` and `/predict` via FastAPI with Pydantic input validation and loads the serialized `.joblib` model pipeline for real-time SLA compliance and breach-risk scoring.

---

## Repository Structure

```text
telecom_space_weather_pipeline/
├── data/
│   ├── raw/                          # Cached WDC Kp and Kyoto HAPI Dst downloads
│   └── processed/                    # Hourly Dst CSV and aligned modeling Parquet dataset
├── docker/
│   └── Dockerfile                    # Container configuration for serving the inference API
├── models/                           # Persisted model artifacts (e.g., HistGradientBoosting.joblib)
├── reports/
│   ├── model_benchmark_results.csv   # Candidate model benchmark metrics
│   ├── ablation_5g_vs_space_weather.csv
│   ├── shap_breach_attribution.csv
│   ├── shap_beeswarm.png
│   └── shap_waterfall_breach.png
├── src/
│   ├── config.py                     # Paths, URLs, feature columns, and training constants
│   ├── ingest.py                     # Data acquisition, caching & WDC/HAPI parsers
│   ├── features.py                   # Causal merge_asof alignment & per-cell lag engineering
│   ├── eda.py                        # Exploratory checks, collinearity audit & heatmaps
│   ├── train.py                      # Chronological split, model training & SHAP hook
│   ├── explain.py                    # SHAP attribution & summary/waterfall plots
│   ├── ablation.py                   # 5G KPIs-only vs. 5G + space weather ablation
│   ├── api.py                        # FastAPI inference service (/health, /predict)
│   └── pipeline.py                   # End-to-end CLI orchestrator
├── tests/
│   ├── test_ingest.py                # Kp decoding, parsing, caching & Dst sentinel tests
│   ├── test_features.py              # Causal space weather alignment & per-cell lag tests
│   └── test_api.py                   # FastAPI TestClient health, prediction & 422 tests
├── requirements.txt
└── README.md
```

---

## Model Results & Key Findings

### 1. Candidate Model Benchmark

On the chronological holdout evaluation, tree and gradient-boosted ensembles substantially outperform balanced logistic regression:

| Model | PR-AUC | ROC-AUC | Precision (Class 1) | Recall (Class 1) | F1 (Class 1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HistGradientBoosting | 0.9989 | 0.9876 | 0.9948 | 1.0000 | 0.9974 |
| GradientBoosting | 0.9989 | 0.9876 | 0.9983 | 0.9983 | 0.9983 |
| RandomForest (balanced) | 0.9978 | 0.9827 | 0.9828 | 0.9983 | 0.9905 |
| LogisticRegression (balanced) | 0.9973 | 0.9609 | 1.0000 | 0.7749 | 0.8732 |

* **Persisted Production Artifact:** `HistGradientBoostingClassifier` (`models/HistGradientBoosting.joblib`) is saved as the primary inference artifact, pairing 0.9989 PR-AUC and 0.9876 ROC-AUC with fast inference and native missing-value handling.
* **Class Imbalance Awareness:** Because `sla_compliant == 1` represents the majority of intervals, minority breach detection (`sla_compliant == 0`, F1 on class 0) is tracked alongside overall ranking and class-1 metrics.

### 2. Feature Pruning & Space Weather Ablation

* **5G KPIs Only vs. 5G + Space Weather Ablation:** Comparing 5G KPIs alone against 5G + geomagnetic features ($K_p$, $D_{st}$, and lagged space weather terms) on contemporaneous SLA classification showed 0.0000 delta across PR-AUC, F1 (Class 1), and F1 (Class 0) on the baseline split. Local cell-level telemetry (such as packet loss, PRB utilization, signal metrics, active users, and short-horizon lags) carries the primary contemporaneous signal, while space weather remains retained in the feature pipeline for geomagnetic context and storm/lagged regime analysis.
* **Feature Pruning Impact:** Pruning redundant/noisy features down to a compact 7–8 feature subset improved minority breach detection (F1 on class 0) on tree ensembles—lifting `HistGradientBoosting` breach F1 from 0.8889 to 0.9333 (matching `GradientBoosting` at 0.9333 breach F1 and 0.9989 PR-AUC) and `RandomForest (balanced)` breach F1 from 0.6512 to 0.7500 (0.9990 PR-AUC).

---

## Setup, Execution & Testing (PowerShell)

### 1. Run Unit & API Tests

**Windows (PowerShell):**
```powershell
git clone https://github.com/mokaila27-cloud/telco-network-signal-intelligence.git
cd telco-network-signal-intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Pipeline, SHAP & Ablation

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
pytest -v
$env:PYTHONPATH = "src"
python src/pipeline.py
python src/ablation.py
```

Optional flags (powershell, linux/bash, MacOS) for `src/pipeline.py`:
* `--force-download`: Refresh cached space weather files from GFZ and Kyoto WDC.
* `--skip-eda`: Skip generating EDA audit tables and correlation plots.
* `--skip-shap`: Skip computing SHAP attribution tables and figures.

### 3. Start the FastAPI Inference Server

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
uvicorn src.api:app --reload --port 8000
```
While the API above is runing, you can open a new powershell terminal to obtain the heallth, the UI and interactive endpoint by running:
* Health check: `GET http://127.0.0.1:8000/health`
* Interactive Swagger UI: `http://127.0.0.1:8000/docs`
* Inference endpoint: Copy and paste onto a shell terminal -
```powershell
$body = @{
  cell_type = "macro"
  slice_type = "URLLC"
  packet_loss_pct = 1.8
  handover_count = 2
  rsrp_dbm = -98.0
  rsrq_db = -12.5
  prb_utilization_pct = 84.0
  active_users = 145
  latency_ms_lag_1m = 28.0
  packet_loss_pct_lag_1m = 1.2
  prb_utilization_pct_lag_1m = 79.0
  kp = 3.3333
  dst_lag_1h = -28.0
  dst_lag_3h = -20.0
  kp_lag_3h = 2.6667
} | ConvertTo-Json
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" -Method Post -ContentType "application/json" -Body $body
```

### 4. Optional: Run with Docker (Containerized API)

If you want to run the FastAPI inference service inside a container instead of directly in Python, you must have **Docker** installed and running first:

* **Windows:** Install **Docker Desktop** (with the **WSL 2** backend enabled), start Docker Desktop from the Start menu, and wait until the engine is running.
* **macOS:** Install **Docker Desktop for Mac** and launch it so the Docker daemon is active.
* **Linux:** Install **Docker Engine** (`docker.io` / `docker-ce`) and start the daemon (`sudo systemctl start docker`).

Once Docker is running, build and run the image from the repository root:

```bash, linux, Macos
docker build -f docker/Dockerfile -t telco-sla-api .
docker run --rm -p 8000:8000 telco-sla-api


