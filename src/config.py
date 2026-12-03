from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Data Sources
KAGGLE_DATASET = "srikumarnayak/5g-network-kpi-dataset"
KP_FILENAME = "Kp_def2024.wdc"
KP_URL = f"https://datapub.gfz.de/download/10.5880.Kp.0001/Kp_definitive/{KP_FILENAME}"
DST_URL = (
    "https://wdc.kugi.kyoto-u.ac.jp/hapi/data"
    "?id=hour_dst&time.min=2024-01-01T00:00:00Z&time.max=2025-01-01T00:00:00Z&format=json"
)

# Feature Lists
CAT_COLS = ["cell_type", "slice_type"]

# Selected numeric features (excluding highly collinear columns identified during EDA)
NUM_COLS = [
    "packet_loss_pct",
    "handover_count",
    "rsrp_dbm",
    "rsrq_db",
    "prb_utilization_pct",
    "active_users",
    "latency_ms_lag_1m",
    "packet_loss_pct_lag_1m",
    "prb_utilization_pct_lag_1m",
    "kp",
    "dst_lag_1h",
    "dst_lag_3h",
    "kp_lag_3h",
]

ALL_CANDIDATE_FEATURES = [
    "cell_type",
    "slice_type",
    "throughput_mbps",
    "latency_ms",
    "packet_loss_pct",
    "handover_count",
    "rsrp_dbm",
    "rsrq_db",
    "prb_utilization_pct",
    "active_users",
    "throughput_mbps_lag_1m",
    "latency_ms_lag_1m",
    "packet_loss_pct_lag_1m",
    "prb_utilization_pct_lag_1m",
    "dst",
    "kp",
    "dst_lag_1h",
    "dst_lag_3h",
    "kp_lag_3h",
]

TARGET_COL = "sla_compliant"
TRAIN_SPLIT_RATIO = 0.8
RANDOM_STATE = 42
