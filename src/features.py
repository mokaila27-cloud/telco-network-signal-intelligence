import logging
import pandas as pd

from config import ALL_CANDIDATE_FEATURES, PROCESSED_DATA_DIR, TARGET_COL

logger = logging.getLogger(__name__)


def _ensure_utc_index(df: pd.DataFrame, col: str = "timestamp_utc") -> pd.DataFrame:
    out = df.copy()
    if col in out.columns:
        out[col] = pd.to_datetime(out[col], utc=True)
        out = out.set_index(col)
    else:
        out.index = pd.to_datetime(out.index, utc=True)
        out.index.name = col
    return out.sort_index()


def build_hourly_space_weather(
    kp_df: pd.DataFrame, dst_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Causally align 3-hourly Kp onto 1-hourly Dst grid using backward as-of merge
    to prevent future data leakage, then compute hourly lag features.
    """
    kp_in = _ensure_utc_index(kp_df, "timestamp_utc")
    dst_in = _ensure_utc_index(dst_df, "timestamp_utc")

    hourly_sw = pd.merge_asof(
        dst_in[["dst"]].reset_index().sort_values("timestamp_utc"),
        kp_in[["kp"]].reset_index().sort_values("timestamp_utc"),
        on="timestamp_utc",
        direction="backward",
        tolerance=pd.Timedelta("3h"),
    ).set_index("timestamp_utc")

    hourly_sw["dst_lag_1h"] = hourly_sw["dst"].shift(1)
    hourly_sw["dst_lag_3h"] = hourly_sw["dst"].shift(3)
    hourly_sw["kp_lag_3h"] = hourly_sw["kp"].shift(3)
    return hourly_sw


def merge_and_engineer_features(
    network_df: pd.DataFrame, hourly_sw: pd.DataFrame, save_output: bool = True
) -> pd.DataFrame:
    """
    Compute per-cell causal 1-minute KPI lags and merge hourly space weather
    onto 1-minute 5G network records strictly backward in time.
    """
    g5 = network_df.copy()
    g5["timestamp_utc"] = pd.to_datetime(g5["timestamp"], utc=True)

    # Per-cell causal KPI lags
    g5 = g5.sort_values(["cell_id", "timestamp_utc"])
    lag_cols = [
        "throughput_mbps",
        "latency_ms",
        "packet_loss_pct",
        "prb_utilization_pct",
    ]
    for col in lag_cols:
        g5[f"{col}_lag_1m"] = g5.groupby("cell_id")[col].shift(1)

    g5 = g5.sort_values("timestamp_utc").reset_index(drop=True)

    weather_ts = (
        hourly_sw[["dst", "kp", "dst_lag_1h", "dst_lag_3h", "kp_lag_3h"]]
        .reset_index()
        .assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    merged_df = pd.merge_asof(
        g5,
        weather_ts,
        on="timestamp_utc",
        direction="backward",
        tolerance=pd.Timedelta("1h"),
    )

    model_df = (
        merged_df.dropna(subset=ALL_CANDIDATE_FEATURES + [TARGET_COL])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    logger.info(
        "Engineered feature dataset: %d clean rows (from %d raw rows)",
        len(model_df),
        len(merged_df),
    )

    if save_output:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_file = PROCESSED_DATA_DIR / "model_dataset.parquet"
        model_df.to_parquet(out_file, index=False)
        logger.info("Saved clean modeling dataset to %s", out_file)

    return model_df
