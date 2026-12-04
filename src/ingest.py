import json
import logging
from pathlib import Path
from urllib.request import urlopen
from typing import Optional
import kagglehub
import numpy as np
import pandas as pd

from config import (
    DST_URL,
    KAGGLE_DATASET,
    KP_FILENAME,
    KP_URL,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

THIRD_MAP = {"0": 0.0, "3": 1.0 / 3.0, "7": 2.0 / 3.0}
HOURS_3H = [0, 3, 6, 9, 12, 15, 18, 21]


def fetch_5g_network_data() -> pd.DataFrame:
    """Download and load the 5G Network KPI dataset from Kaggle."""
    logger.info("Downloading 5G dataset from Kaggle: %s", KAGGLE_DATASET)
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    csv_files = sorted(Path(path).glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {path}")

    # Load primary raw dataset (dataset1_5g_network_kpi.csv)
    target_csv = next(
        (f for f in csv_files if "dataset1" in f.name), csv_files[0]
    )
    logger.info("Loading 5G data from %s", target_csv)
    df = pd.read_csv(target_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def _decode_kp_code(code: str) -> Optional[float]:
    code = code.strip()
    if len(code) != 2 or not code.isdigit():
        return None
    base = int(code[0])
    frac = THIRD_MAP.get(code[1])
    if frac is None:
        return None
    return round(base + frac, 4)


def _parse_kp_lines(lines: list[str]) -> pd.DataFrame:
    data_lines = [
        line for line in lines if len(line) >= 28 and line[0:2].strip().isdigit()
    ]
    rows = []
    for line in data_lines:
        yy = int(line[0:2].strip())
        mm = int(line[2:4].strip())
        dd = int(line[4:6].strip())
        year = 1900 + yy if yy >= 32 else 2000 + yy
        day_start = pd.Timestamp(year=year, month=mm, day=dd, tz="UTC")

        kp_block = line[12:28]
        for idx, hour in enumerate(HOURS_3H):
            slot = kp_block[idx * 2 : (idx + 1) * 2]
            rows.append(
                {
                    "timestamp_utc": day_start + pd.Timedelta(hours=hour),
                    "kp": _decode_kp_code(slot),
                }
            )

    df = pd.DataFrame(rows).set_index("timestamp_utc").sort_index()
    return df[~df.index.duplicated(keep="first")].reset_index()


def fetch_kp_data(force_download: bool = False) -> pd.DataFrame:
    """Download and parse 3-hourly GFZ Kp index WDC file."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DATA_DIR / KP_FILENAME

    if force_download or not out_path.exists():
        logger.info("Downloading Kp index from %s", KP_URL)
        with urlopen(KP_URL, timeout=30) as response:
            out_path.write_bytes(response.read())
    else:
        logger.info("Using cached Kp index file at %s", out_path)

    lines = out_path.read_text(encoding="utf-8", errors="replace").splitlines()
    kp_df = _parse_kp_lines(lines)
    logger.info("Parsed %d Kp records", len(kp_df))
    return kp_df


def fetch_dst_data(force_download: bool = False) -> pd.DataFrame:
    """Download and parse 1-hourly Kyoto WDC Dst index JSON via HAPI."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_json_path = RAW_DATA_DIR / "dst_2024_hapi.json"
    out_csv_path = PROCESSED_DATA_DIR / "dst_2024_hourly.csv"

    if force_download or not raw_json_path.exists():
        logger.info("Downloading Dst index from %s", DST_URL)
        with urlopen(DST_URL, timeout=30) as response:
            raw_json_path.write_bytes(response.read())
    else:
        logger.info("Using cached Dst JSON file at %s", raw_json_path)

    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    param_names = [p["name"] for p in payload["parameters"]]
    dst_df = pd.DataFrame(payload["data"], columns=param_names)

    time_col = param_names[0]
    dst_df["timestamp_utc"] = pd.to_datetime(dst_df[time_col], utc=True)

    dst_col = "Dst" if "Dst" in dst_df.columns else param_names[1]
    dst_df["dst"] = pd.to_numeric(dst_df[dst_col], errors="coerce")
    dst_df.loc[dst_df["dst"].isin([9999, 99999, -9999, -99999]), "dst"] = np.nan

    keep_cols = ["timestamp_utc", "dst"] + [
        c for c in param_names if c not in (time_col, "dst")
    ]
    dst_df = (
        dst_df[keep_cols]
        .set_index("timestamp_utc")
        .sort_index()
    )
    dst_df = dst_df[~dst_df.index.duplicated(keep="first")]
    dst_df.to_csv(out_csv_path, index_label="timestamp_utc")
    logger.info("Saved processed Dst hourly data to %s", out_csv_path)
    return dst_df.reset_index()
