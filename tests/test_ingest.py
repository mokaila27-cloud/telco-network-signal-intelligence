import json
from pathlib import Path
import pandas as pd
import pytest

from ingest import _decode_kp_code, _parse_kp_lines, fetch_dst_data, fetch_kp_data


def test_decode_kp_code_thirds():
    assert _decode_kp_code("00") == 0.0
    assert _decode_kp_code("23") == pytest.approx(2 + 1 / 3, abs=1e-4)
    assert _decode_kp_code("47") == pytest.approx(4 + 2 / 3, abs=1e-4)
    assert _decode_kp_code("  ") is None
    assert _decode_kp_code("99") is None


def test_parse_kp_lines_chronological_and_deduped():
    sample_lines = [
        "2401020000001013172023303740000000000000",
        "2401010000000003071013172023000000000000",
        "2401010000000003071013172023000000000000",  # duplicate day line
    ]
    df = _parse_kp_lines(sample_lines)
    assert len(df) == 16  # 2 unique days * 8 three-hour slots
    assert df["timestamp_utc"].is_monotonic_increasing
    assert df.loc[0, "timestamp_utc"] == pd.Timestamp("2024-01-01 00:00:00Z")
    assert df.loc[0, "kp"] == 0.0
    assert df.loc[1, "kp"] == pytest.approx(1 / 3, abs=1e-4)
    assert df.loc[2, "kp"] == pytest.approx(2 / 3, abs=1e-4)


def test_fetch_kp_data_uses_cached_file(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    kp_file = raw_dir / "Kp_def2024.wdc"
    kp_file.write_text("2403150000000000000000000003071013172023\n", encoding="utf-8")

    monkeypatch.setattr("ingest.RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr("ingest.KP_FILENAME", "Kp_def2024.wdc")

    df = fetch_kp_data(force_download=False)
    assert len(df) == 8
    assert df["kp"].notna().all()


def test_fetch_dst_data_replaces_sentinel_codes(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    payload = {
        "parameters": [{"name": "Time"}, {"name": "Dst"}],
        "data": [
            ["2024-05-10T12:29:30Z", "-45"],
            ["2024-05-10T13:29:30Z", "99999"],
        ],
    }
    (raw_dir / "dst_2024_hapi.json").write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr("ingest.RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr("ingest.PROCESSED_DATA_DIR", proc_dir)

    df = fetch_dst_data(force_download=False)
    assert len(df) == 2
    assert df.loc[0, "dst"] == -45.0
    assert pd.isna(df.loc[1, "dst"])
    assert (proc_dir / "dst_2024_hourly.csv").exists()
