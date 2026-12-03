import pandas as pd
import pytest

from features import build_hourly_space_weather, merge_and_engineer_features


def test_build_hourly_space_weather_causal_alignment():
    # Kp slots at 00:00Z and 03:00Z
    kp_df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T03:00:00Z"]
            ),
            "kp": [2.0, 6.0],
        }
    )
    # Dst timestamps slightly offset past the hour (e.g., :29:30Z)
    dst_df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(
                [
                    "2024-01-01T00:29:30Z",
                    "2024-01-01T01:29:30Z",
                    "2024-01-01T02:29:30Z",
                    "2024-01-01T03:29:30Z",
                ]
            ),
            "dst": [-10.0, -20.0, -30.0, -50.0],
        }
    )

    out = build_hourly_space_weather(kp_df, dst_df)
    # At 02:29:30Z, 03:00:00Z Kp=6.0 must NOT leak backward
    row_02 = out.loc[pd.Timestamp("2024-01-01T02:29:30Z")]
    assert row_02["kp"] == 2.0
    assert row_02["dst_lag_1h"] == -20.0

    # At 03:29:30Z, 03:00:00Z Kp=6.0 is now in the past and available
    row_03 = out.loc[pd.Timestamp("2024-01-01T03:29:30Z")]
    assert row_03["kp"] == 6.0
    assert row_03["dst_lag_3h"] == -10.0


def test_merge_and_engineer_features_per_cell_lag_isolation():
    # Two distinct cells at 1-minute intervals; cell_b should NOT lag off cell_a
    network_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T01:01:00Z",
                    "2024-01-01T01:00:30Z",
                    "2024-01-01T01:01:30Z",
                ]
            ),
            "cell_id": ["cell_a", "cell_a", "cell_b", "cell_b"],
            "cell_type": ["macro", "macro", "micro", "micro"],
            "slice_type": ["eMBB", "eMBB", "URLLC", "URLLC"],
            "throughput_mbps": [500.0, 450.0, 100.0, 80.0],
            "latency_ms": [12.0, 15.0, 20.0, 45.0],
            "packet_loss_pct": [0.1, 0.2, 0.5, 2.5],
            "handover_count": [0, 1, 1, 2],
            "rsrp_dbm": [-85.0, -86.0, -95.0, -99.0],
            "rsrq_db": [-10.0, -11.0, -13.0, -15.0],
            "prb_utilization_pct": [40.0, 50.0, 60.0, 85.0],
            "active_users": [50, 60, 80, 120],
            "sla_compliant": [1, 1, 1, 0],
        }
    )

    hourly_sw = pd.DataFrame(
        {
            "dst": [-15.0, -18.0],
            "kp": [2.0, 3.0],
            "dst_lag_1h": [-10.0, -15.0],
            "dst_lag_3h": [-5.0, -10.0],
            "kp_lag_3h": [1.0, 2.0],
        },
        index=pd.to_datetime(["2024-01-01T00:29:30Z", "2024-01-01T01:29:30Z"]),
    )
    hourly_sw.index.name = "timestamp_utc"

    merged = merge_and_engineer_features(network_df, hourly_sw, save_output=False)
    cell_b_second = merged[
        (merged["cell_id"] == "cell_b")
        & (merged["timestamp_utc"] == pd.Timestamp("2024-01-01T01:01:30Z"))
    ].iloc[0]

    assert cell_b_second["latency_ms_lag_1m"] == pytest.approx(20.0)
    assert cell_b_second["packet_loss_pct_lag_1m"] == pytest.approx(0.5)
    assert cell_b_second["prb_utilization_pct_lag_1m"] == pytest.approx(60.0)
