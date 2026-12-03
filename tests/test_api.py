from pathlib import Path
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import api
from config import CAT_COLS, NUM_COLS


def _sample_payload() -> dict:
    return {
        "cell_type": "macro",
        "slice_type": "URLLC",
        "packet_loss_pct": 1.8,
        "handover_count": 2,
        "rsrp_dbm": -98.0,
        "rsrq_db": -12.5,
        "prb_utilization_pct": 84.0,
        "active_users": 145,
        "latency_ms_lag_1m": 28.0,
        "packet_loss_pct_lag_1m": 1.2,
        "prb_utilization_pct_lag_1m": 79.0,
        "kp": 3.3333,
        "dst_lag_1h": -28.0,
        "dst_lag_3h": -20.0,
        "kp_lag_3h": 2.6667,
    }


def _build_dummy_pipeline() -> Pipeline:
    X_fit = pd.DataFrame(
        [
            {
                "cell_type": "macro",
                "slice_type": "URLLC",
                "packet_loss_pct": 0.2,
                "handover_count": 1,
                "rsrp_dbm": -88.0,
                "rsrq_db": -10.0,
                "prb_utilization_pct": 45.0,
                "active_users": 50,
                "latency_ms_lag_1m": 14.0,
                "packet_loss_pct_lag_1m": 0.1,
                "prb_utilization_pct_lag_1m": 42.0,
                "kp": 1.5,
                "dst_lag_1h": -10.0,
                "dst_lag_3h": -8.0,
                "kp_lag_3h": 1.0,
            },
            {
                "cell_type": "macro",
                "slice_type": "eMBB",
                "packet_loss_pct": 4.5,
                "handover_count": 4,
                "rsrp_dbm": -105.0,
                "rsrq_db": -16.0,
                "prb_utilization_pct": 95.0,
                "active_users": 220,
                "latency_ms_lag_1m": 60.0,
                "packet_loss_pct_lag_1m": 3.0,
                "prb_utilization_pct_lag_1m": 90.0,
                "kp": 5.0,
                "dst_lag_1h": -60.0,
                "dst_lag_3h": -45.0,
                "kp_lag_3h": 4.0,
            },
        ]
    )
    y_fit = pd.Series([1, 0])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    clf = DummyClassifier(strategy="prior")
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_fit, y_fit)
    return pipe


def test_health_and_predict_without_model(tmp_path: Path, monkeypatch):
    empty_models_dir = tmp_path / "empty_models"
    empty_models_dir.mkdir()
    monkeypatch.setattr(api, "MODELS_DIR", empty_models_dir)
    monkeypatch.delenv("MODEL_PATH", raising=False)

    with TestClient(api.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is False

        pred_resp = client.post("/predict", json=_sample_payload())
        assert pred_resp.status_code == 503


def test_predict_with_loaded_model_and_validation(tmp_path: Path, monkeypatch):
    model_file = tmp_path / "dummy_model.joblib"
    joblib.dump(_build_dummy_pipeline(), model_file)
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    with TestClient(api.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is True
        assert health_resp.json()["model_artifact"] == "dummy_model.joblib"

        ok_resp = client.post("/predict", json=_sample_payload())
        assert ok_resp.status_code == 200
        data = ok_resp.json()
        assert data["sla_compliant_pred"] in (0, 1)
        assert data["sla_breach_risk"] == 1 - data["sla_compliant_pred"]
        assert pytest.approx(data["prob_sla_compliant"] + data["prob_sla_breach"], abs=1e-5) == 1.0

        bad_payload = _sample_payload()
        bad_payload["prb_utilization_pct"] = 150.0  # exceeds le=100.0 constraint
        bad_resp = client.post("/predict", json=bad_payload)
        assert bad_resp.status_code == 422