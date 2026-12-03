import logging
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from config import MODELS_DIR

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_artifact()
    yield

app = FastAPI(
    title="5G SLA & Signal Intelligence API",
    description="Real-time SLA compliance and breach-risk scoring using 5G KPIs and space weather lags.",
    version="0.1.0",
    lifespan=lifespan,
)


class TelemetryPredictionRequest(BaseModel):
    cell_type: str = Field(..., examples=["macro"])
    slice_type: Literal["eMBB", "URLLC", "mMTC", "HC"] = Field(..., examples=["URLLC"])
    packet_loss_pct: float = Field(..., ge=0.0, examples=[1.8])
    handover_count: int = Field(default=0, ge=0, examples=[2])
    rsrp_dbm: float = Field(..., examples=[-98.0])
    rsrq_db: float = Field(..., examples=[-12.5])
    prb_utilization_pct: float = Field(..., ge=0.0, le=100.0, examples=[84.0])
    active_users: int = Field(..., ge=0, examples=[145])
    latency_ms_lag_1m: float = Field(..., ge=0.0, examples=[28.0])
    packet_loss_pct_lag_1m: float = Field(..., ge=0.0, examples=[1.2])
    prb_utilization_pct_lag_1m: float = Field(..., ge=0.0, le=100.0, examples=[79.0])
    kp: float = Field(default=2.0, ge=0.0, le=9.0, examples=[3.3333])
    dst_lag_1h: float = Field(default=-15.0, examples=[-28.0])
    dst_lag_3h: float = Field(default=-12.0, examples=[-20.0])
    kp_lag_3h: float = Field(default=2.0, ge=0.0, le=9.0, examples=[2.6667])


class TelemetryPredictionResponse(BaseModel):
    sla_compliant_pred: int
    sla_breach_risk: int
    prob_sla_compliant: float
    prob_sla_breach: float
    model_artifact: str


def _resolve_model_path() -> Optional[Path]:
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        p = Path(env_path)
        return p if p.exists() else None

    if not MODELS_DIR.exists():
        return None
    artifacts = sorted(MODELS_DIR.glob("*.joblib"))
    return artifacts[0] if artifacts else None


@app.on_event("startup")
def load_model_artifact() -> None:
    model_path = _resolve_model_path()
    if model_path is not None:
        app.state.model = joblib.load(model_path)
        app.state.model_name = model_path.name
        logger.info("Loaded model artifact from %s", model_path)
    else:
        app.state.model = None
        app.state.model_name = None
        logger.warning("No serialized .joblib model found in %s", MODELS_DIR)


@app.get("/health")
def health() -> dict:
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_artifact": getattr(app.state, "model_name", None),
    }


@app.post("/predict", response_model=TelemetryPredictionResponse)
def predict(payload: TelemetryPredictionRequest) -> TelemetryPredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run training pipeline first or set MODEL_PATH.",
        )

    row_df = pd.DataFrame([payload.model_dump()])
    prob_compliant = float(model.predict_proba(row_df)[0][1])
    prob_breach = round(1.0 - prob_compliant, 6)
    pred_compliant = int(prob_compliant >= 0.5)

    return TelemetryPredictionResponse(
        sla_compliant_pred=pred_compliant,
        sla_breach_risk=1 - pred_compliant,
        prob_sla_compliant=round(prob_compliant, 6),
        prob_sla_breach=prob_breach,
        model_artifact=app.state.model_name,
    )
