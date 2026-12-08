"""
FastAPI Inference Service for Turbofan RUL Estimation & Cost-Aware Maintenance Decisions.

Endpoints:
  GET  /health   - Service status, model metadata, and calibration parameters
  POST /predict  - Accepts an engine's last 30 flight cycles (14 active FD001 sensors)
                   and returns RUL point estimate, calibrated 90% conformal interval,
                   calibrated failure probability P(RUL <= h), and recommended action.
"""

import os
import json
import time
import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.models.unified_trainer import FlexibleLSTM, set_seed
from src.uncertainty.conformal import calibrated_failure_prob
from src.decision.cost_policy import CostConfig, analytical_renewal_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rul_api")

MODEL_DIR = os.environ.get("RUL_MODEL_DIR", "models/champion_lstm_w30")


def enable_mc_dropout_only(model: nn.Module) -> None:
    """Keeps BatchNorm in eval mode (frozen running stats) while enabling Dropout layers."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


class PredictionRequest(BaseModel):
    engine_id: str = Field(default="ENG-001", description="Identifier for the engine being evaluated")
    sensor_window: List[List[float]] = Field(
        ...,
        description="2D matrix of shape (30, 14) representing the last 30 flight cycles across the 14 active FD001 sensors (already raw or pre-normalized depending on `is_normalized`).",
    )
    is_normalized: bool = Field(
        default=False,
        description="Set True if sensor_window is already scaled to [0, 1]; False applies training Min-Max scalers.",
    )
    horizon: float = Field(default=10.0, gt=0.0, le=60.0, description="Planning horizon h (flight cycles)")
    c_sched: float = Field(default=10_000.0, gt=0.0, description="Illustrative planned replacement cost ($)")
    c_fail: float = Field(default=100_000.0, gt=0.0, description="Illustrative unplanned failure cost ($)")
    c_waste: float = Field(default=0.0, ge=0.0, description="Illustrative wasted-life cost ($/cycle)")
    mc_passes: int = Field(default=50, ge=10, le=200, description="Monte Carlo Dropout forward passes")

    @field_validator("sensor_window")
    @classmethod
    def validate_window_shape(cls, v: List[List[float]]) -> List[List[float]]:
        if len(v) != 30:
            raise ValueError(f"sensor_window must have exactly 30 rows (cycles), got {len(v)}.")
        for idx, row in enumerate(v):
            if len(row) != 14:
                raise ValueError(f"Row {idx} must have 14 sensor features, got {len(row)}.")
            if not all(np.isfinite(x) for x in row):
                raise ValueError(f"Row {idx} contains NaN or Inf values.")
        return v


class PredictionResponse(BaseModel):
    engine_id: str
    predicted_rul: float
    raw_sigma: float
    calibrated_sigma: float
    ci_90_lower: float
    ci_90_upper: float
    horizon_cycles: float
    failure_probability: float
    renewal_threshold_tau: float
    recommended_action: str
    latency_ms: float
    model_version: str


class ModelBundle:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir = model_dir
        self.model: Optional[FlexibleLSTM] = None
        self.pre_cfg: Dict[str, Any] = {}
        self.cal_cfg: Dict[str, Any] = {}
        self.loaded: bool = False

    def load(self):
        model_path = os.path.join(self.model_dir, "model.pt")
        pre_path = os.path.join(self.model_dir, "preprocessor.json")
        cal_path = os.path.join(self.model_dir, "calibration.json")
        if not (os.path.exists(model_path) and os.path.exists(pre_path) and os.path.exists(cal_path)):
            logger.warning("Champion model artifacts not found in %s", self.model_dir)
            self.loaded = False
            return

        with open(pre_path) as f:
            self.pre_cfg = json.load(f)
        with open(cal_path) as f:
            self.cal_cfg = json.load(f)

        arch = self.pre_cfg["architecture"]
        self.model = FlexibleLSTM(
            input_dim=arch["input_dim"],
            hidden_dim1=arch["hidden_dim1"],
            hidden_dim2=arch["hidden_dim2"],
            dropout=arch["dropout"],
        )
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.loaded = True
        logger.info("Loaded champion W=30 Stacked LSTM artifact from %s", self.model_dir)

    def normalize(self, arr: np.ndarray) -> np.ndarray:
        sensors = self.pre_cfg["retained_sensors"]
        scalers = self.pre_cfg["global_scalers"]
        out = arr.astype(np.float32).copy()
        for j, s in enumerate(sensors):
            lo, hi = scalers[s]
            denom = max(hi - lo, 1e-6)
            out[:, j] = np.clip((out[:, j] - lo) / denom, 0.0, 1.0)
        return out


bundle = ModelBundle()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bundle.load()
    yield


app = FastAPI(
    title="Turbofan Engine RUL & Cost-Aware Maintenance API",
    description="Calibrated epistemic uncertainty (MC Dropout + Split Conformal) and renewal-cost maintenance decision support for NASA C-MAPSS FD001.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    if not bundle.loaded:
        bundle.load()
    return {
        "status": "ok" if bundle.loaded else "model_not_loaded",
        "model_dir": bundle.model_dir,
        "window_size": bundle.pre_cfg.get("window_size", 30),
        "n_sensors": len(bundle.pre_cfg.get("retained_sensors", [])),
        "sigma_scale_90": bundle.cal_cfg.get("sigma_scale_90"),
        "q90_conformal": bundle.cal_cfg.get("quantiles", {}).get("90"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    t0 = time.perf_counter()
    if not bundle.loaded:
        bundle.load()
    if not bundle.loaded or bundle.model is None:
        raise HTTPException(status_code=503, detail="Champion model artifact is not loaded.")

    arr = np.asarray(req.sensor_window, dtype=np.float32)
    if not req.is_normalized:
        arr = bundle.normalize(arr)

    rul_max = float(bundle.pre_cfg.get("rul_max", 125.0))
    x_tensor = torch.tensor(arr[None, :, :], dtype=torch.float32)
    # Batch repeated across MC passes in a single vectorized forward pass for low latency
    x_batch = x_tensor.repeat(req.mc_passes, 1, 1)

    set_seed(42)
    enable_mc_dropout_only(bundle.model)
    with torch.no_grad():
        preds = bundle.model(x_batch).cpu().numpy()
    preds = np.clip(preds, 0.0, rul_max)

    mu = float(np.mean(preds))
    raw_sig = float(np.std(preds))
    q90 = float(bundle.cal_cfg["quantiles"]["90"])
    sig_scale = float(bundle.cal_cfg["sigma_scale_90"])
    cal_sig = raw_sig * sig_scale

    ci_lo = float(np.clip(mu - q90 * raw_sig, 0.0, rul_max))
    ci_hi = float(np.clip(mu + q90 * raw_sig, 0.0, rul_max))

    p_fail = float(calibrated_failure_prob(np.array([mu]), np.array([raw_sig]), horizon=req.horizon, sigma_scale=sig_scale)[0])
    cost_cfg = CostConfig(c_sched=req.c_sched, c_fail=req.c_fail, c_waste=req.c_waste)
    tau_info = analytical_renewal_threshold(cost_cfg, mean_lifetime=206.3, horizon=req.horizon)
    tau_ren = tau_info["renewal_tau"]

    if p_fail >= tau_ren:
        action = "SCHEDULE_MAINTENANCE"
    elif p_fail >= 0.5 * tau_ren:
        action = "MONITOR_CLOSELY"
    else:
        action = "CONTINUE_OPERATION"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "engine=%s rul=%.2f ci90=[%.1f, %.1f] p_fail=%.4f tau=%.4f action=%s latency=%.2fms",
        req.engine_id, mu, ci_lo, ci_hi, p_fail, tau_ren, action, latency_ms,
    )

    return PredictionResponse(
        engine_id=req.engine_id,
        predicted_rul=round(mu, 2),
        raw_sigma=round(raw_sig, 2),
        calibrated_sigma=round(cal_sig, 2),
        ci_90_lower=round(ci_lo, 2),
        ci_90_upper=round(ci_hi, 2),
        horizon_cycles=req.horizon,
        failure_probability=round(p_fail, 4),
        renewal_threshold_tau=round(tau_ren, 4),
        recommended_action=action,
        latency_ms=latency_ms,
        model_version="champion_lstm_w30_v1",
    )
