"""
Automated Unit & Integration Test Suite for Turbofan RUL Prognostics Pipeline.

Verifies:
1. Strict zero-leakage engine splitting (no engine appears in both train, early-stop, or OOF/val sets).
2. Exact known-value metric tests for RMSE, MAE, and NASA Asymmetric Scoring Function.
3. Split conformal prediction finite-sample coverage guarantee on calibrated synthetic residuals.
4. Renewal-cost maintenance simulator exact cost-per-cycle accounting and policy dominance bounds.
5. FastAPI /health and /predict endpoints (when fastapi and model artifact are installed).
"""

import os
import numpy as np
import pandas as pd
import pytest

from src.models.unified_trainer import compute_rmse, compute_mae, compute_nasa_score
from src.preprocessing.multicondition_preprocess import MultiConditionPreprocessor, COLUMN_NAMES
from src.uncertainty.conformal import fit_split_conformal, evaluate_coverage_levels, calibrated_failure_prob
from src.decision.cost_policy import CostConfig, analytical_renewal_threshold, simulate_policy
from scripts.run_sprint4_oof_calibration import make_engine_folds


# ------------------------------------------------------------------------------
# 1. Zero-Leakage Engine Splitting Tests
# ------------------------------------------------------------------------------
def test_engine_folds_strictly_disjoint_and_complete():
    units = list(range(1, 101))
    folds = make_engine_folds(units, n_folds=5, seed=42)
    assert len(folds) == 5
    all_seen = []
    for f in folds:
        assert len(f) == 20
        all_seen.extend(f)
    assert len(all_seen) == 100
    assert set(all_seen) == set(units)


def test_preprocessor_no_engine_in_both_train_and_val():
    if not os.path.exists("data/raw/train_FD001.txt"):
        pytest.skip("FD001 raw data not present in CI checkout.")
    df_train = pd.read_csv("data/raw/train_FD001.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    pre = MultiConditionPreprocessor(subset="FD001", window_size=30, rul_max=125.0, val_ratio=0.20)
    pre.fit(df_train)
    assert len(pre.train_units) == 80
    assert len(pre.val_units) == 20
    assert set(pre.train_units).isdisjoint(set(pre.val_units))
    assert set(pre.train_units).union(set(pre.val_units)) == set(df_train["unit_number"].unique())


# ------------------------------------------------------------------------------
# 2. Exact Known-Value Metric Tests
# ------------------------------------------------------------------------------
def test_rmse_and_mae_known_values():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([13.0, 16.0, 30.0, 44.0])  # errors: +3, -4, 0, +4
    # RMSE = sqrt((9 + 16 + 0 + 16) / 4) = sqrt(41/4) = sqrt(10.25)
    assert np.isclose(compute_rmse(y_true, y_pred), np.sqrt(10.25), atol=1e-6)
    # MAE = (3 + 4 + 0 + 4) / 4 = 2.75
    assert np.isclose(compute_mae(y_true, y_pred), 2.75, atol=1e-6)


def test_nasa_asymmetric_score_known_values_and_asymmetry():
    y_true = np.array([50.0])
    # Early by 13 cycles -> exp(13/13) - 1 = e - 1
    s_early = compute_nasa_score(y_true, np.array([37.0]))
    assert np.isclose(s_early, np.e - 1.0, atol=1e-6)
    # Late by 10 cycles -> exp(10/10) - 1 = e - 1
    s_late_10 = compute_nasa_score(y_true, np.array([60.0]))
    assert np.isclose(s_late_10, np.e - 1.0, atol=1e-6)
    # Late by 13 cycles must be strictly larger than early by 13 cycles
    s_late_13 = compute_nasa_score(y_true, np.array([63.0]))
    assert s_late_13 > s_early
    # Perfect prediction -> 0.0
    assert np.isclose(compute_nasa_score(y_true, y_true), 0.0, atol=1e-9)


# ------------------------------------------------------------------------------
# 3. Split Conformal Calibration Guarantee Test
# ------------------------------------------------------------------------------
def test_split_conformal_recalibrates_overconfident_sigma():
    rng = np.random.default_rng(123)
    n_cal, n_test = 1000, 1000
    # True noise std is 2.5x larger than reported raw sigma (over-confident raw sigma)
    mu_cal = rng.uniform(30, 100, size=n_cal)
    sig_cal = rng.uniform(2.0, 6.0, size=n_cal)
    y_cal = np.clip(mu_cal + rng.normal(0.0, 2.5 * sig_cal), 0.0, 125.0)

    mu_te = rng.uniform(30, 100, size=n_test)
    sig_te = rng.uniform(2.0, 6.0, size=n_test)
    y_te = np.clip(mu_te + rng.normal(0.0, 2.5 * sig_te), 0.0, 125.0)

    fit = fit_split_conformal(y_cal, mu_cal, sig_cal)
    rows = evaluate_coverage_levels(y_te, mu_te, sig_te, fit, levels=(0.50, 0.80, 0.90), n_boot=200)
    row90 = [r for r in rows if r["nominal_pct"] == 90][0]

    # Raw coverage should be severely over-confident (< 65%), conformal should be near 90%
    assert row90["raw_coverage_pct"] < 65.0
    assert 86.0 <= row90["conformal_coverage_pct"] <= 94.0
    assert fit["sigma_scale_90"] > 2.0


# ------------------------------------------------------------------------------
# 4. Renewal-Cost Decision Rule & Simulator Exactness Tests
# ------------------------------------------------------------------------------
def test_renewal_cost_simulator_exact_accounting():
    # Two deterministic synthetic engines with lifetimes 100 and 150
    trajs = [
        {
            "unit_id": 1,
            "lifetime": 100,
            "cycles": np.arange(30, 101),
            "mu": 100.0 - np.arange(30, 101),
            "sigma": np.full(71, 5.0),
        },
        {
            "unit_id": 2,
            "lifetime": 150,
            "cycles": np.arange(30, 151),
            "mu": 150.0 - np.arange(30, 151),
            "sigma": np.full(121, 5.0),
        },
    ]
    cfg = CostConfig(c_sched=10_000.0, c_fail=100_000.0, c_waste=100.0)

    # RTF: total cost = 200,000 over 250 operating cycles -> $800/cycle
    rtf = simulate_policy(trajs, "run_to_failure", cfg, lead_time=1)
    assert rtf["n_failures"] == 2
    assert rtf["n_shop_visits"] == 0
    assert np.isclose(rtf["cost_per_cycle"], 200_000.0 / 250.0, atol=0.01)

    # Oracle (lead_time=1): replaces at 99 and 149 -> 1 wasted cycle each -> cost = 2 * 10,100 over 248 cycles
    orc = simulate_policy(trajs, "oracle", cfg, lead_time=1)
    assert orc["n_failures"] == 0
    assert orc["n_shop_visits"] == 2
    assert np.isclose(orc["cost_per_cycle"], 20_200.0 / 248.0, atol=0.01)
    assert orc["cost_per_cycle"] < rtf["cost_per_cycle"]

    # Renewal threshold must be strictly tighter than myopic C_sched / C_fail
    th = analytical_renewal_threshold(cfg, mean_lifetime=200.0, horizon=5.0)
    assert th["renewal_tau"] < th["myopic_tau"]


# ------------------------------------------------------------------------------
# 5. FastAPI Endpoint Integration Test
# ------------------------------------------------------------------------------
def test_fastapi_health_and_predict():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert "status" in body

    if body["status"] == "ok":
        window = [[0.5] * 14 for _ in range(30)]
        r_pred = client.post(
            "/predict",
            json={"engine_id": "TEST-01", "sensor_window": window, "is_normalized": True},
        )
        assert r_pred.status_code == 200
        out = r_pred.json()
        assert 0.0 <= out["predicted_rul"] <= 125.0
        assert out["ci_90_lower"] <= out["predicted_rul"] <= out["ci_90_upper"]
        assert 0.0 <= out["failure_probability"] <= 1.0
        assert out["recommended_action"] in {"SCHEDULE_MAINTENANCE", "MONITOR_CLOSELY", "CONTINUE_OPERATION"}

        # Validation error on wrong shape (29 rows instead of 30)
        r_bad = client.post(
            "/predict",
            json={"engine_id": "BAD", "sensor_window": window[:29], "is_normalized": True},
        )
        assert r_bad.status_code == 422
