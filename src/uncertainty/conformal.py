"""
Sprint 4 Task 4.1: Split Conformal Prediction & Epistemic Uncertainty Calibration.

Provides:
1. Standardized-residual split conformal calibration:
      s_i = |y_i - mu_i| / max(sigma_i, eps)
   with exact finite-sample quantile level ceil((n + 1) * level) / n.
2. Gaussian sigma-scaling calibration factor c_90 = q_90 / z_90 so calibrated
   predictive distribution N(mu, (c * sigma)^2) yields calibrated tail
   probabilities P(RUL <= h) for cost-aware maintenance decisions.
3. Multi-level coverage evaluation (50%, 60%, 70%, 80%, 90%, 95%) before and
   after calibration, with bootstrap 95% confidence intervals over test engines.
"""

from typing import Dict, Any, List, Sequence, Tuple
import numpy as np
from scipy.stats import norm

EPS = 1.0  # Minimum 1-cycle uncertainty floor to prevent division blow-up at RUL=0/125 clipping boundaries

Z_SCORES = {
    0.50: float(norm.ppf(0.75)),   # 0.6745
    0.60: float(norm.ppf(0.80)),   # 0.8416
    0.70: float(norm.ppf(0.85)),   # 1.0364
    0.80: float(norm.ppf(0.90)),   # 1.2816
    0.90: float(norm.ppf(0.95)),   # 1.6449
    0.95: float(norm.ppf(0.975)),  # 1.9600
}


def compute_standardized_residuals(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """Computes normalized nonconformity scores |y - mu| / max(sigma, eps)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(np.asarray(sigma, dtype=np.float64), eps)
    return np.abs(y_t - m) / s


def finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Split conformal finite-sample quantile: ceil((n + 1) * level) / n."""
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("Calibration scores cannot be empty.")
    k = int(np.ceil((n + 1) * level))
    idx = min(max(k - 1, 0), n - 1)
    return float(arr[idx])


def fit_split_conformal(
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
    levels: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95),
) -> Dict[str, Any]:
    """
    Fits split conformal quantiles q_level on standardized residuals strictly on
    calibration data, plus a Gaussian sigma-scaling factor c_90 = q_90 / 1.6449.
    """
    scores = compute_standardized_residuals(y_cal, mu_cal, sigma_cal)
    quantiles = {}
    for lvl in levels:
        quantiles[f"{int(round(lvl * 100))}"] = round(finite_sample_quantile(scores, lvl), 4)

    q90 = quantiles.get("90", finite_sample_quantile(scores, 0.90))
    sigma_scale_90 = round(q90 / Z_SCORES[0.90], 4)

    return {
        "n_calibration": int(len(scores)),
        "quantiles": quantiles,
        "sigma_scale_90": sigma_scale_90,
        "score_median": round(float(np.median(scores)), 4),
        "score_mean": round(float(np.mean(scores)), 4),
    }


def bootstrap_coverage_ci(
    covered_mask: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes percentile 95% bootstrap CI for empirical coverage (%) over engines."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(covered_mask, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 1), round(float(hi), 1)


def evaluate_coverage_levels(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    conformal_fit: Dict[str, Any],
    levels: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95),
    rul_max: float = 125.0,
    n_boot: int = 2000,
) -> List[Dict[str, Any]]:
    """
    Evaluates uncalibrated Gaussian intervals, split conformal intervals, and
    scaled-sigma Gaussian intervals across nominal coverage levels.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    m = np.clip(np.asarray(mu, dtype=np.float64), 0.0, rul_max)
    s = np.maximum(np.asarray(sigma, dtype=np.float64), EPS)
    scale = float(conformal_fit["sigma_scale_90"])

    rows = []
    for lvl in levels:
        key = str(int(round(lvl * 100)))
        z = Z_SCORES[lvl]
        q_conf = float(conformal_fit["quantiles"][key])

        # 1. Raw uncalibrated Gaussian: [mu - z*sigma, mu + z*sigma]
        lo_raw = np.maximum(0.0, m - z * s)
        hi_raw = np.minimum(rul_max, m + z * s)
        cov_raw_mask = (y_t >= lo_raw) & (y_t <= hi_raw)
        cov_raw = round(float(cov_raw_mask.mean() * 100.0), 1)
        ci_raw = bootstrap_coverage_ci(cov_raw_mask, n_boot=n_boot, seed=42)
        w_raw = round(float(np.mean(hi_raw - lo_raw)), 1)

        # 2. Split conformal: [mu - q_conf*sigma, mu + q_conf*sigma]
        lo_conf = np.maximum(0.0, m - q_conf * s)
        hi_conf = np.minimum(rul_max, m + q_conf * s)
        cov_conf_mask = (y_t >= lo_conf) & (y_t <= hi_conf)
        cov_conf = round(float(cov_conf_mask.mean() * 100.0), 1)
        ci_conf = bootstrap_coverage_ci(cov_conf_mask, n_boot=n_boot, seed=42)
        w_conf = round(float(np.mean(hi_conf - lo_conf)), 1)

        # 3. Scaled-sigma Gaussian: [mu - z*(scale*sigma), mu + z*(scale*sigma)]
        lo_sc = np.maximum(0.0, m - z * (scale * s))
        hi_sc = np.minimum(rul_max, m + z * (scale * s))
        cov_sc_mask = (y_t >= lo_sc) & (y_t <= hi_sc)
        cov_sc = round(float(cov_sc_mask.mean() * 100.0), 1)
        ci_sc = bootstrap_coverage_ci(cov_sc_mask, n_boot=n_boot, seed=42)
        w_sc = round(float(np.mean(hi_sc - lo_sc)), 1)

        rows.append({
            "nominal_pct": int(round(lvl * 100)),
            "z_gaussian": round(z, 4),
            "q_conformal": round(q_conf, 4),
            "raw_coverage_pct": cov_raw,
            "raw_ci95": list(ci_raw),
            "raw_width": w_raw,
            "conformal_coverage_pct": cov_conf,
            "conformal_ci95": list(ci_conf),
            "conformal_width": w_conf,
            "scaled_coverage_pct": cov_sc,
            "scaled_ci95": list(ci_sc),
            "scaled_width": w_sc,
        })

    return rows


def calibrated_failure_prob(
    mu: np.ndarray,
    sigma: np.ndarray,
    horizon: float,
    sigma_scale: float = 1.0,
    eps: float = EPS,
) -> np.ndarray:
    """
    Computes failure risk P(RUL <= horizon) under the calibrated predictive
    distribution N(mu, (sigma_scale * sigma)^2).
    """
    m = np.asarray(mu, dtype=np.float64)
    s_cal = np.maximum(np.asarray(sigma, dtype=np.float64) * float(sigma_scale), eps)
    return norm.cdf((horizon - m) / s_cal)
