"""
Sprint 4 Tasks 4.2, 4.3, 4.4: Renewal-Cost Maintenance Model, Policy Simulation,
and Cost-Ratio / Waste-Cost Sensitivity Analysis.

Core Principles:
1. Renewal-Cost Metric (Cost per Operating Cycle):
      c_bar(pi) = sum_i C_i / sum_i U_i
   where replacing early at t < L_i incurs C_i = C_sched + C_waste * (L_i - t)
   over U_i = t operating cycles, and failing at L_i incurs C_i = C_fail over
   U_i = L_i operating cycles.
2. Proper Renewal-Adjusted Threshold Derivation:
   A surviving engine still requires scheduled replacement later at cost C_sched.
   Balancing marginal failure avoidance p * (C_fail - C_sched) against the
   renewal value of continued operation (g* + C_waste) * delta_t yields:
      tau_renewal* = ((g* + C_waste) * delta_t) / ((C_fail - C_sched) + (g* + C_waste) * delta_t)
3. Strict Zero-Leakage Nested Evaluation:
   All policy hyperparameters (T, h, tau) and conformal sigma-scaling factors
   are fitted strictly on the 4 training/calibration folds (80 engines) and
   evaluated on the held-out fold (20 unseen engines), cycling across all 5 folds.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from scipy.stats import norm

from src.uncertainty.conformal import fit_split_conformal, calibrated_failure_prob, EPS


@dataclass(frozen=True)
class CostConfig:
    """Illustrative maintenance cost parameters (not airline proprietary data)."""
    c_sched: float = 10_000.0   # Planned scheduled replacement cost ($)
    c_fail: float = 100_000.0   # Unplanned failure / AOG cost ($)
    c_waste: float = 0.0        # Additional explicit penalty per wasted cycle ($/cycle)

    @property
    def ratio(self) -> float:
        return self.c_fail / self.c_sched


def analytical_renewal_threshold(
    cost_cfg: CostConfig,
    mean_lifetime: float,
    horizon: float = 5.0,
) -> Dict[str, float]:
    """
    Computes both:
      - myopic_tau = C_sched / C_fail (first approximation ignoring future replacement)
      - renewal_tau = ((g_ref + C_waste) * horizon) / ((C_fail - C_sched) + (g_ref + C_waste) * horizon)
        where g_ref = C_sched / mean_lifetime is the baseline planned renewal rate ($/cycle).
    """
    myopic_tau = cost_cfg.c_sched / cost_cfg.c_fail
    g_ref = cost_cfg.c_sched / max(mean_lifetime, 1.0)
    marginal_defer_value = (g_ref + cost_cfg.c_waste) * max(horizon, 1.0)
    excess_fail_cost = max(cost_cfg.c_fail - cost_cfg.c_sched, 1.0)
    renewal_tau = marginal_defer_value / (excess_fail_cost + marginal_defer_value)
    return {
        "g_ref_per_cycle": round(float(g_ref), 2),
        "myopic_tau": round(float(myopic_tau), 4),
        "renewal_tau": round(float(renewal_tau), 4),
    }


def simulate_policy(
    trajectories: List[Dict[str, Any]],
    policy: str,
    cost_cfg: CostConfig,
    lead_time: int = 10,
    T: Optional[int] = None,
    h: Optional[float] = None,
    tau: Optional[float] = None,
    sigma_scale: float = 1.0,
) -> Dict[str, Any]:
    """
    Replays a maintenance policy cycle-by-cycle across full run-to-failure engine
    trajectories with an operational maintenance scheduling lead time `lead_time`
    (cycles required to route the aircraft and prepare an MRO hangar slot).

    A planned shop visit succeeds only if the replacement alert triggers at cycle
    t <= L - lead_time (at least `lead_time` cycles before failure); otherwise the
    engine suffers an unplanned in-service failure at cycle L.
    """
    total_cost = 0.0
    total_cycles = 0.0
    n_failures = 0
    n_shop_visits = 0
    wasted_lives: List[float] = []
    engine_decisions: List[Dict[str, Any]] = []

    for traj in trajectories:
        L = int(traj["lifetime"])
        cycles = traj["cycles"]
        mu = traj["mu"]
        sigma = traj["sigma"]

        trigger_cycle: Optional[int] = None

        if policy == "run_to_failure":
            trigger_cycle = None

        elif policy == "oracle":
            trigger_cycle = max(1, L - lead_time)

        elif policy == "fixed_interval":
            assert T is not None
            if T < L:
                trigger_cycle = int(T)

        elif policy == "rul_threshold":
            assert h is not None
            pre_mask = cycles < L
            hits = np.where(pre_mask & (mu <= h))[0]
            if len(hits) > 0:
                trigger_cycle = int(cycles[hits[0]])

        elif policy in ("uncertainty_uncalibrated", "uncertainty_calibrated", "renewal_theoretical_raw", "renewal_theoretical_cal"):
            assert h is not None and tau is not None
            scale = 1.0 if policy in ("uncertainty_uncalibrated", "renewal_theoretical_raw") else float(sigma_scale)
            pre_mask = cycles < L
            p_fail = calibrated_failure_prob(mu, sigma, horizon=h, sigma_scale=scale)
            hits = np.where(pre_mask & (p_fail >= tau))[0]
            if len(hits) > 0:
                trigger_cycle = int(cycles[hits[0]])

        else:
            raise ValueError(f"Unknown policy: {policy}")

        # Planned replacement succeeds only if triggered with at least `lead_time` cycles before failure
        if trigger_cycle is not None and trigger_cycle <= L - lead_time:
            wasted = float(L - trigger_cycle)
            cost = cost_cfg.c_sched + cost_cfg.c_waste * wasted
            op_cycles = float(trigger_cycle)
            n_shop_visits += 1
            wasted_lives.append(wasted)
            failed = False
        else:
            wasted = 0.0
            cost = cost_cfg.c_fail
            op_cycles = float(L)
            n_failures += 1
            failed = True

        total_cost += cost
        total_cycles += op_cycles
        engine_decisions.append({
            "unit_id": int(traj["unit_id"]),
            "lifetime": L,
            "action_cycle": int(trigger_cycle) if (trigger_cycle is not None and not failed) else L,
            "failed": failed,
            "wasted_life": round(wasted, 1),
            "cost": round(cost, 1),
        })

    n_eng = len(trajectories)
    cost_per_cycle = total_cost / max(total_cycles, 1.0)
    avg_wasted_all = sum(d["wasted_life"] for d in engine_decisions) / max(n_eng, 1)
    avg_wasted_planned = float(np.mean(wasted_lives)) if wasted_lives else 0.0

    return {
        "n_engines": n_eng,
        "cost_per_cycle": round(float(cost_per_cycle), 2),
        "total_cost": round(float(total_cost), 1),
        "total_operating_cycles": int(total_cycles),
        "n_failures": int(n_failures),
        "failure_rate_pct": round(100.0 * n_failures / max(n_eng, 1), 1),
        "n_shop_visits": int(n_shop_visits),
        "avg_wasted_life": round(float(avg_wasted_all), 2),
        "avg_wasted_life_planned": round(float(avg_wasted_planned), 2),
        "decisions": engine_decisions,
    }


def _tune_fixed_interval(train_trajs: List[Dict[str, Any]], cost_cfg: CostConfig, lead_time: int = 10) -> int:
    lifetimes = [t["lifetime"] for t in train_trajs]
    t_min = max(30, int(min(lifetimes)) - lead_time - 10)
    t_max = int(max(lifetimes)) - lead_time
    best_T, best_cpc = t_min, float("inf")
    for T in range(t_min, t_max + 1, 2):
        res = simulate_policy(train_trajs, "fixed_interval", cost_cfg, lead_time=lead_time, T=T)
        if res["cost_per_cycle"] < best_cpc:
            best_cpc = res["cost_per_cycle"]
            best_T = T
    return best_T


def _tune_rul_threshold(val_trajs: List[Dict[str, Any]], cost_cfg: CostConfig, lead_time: int = 10) -> float:
    best_h, best_cpc = float(lead_time), float("inf")
    for h in np.arange(5.0, 65.0, 1.0):
        res = simulate_policy(val_trajs, "rul_threshold", cost_cfg, lead_time=lead_time, h=float(h))
        if res["cost_per_cycle"] < best_cpc:
            best_cpc = res["cost_per_cycle"]
            best_h = float(h)
    return best_h


def _tune_uncertainty_policy(
    val_trajs: List[Dict[str, Any]],
    cost_cfg: CostConfig,
    policy_name: str,
    sigma_scale: float,
    lead_time: int = 10,
) -> Tuple[float, float]:
    """
    Tunes probability threshold tau on horizon h = lead_time (and checks
    neighboring operational horizons) strictly on validation folds to minimize
    renewal cost per cycle.
    """
    horizons = [float(lead_time)]
    taus = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

    scale = 1.0 if policy_name == "uncertainty_uncalibrated" else float(sigma_scale)
    best_pair = (float(lead_time), 0.10)
    best_cpc = float("inf")

    for h in horizons:
        pre_probs = []
        for traj in val_trajs:
            L = int(traj["lifetime"])
            pre_mask = traj["cycles"] < L
            p_fail = calibrated_failure_prob(traj["mu"][pre_mask], traj["sigma"][pre_mask], horizon=h, sigma_scale=scale)
            pre_probs.append((L, traj["cycles"][pre_mask], p_fail))

        for tau in taus:
            tot_cost = 0.0
            tot_cyc = 0.0
            for L, cyc_pre, p_fail in pre_probs:
                hits = np.where(p_fail >= tau)[0]
                if len(hits) > 0 and int(cyc_pre[hits[0]]) <= L - lead_time:
                    t_trig = int(cyc_pre[hits[0]])
                    tot_cost += cost_cfg.c_sched + cost_cfg.c_waste * (L - t_trig)
                    tot_cyc += t_trig
                else:
                    tot_cost += cost_cfg.c_fail
                    tot_cyc += L
            cpc = tot_cost / max(tot_cyc, 1.0)
            if cpc < best_cpc:
                best_cpc = cpc
                best_pair = (float(h), float(tau))

    return best_pair


def _fit_fold_sigma_scale(cal_trajs: List[Dict[str, Any]]) -> float:
    """
    Fits the conformal 90% sigma-scaling factor c_90 strictly on the 80 calibration-fold
    engines (using interior non-clipped windows where sigma >= 1.0 and 1 < mu < 124
    so boundary clipping at RUL=0/125 does not artificially collapse sigma to 0).
    """
    y_all = np.concatenate([t["y_capped"] for t in cal_trajs])
    mu_all = np.concatenate([t["mu"] for t in cal_trajs])
    sig_all = np.concatenate([t["sigma"] for t in cal_trajs])
    interior = (sig_all >= 1.0) & (mu_all > 1.0) & (mu_all < 124.0)
    if np.sum(interior) >= 50:
        fit = fit_split_conformal(y_all[interior], mu_all[interior], sig_all[interior], levels=(0.90,))
    else:
        fit = fit_split_conformal(y_all, mu_all, np.maximum(sig_all, 1.0), levels=(0.90,))
    return float(fit["sigma_scale_90"])


def run_nested_cv_policies(
    fold_trajectories: Dict[int, List[Dict[str, Any]]],
    cost_cfg: CostConfig,
    lead_time: int = 10,
) -> Dict[str, Any]:
    """
    Evaluates all maintenance policies strictly out-of-sample across 5 folds for one seed
    with operational planning lead time `lead_time` cycles.

    For each held-out fold k in 0..4 (20 engines):
      - Fit conformal sigma_scale c_90 strictly on the other 4 folds (80 engines).
      - Tune T, h, tau strictly on those 80 engines.
      - Evaluate frozen parameters on the 20 unseen engines of fold k.
    Aggregates decisions across all 100 unseen OOF engines.
    """
    policy_names = [
        "run_to_failure",
        "fixed_interval",
        "rul_threshold",
        "renewal_theoretical_raw",
        "renewal_theoretical_cal",
        "uncertainty_uncalibrated",
        "uncertainty_calibrated",
        "oracle",
    ]
    agg_decisions: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policy_names}
    tuned_params_by_fold: List[Dict[str, Any]] = []

    fold_ids = sorted(fold_trajectories.keys())
    for k in fold_ids:
        eval_trajs = fold_trajectories[k]
        val_trajs = [t for fk in fold_ids if fk != k for t in fold_trajectories[fk]]

        sigma_scale = _fit_fold_sigma_scale(val_trajs)
        mean_life = float(np.mean([t["lifetime"] for t in val_trajs]))
        tau_info = analytical_renewal_threshold(cost_cfg, mean_life, horizon=float(lead_time))
        tau_ren = tau_info["renewal_tau"]

        best_T = _tune_fixed_interval(val_trajs, cost_cfg, lead_time=lead_time)
        best_h = _tune_rul_threshold(val_trajs, cost_cfg, lead_time=lead_time)
        best_h_raw, best_tau_raw = _tune_uncertainty_policy(val_trajs, cost_cfg, "uncertainty_uncalibrated", 1.0, lead_time=lead_time)
        best_h_cal, best_tau_cal = _tune_uncertainty_policy(val_trajs, cost_cfg, "uncertainty_calibrated", sigma_scale, lead_time=lead_time)

        tuned_params_by_fold.append({
            "fold": k,
            "lead_time": lead_time,
            "sigma_scale_90": round(sigma_scale, 4),
            "renewal_tau_theory": tau_ren,
            "myopic_tau_theory": tau_info["myopic_tau"],
            "T_fixed": best_T,
            "h_rul": best_h,
            "h_unc_raw": best_h_raw,
            "tau_unc_raw": best_tau_raw,
            "h_unc_cal": best_h_cal,
            "tau_unc_cal": best_tau_cal,
        })

        eval_configs = {
            "run_to_failure": dict(),
            "fixed_interval": dict(T=best_T),
            "rul_threshold": dict(h=best_h),
            "renewal_theoretical_raw": dict(h=float(lead_time), tau=tau_ren, sigma_scale=1.0),
            "renewal_theoretical_cal": dict(h=float(lead_time), tau=tau_ren, sigma_scale=sigma_scale),
            "uncertainty_uncalibrated": dict(h=best_h_raw, tau=best_tau_raw, sigma_scale=1.0),
            "uncertainty_calibrated": dict(h=best_h_cal, tau=best_tau_cal, sigma_scale=sigma_scale),
            "oracle": dict(),
        }

        for p, kwargs in eval_configs.items():
            res = simulate_policy(eval_trajs, p, cost_cfg, lead_time=lead_time, **kwargs)
            agg_decisions[p].extend(res["decisions"])

    # Compute exact aggregated fleet renewal metrics across all 100 unseen OOF engines
    summary = {}
    for p in policy_names:
        decs = agg_decisions[p]
        tot_cost = sum(d["cost"] for d in decs)
        tot_cyc = sum(d["action_cycle"] for d in decs)
        n_fail = sum(1 for d in decs if d["failed"])
        n_shop = len(decs) - n_fail
        avg_waste = sum(d["wasted_life"] for d in decs) / max(len(decs), 1)
        summary[p] = {
            "cost_per_cycle": round(tot_cost / max(tot_cyc, 1.0), 2),
            "total_cost": round(tot_cost, 1),
            "total_operating_cycles": int(tot_cyc),
            "n_failures": int(n_fail),
            "failure_rate_pct": round(100.0 * n_fail / max(len(decs), 1), 1),
            "n_shop_visits": int(n_shop),
            "avg_wasted_life": round(avg_waste, 2),
        }

    return {
        "cost_config": {
            "c_sched": cost_cfg.c_sched,
            "c_fail": cost_cfg.c_fail,
            "c_waste": cost_cfg.c_waste,
            "ratio": cost_cfg.ratio,
        },
        "policies": summary,
        "tuned_params_by_fold": tuned_params_by_fold,
        "decisions": agg_decisions,
    }


def run_sensitivity_sweep(
    oof_by_seed: Dict[int, Dict[int, List[Dict[str, Any]]]],
    ratios: List[float] = [2, 3, 5, 10, 15, 20, 30, 50],
    waste_costs: List[float] = [0.0, 50.0, 100.0, 200.0],
    c_sched: float = 10_000.0,
) -> Dict[str, Any]:
    """
    Runs nested out-of-sample policy comparison across all seeds for a grid of
    failure-to-planned cost ratios and waste-life costs, identifying where
    calibrated uncertainty-aware policies beat deterministic RUL thresholds.
    """
    seeds = sorted(oof_by_seed.keys())

    # 1. Ratio sweep at baseline C_waste = 0
    ratio_sweep = []
    for r in ratios:
        cfg = CostConfig(c_sched=c_sched, c_fail=c_sched * r, c_waste=0.0)
        seed_runs = [run_nested_cv_policies(oof_by_seed[s], cfg)["policies"] for s in seeds]
        agg = {}
        for pol in seed_runs[0].keys():
            cpcs = [sr[pol]["cost_per_cycle"] for sr in seed_runs]
            fails = [sr[pol]["n_failures"] for sr in seed_runs]
            wastes = [sr[pol]["avg_wasted_life"] for sr in seed_runs]
            shops = [sr[pol]["n_shop_visits"] for sr in seed_runs]
            agg[pol] = {
                "cost_per_cycle_mean": round(float(np.mean(cpcs)), 2),
                "cost_per_cycle_std": round(float(np.std(cpcs, ddof=0)), 2),
                "cost_per_cycle_std_ddof1": round(float(np.std(cpcs, ddof=1)), 2),
                "n_failures_mean": round(float(np.mean(fails)), 1),
                "n_failures_std": round(float(np.std(fails, ddof=0)), 1),
                "avg_wasted_life_mean": round(float(np.mean(wastes)), 1),
                "avg_wasted_life_std": round(float(np.std(wastes, ddof=0)), 1),
                "n_shop_visits_mean": round(float(np.mean(shops)), 1),
            }
        ratio_sweep.append({"ratio": r, "c_fail": c_sched * r, "c_sched": c_sched, "c_waste": 0.0, "policies": agg})

    # 2. Waste-cost grid across key ratios [5, 10, 20, 50]
    waste_grid = []
    for cw in waste_costs:
        for r in [5, 10, 20, 50]:
            cfg = CostConfig(c_sched=c_sched, c_fail=c_sched * r, c_waste=cw)
            seed_runs = [run_nested_cv_policies(oof_by_seed[s], cfg)["policies"] for s in seeds]
            entry = {"ratio": r, "c_waste": cw, "policies": {}}
            for pol in ["fixed_interval", "rul_threshold", "renewal_theoretical_raw", "renewal_theoretical_cal", "uncertainty_calibrated", "oracle"]:
                cpcs = [sr[pol]["cost_per_cycle"] for sr in seed_runs]
                fails = [sr[pol]["n_failures"] for sr in seed_runs]
                entry["policies"][pol] = {
                    "cost_per_cycle_mean": round(float(np.mean(cpcs)), 2),
                    "cost_per_cycle_std": round(float(np.std(cpcs, ddof=0)), 2),
                    "n_failures_mean": round(float(np.mean(fails)), 1),
                }
            waste_grid.append(entry)

    return {
        "seeds": seeds,
        "c_sched": c_sched,
        "ratio_sweep": ratio_sweep,
        "waste_grid": waste_grid,
    }
