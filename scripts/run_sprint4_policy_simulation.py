#!/usr/bin/env python3
"""
Sprint 4 Tasks 4.2, 4.3, 4.4: Renewal-Cost Policy Simulation & Sensitivity Analysis.

Loads the out-of-fold full run-to-failure trajectories from
results/sprint4_oof_predictions.npz (100 FD001 training engines x 5 seeds) and:
1. Evaluates all policies strictly out-of-sample (5-fold nested CV per seed;
   T, h, tau, and sigma_scale fitted ONLY on the 4 non-test folds = 80 engines)
   at baseline illustrative costs: C_sched = $10,000, C_fail = $100,000 (ratio 10x),
   C_waste = $0/cycle.
2. Runs full sensitivity sweep across failure-to-planned ratios R in [2, 3, 5, 10, 15, 20, 30, 50]
   and explicit waste costs C_waste in [$0, $50, $100, $200]/cycle.
3. Identifies the exact break-even cost ratio where the Calibrated Uncertainty-Aware
   policy beats the Deterministic RUL Threshold policy.
4. Extracts an illustrative held-out engine timeline showing true RUL, predicted mu,
   calibrated 90% interval, and exact trigger cycles for each policy.
5. Saves everything to results/sprint4_policy_results.json.
"""

import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.decision.cost_policy import (
    CostConfig,
    analytical_renewal_threshold,
    run_nested_cv_policies,
    run_sensitivity_sweep,
)
from src.uncertainty.conformal import fit_split_conformal, calibrated_failure_prob

SEEDS = [42, 123, 456, 789, 2026]
C_SCHED = 10_000.0
BASELINE_RATIO = 10.0


def build_oof_trajectories_by_seed(npz_path: str):
    """Unpacks results/sprint4_oof_predictions.npz into seed -> fold -> list of engine trajectory dicts."""
    raw = np.load(npz_path)
    oof_by_seed = {}

    for seed in SEEDS:
        u_ids = raw[f"seed_{seed}_unit_ids"]
        f_ids = raw[f"seed_{seed}_fold_ids"]
        cycles = raw[f"seed_{seed}_cycles"]
        lifetimes = raw[f"seed_{seed}_lifetimes"]
        y_raw = raw[f"seed_{seed}_y_raw"]
        y_cap = raw[f"seed_{seed}_y_cap"]
        mu = raw[f"seed_{seed}_mu"]
        sigma = raw[f"seed_{seed}_sigma"]

        folds = {k: [] for k in range(5)}
        for u in sorted(np.unique(u_ids).tolist()):
            m = u_ids == u
            order = np.argsort(cycles[m])
            fold_k = int(f_ids[m][0])
            folds[fold_k].append({
                "unit_id": int(u),
                "fold": fold_k,
                "lifetime": int(lifetimes[m][0]),
                "cycles": cycles[m][order],
                "y_raw": y_raw[m][order],
                "y_capped": y_cap[m][order],
                "mu": mu[m][order],
                "sigma": sigma[m][order],
            })
        oof_by_seed[seed] = folds

    return oof_by_seed


def aggregate_baseline_across_seeds(oof_by_seed, cost_cfg: CostConfig):
    """Runs nested 5-fold policy simulation across all 5 seeds and summarizes mean ± std."""
    seed_outputs = {}
    for seed in SEEDS:
        seed_outputs[seed] = run_nested_cv_policies(oof_by_seed[seed], cost_cfg, lead_time=10)

    policy_names = list(seed_outputs[SEEDS[0]]["policies"].keys())
    summary = {}
    for p in policy_names:
        cpcs = [seed_outputs[s]["policies"][p]["cost_per_cycle"] for s in SEEDS]
        tots = [seed_outputs[s]["policies"][p]["total_cost"] for s in SEEDS]
        fails = [seed_outputs[s]["policies"][p]["n_failures"] for s in SEEDS]
        frates = [seed_outputs[s]["policies"][p]["failure_rate_pct"] for s in SEEDS]
        wastes = [seed_outputs[s]["policies"][p]["avg_wasted_life"] for s in SEEDS]
        shops = [seed_outputs[s]["policies"][p]["n_shop_visits"] for s in SEEDS]

        summary[p] = {
            "cost_per_cycle_mean": round(float(np.mean(cpcs)), 2),
            "cost_per_cycle_std": round(float(np.std(cpcs, ddof=0)), 2),
            "cost_per_cycle_std_ddof1": round(float(np.std(cpcs, ddof=1)), 2),
            "total_cost_mean": round(float(np.mean(tots)), 1),
            "total_cost_std": round(float(np.std(tots, ddof=0)), 1),
            "n_failures_mean": round(float(np.mean(fails)), 1),
            "n_failures_std": round(float(np.std(fails, ddof=0)), 1),
            "failure_rate_pct_mean": round(float(np.mean(frates)), 1),
            "avg_wasted_life_mean": round(float(np.mean(wastes)), 1),
            "avg_wasted_life_std": round(float(np.std(wastes, ddof=0)), 1),
            "n_shop_visits_mean": round(float(np.mean(shops)), 1),
            "n_shop_visits_std": round(float(np.std(shops, ddof=0)), 1),
        }

    return summary, seed_outputs


def pick_example_engine_timeline(oof_by_seed, seed42_nested):
    """
    Selects a clear illustrative held-out engine from Seed 42 where the
    Calibrated Uncertainty-Aware policy prevents a failure or triggers cleanly
    before failure while showing the difference vs Fixed Interval and RUL Threshold.
    """
    dec_by_pol = {
        pol: {d["unit_id"]: d for d in seed42_nested["decisions"][pol]}
        for pol in ["fixed_interval", "rul_threshold", "renewal_theoretical_raw", "renewal_theoretical_cal", "uncertainty_calibrated"]
    }
    fold_params = {fp["fold"]: fp for fp in seed42_nested["tuned_params_by_fold"]}

    # Prefer an engine where RUL threshold or uncalibrated failed, while calibrated succeeded!
    all_trajs = [t for k in range(5) for t in oof_by_seed[42][k]]
    chosen = None
    for traj in all_trajs:
        u = traj["unit_id"]
        d_rul = dec_by_pol["rul_threshold"][u]
        d_cal = dec_by_pol["uncertainty_calibrated"][u]
        d_raw_th = dec_by_pol["renewal_theoretical_raw"][u]
        d_cal_th = dec_by_pol["renewal_theoretical_cal"][u]
        if (d_rul["failed"] or d_raw_th["failed"]) and (not d_cal["failed"]) and (not d_cal_th["failed"]):
            if 150 <= traj["lifetime"] <= 260:
                chosen = traj
                break

    # Fallback: any engine where calibrated triggers safely near end-of-life (5-25 cycles before failure)
    if chosen is None:
        for traj in all_trajs:
            u = traj["unit_id"]
            d_cal = dec_by_pol["uncertainty_calibrated"][u]
            if (not d_cal["failed"]) and 5 <= d_cal["wasted_life"] <= 25:
                chosen = traj
                break
    if chosen is None:
        chosen = all_trajs[0]

    u = chosen["unit_id"]
    fk = chosen["fold"]
    fp = fold_params[fk]
    # Fit conformal q_90 strictly on the other 4 folds for this engine's band
    val_trajs = [t for k in range(5) if k != fk for t in oof_by_seed[42][k]]
    y_v = np.concatenate([t["y_capped"] for t in val_trajs])
    mu_v = np.concatenate([t["mu"] for t in val_trajs])
    sig_v = np.concatenate([t["sigma"] for t in val_trajs])
    int_v = (sig_v >= 1.0) & (mu_v > 1.0) & (mu_v < 124.0)
    c_fit = fit_split_conformal(y_v[int_v], mu_v[int_v], sig_v[int_v], levels=(0.90,))
    q90 = float(c_fit["quantiles"]["90"])
    scale = float(c_fit["sigma_scale_90"])

    p_fail_cal = calibrated_failure_prob(chosen["mu"], chosen["sigma"], horizon=fp["h_unc_cal"], sigma_scale=scale)

    return {
        "unit_id": int(u),
        "fold": int(fk),
        "lifetime": int(chosen["lifetime"]),
        "q90_conformal": round(q90, 4),
        "sigma_scale_90": round(scale, 4),
        "fold_tuned_params": fp,
        "cycles": chosen["cycles"].tolist(),
        "true_rul_raw": chosen["y_raw"].tolist(),
        "true_rul_capped": chosen["y_capped"].tolist(),
        "mu": np.round(chosen["mu"], 2).tolist(),
        "sigma_raw": np.round(chosen["sigma"], 2).tolist(),
        "ci90_raw_lo": np.round(np.maximum(0.0, chosen["mu"] - 1.6449 * chosen["sigma"]), 2).tolist(),
        "ci90_raw_hi": np.round(np.minimum(125.0, chosen["mu"] + 1.6449 * chosen["sigma"]), 2).tolist(),
        "ci90_cal_lo": np.round(np.maximum(0.0, chosen["mu"] - q90 * chosen["sigma"]), 2).tolist(),
        "ci90_cal_hi": np.round(np.minimum(125.0, chosen["mu"] + q90 * chosen["sigma"]), 2).tolist(),
        "p_fail_cal": np.round(p_fail_cal, 4).tolist(),
        "decisions": {pol: dec_by_pol[pol][u] for pol in dec_by_pol},
    }


def main():
    t0 = time.time()
    print("=" * 90)
    print("SPRINT 4 TASKS 4.2-4.4: RENEWAL-COST POLICY SIMULATION & SENSITIVITY ANALYSIS")
    print("=" * 90)

    oof_by_seed = build_oof_trajectories_by_seed("results/sprint4_oof_predictions.npz")
    mean_lifetime = float(np.mean([t["lifetime"] for k in range(5) for t in oof_by_seed[42][k]]))
    print(f"Loaded 100 full run-to-failure FD001 trajectories x {len(SEEDS)} seeds (mean lifetime: {mean_lifetime:.1f} cycles).")

    # 1. Baseline comparison at C_sched=$10,000, C_fail=$100,000 (10x), C_waste=$0, lead_time=10 cycles
    base_cfg = CostConfig(c_sched=C_SCHED, c_fail=C_SCHED * BASELINE_RATIO, c_waste=0.0)
    theory_ref = analytical_renewal_threshold(base_cfg, mean_lifetime, horizon=10.0)
    base_summary, seed_outputs = aggregate_baseline_across_seeds(oof_by_seed, base_cfg)

    print(f"\n[Baseline Cost Model (Illustrative): C_sched=${C_SCHED:,.0f}, C_fail=${C_SCHED*BASELINE_RATIO:,.0f} (10x), C_waste=$0/cycle, Lead Time=10 cycles]")
    print(f"  Myopic threshold C_sched/C_fail = {theory_ref['myopic_tau']:.4f} | Renewal threshold (h=10) = {theory_ref['renewal_tau']:.4f} (g_ref=${theory_ref['g_ref_per_cycle']:.2f}/cycle)")
    print(f"\n{'Policy':<28} {'Cost/Cycle ($)':<18} {'Failures (/100)':<18} {'Wasted Life (cyc)':<18} {'Shop Visits':<12}")
    print("-" * 96)
    for pol, m in base_summary.items():
        print(
            f"{pol:<28} "
            f"${m['cost_per_cycle_mean']:6.2f} ± {m['cost_per_cycle_std']:<7.2f} "
            f"{m['n_failures_mean']:5.1f} ± {m['n_failures_std']:<8.1f} "
            f"{m['avg_wasted_life_mean']:5.1f} ± {m['avg_wasted_life_std']:<8.1f} "
            f"{m['n_shop_visits_mean']:5.1f}"
        )

    # 2. Sensitivity sweep across cost ratios and waste costs
    print("\nRunning nested out-of-sample sensitivity sweep across ratios [2, 3, 5, 10, 15, 20, 30, 50] and waste costs...")
    sens = run_sensitivity_sweep(
        oof_by_seed,
        ratios=[2, 3, 5, 10, 15, 20, 30, 50],
        waste_costs=[0.0, 50.0, 100.0, 200.0],
        c_sched=C_SCHED,
    )

    # Find break-even ratio where Calibrated Uncertainty-Aware beats Deterministic RUL Threshold
    print("\n[Cost-Ratio Sensitivity (C_waste = $0, 5-Seed Mean Cost/Cycle $)]")
    print(f"{'Ratio':<8} {'RTF':<10} {'Fixed PM':<12} {'RUL Thr':<12} {'Theo Raw':<12} {'Theo Cal':<12} {'Unc Cal':<12} {'Oracle':<10} {'UncCal vs RUL'}")
    print("-" * 100)
    breakeven_ratio = None
    for row in sens["ratio_sweep"]:
        r = row["ratio"]
        p = row["policies"]
        diff = p["uncertainty_calibrated"]["cost_per_cycle_mean"] - p["rul_threshold"]["cost_per_cycle_mean"]
        if breakeven_ratio is None and diff < 0:
            breakeven_ratio = r
        print(
            f"{r:<8} "
            f"${p['run_to_failure']['cost_per_cycle_mean']:<9.2f} "
            f"${p['fixed_interval']['cost_per_cycle_mean']:<11.2f} "
            f"${p['rul_threshold']['cost_per_cycle_mean']:<11.2f} "
            f"${p['renewal_theoretical_raw']['cost_per_cycle_mean']:<11.2f} "
            f"${p['renewal_theoretical_cal']['cost_per_cycle_mean']:<11.2f} "
            f"${p['uncertainty_calibrated']['cost_per_cycle_mean']:<11.2f} "
            f"${p['oracle']['cost_per_cycle_mean']:<9.2f} "
            f"{diff:+.2f} $/cyc"
        )

    # 3. Extract example engine timeline
    example_engine = pick_example_engine_timeline(oof_by_seed, seed_outputs[42])
    print(f"\nSelected example engine for timeline chart: Unit {example_engine['unit_id']} (Fold {example_engine['fold']}, True Lifetime = {example_engine['lifetime']} cycles)")
    for pol, d in example_engine["decisions"].items():
        status = "FAILED" if d["failed"] else f"REPLACED at cycle {d['action_cycle']} (wasted {d['wasted_life']} cyc)"
        print(f"  - {pol:<25}: {status} | Cost=${d['cost']:,.0f}")

    output = {
        "subset": "FD001",
        "n_engines": 100,
        "mean_engine_lifetime_cycles": round(mean_lifetime, 1),
        "seeds": SEEDS,
        "std_convention": "population standard deviation (np.std, ddof=0)",
        "baseline_cost_assumptions": {
            "note": "Illustrative assumptions for academic benchmarking, not proprietary airline costs",
            "c_sched": C_SCHED,
            "c_fail": C_SCHED * BASELINE_RATIO,
            "c_waste": 0.0,
            "ratio": BASELINE_RATIO,
            "analytical_thresholds": theory_ref,
        },
        "baseline_policy_comparison": base_summary,
        "seed_42_fold_tuned_params": seed_outputs[42]["tuned_params_by_fold"],
        "sensitivity": sens,
        "breakeven_ratio_unc_cal_vs_rul": breakeven_ratio,
        "example_engine": example_engine,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    with open("results/sprint4_policy_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n✓ Saved policy simulation results to results/sprint4_policy_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
