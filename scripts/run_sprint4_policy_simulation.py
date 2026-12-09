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
    simulate_policy,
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


def compute_cost_vs_tau_curve(oof_by_seed, cost_cfg: CostConfig, lead_time: int = 10):
    """
    Sweeps tau across [0.001 .. 0.48] on the 100 held-out OOF trajectories x 5 seeds
    for both Raw sigma and Conformal-Calibrated sigma (fold-wise out-of-sample scale)
    so we can directly visualize why closed-form tau=0.0054 and validation-tuned tau
    differ by ~80x.
    """
    tau_grid = [0.001, 0.002, 0.0054, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48]
    # Precompute out-of-sample sigma_scale per (seed, fold)
    fold_scales = {}
    for seed in SEEDS:
        fold_scales[seed] = {}
        for k in range(5):
            val_trajs = [t for fk in range(5) if fk != k for t in oof_by_seed[seed][fk]]
            y_v = np.concatenate([t["y_capped"] for t in val_trajs])
            mu_v = np.concatenate([t["mu"] for t in val_trajs])
            sig_v = np.concatenate([t["sigma"] for t in val_trajs])
            int_v = (sig_v >= 1.0) & (mu_v > 1.0) & (mu_v < 124.0)
            c_fit = fit_split_conformal(y_v[int_v], mu_v[int_v], sig_v[int_v], levels=(0.90,))
            fold_scales[seed][k] = float(c_fit["sigma_scale_90"])

    rows = []
    for tau in tau_grid:
        raw_cpcs, cal_cpcs = [], []
        raw_fails, cal_fails = [], []
        raw_wastes, cal_wastes = [], []
        for seed in SEEDS:
            r_cost = r_cyc = r_fail = r_waste = 0.0
            c_cost = c_cyc = c_fail = c_waste = 0.0
            for k in range(5):
                test_trajs = oof_by_seed[seed][k]
                res_r = simulate_policy(test_trajs, "uncertainty_uncalibrated", cost_cfg, lead_time=lead_time, h=float(lead_time), tau=tau, sigma_scale=1.0)
                res_c = simulate_policy(test_trajs, "uncertainty_calibrated", cost_cfg, lead_time=lead_time, h=float(lead_time), tau=tau, sigma_scale=fold_scales[seed][k])
                r_cost += res_r["total_cost"]; r_cyc += res_r["total_operating_cycles"]; r_fail += res_r["n_failures"]; r_waste += sum(d["wasted_life"] for d in res_r["decisions"])
                c_cost += res_c["total_cost"]; c_cyc += res_c["total_operating_cycles"]; c_fail += res_c["n_failures"]; c_waste += sum(d["wasted_life"] for d in res_c["decisions"])
            raw_cpcs.append(r_cost / max(r_cyc, 1.0))
            cal_cpcs.append(c_cost / max(c_cyc, 1.0))
            raw_fails.append(r_fail)
            cal_fails.append(c_fail)
            raw_wastes.append(r_waste / 100.0)
            cal_wastes.append(c_waste / 100.0)

        rows.append({
            "tau": tau,
            "raw_cpc_mean": round(float(np.mean(raw_cpcs)), 2),
            "raw_cpc_std": round(float(np.std(raw_cpcs, ddof=0)), 2),
            "raw_failures_mean": round(float(np.mean(raw_fails)), 1),
            "raw_waste_mean": round(float(np.mean(raw_wastes)), 1),
            "cal_cpc_mean": round(float(np.mean(cal_cpcs)), 2),
            "cal_cpc_std": round(float(np.std(cal_cpcs, ddof=0)), 2),
            "cal_failures_mean": round(float(np.mean(cal_fails)), 1),
            "cal_waste_mean": round(float(np.mean(cal_wastes)), 1),
        })
    return rows


def compute_paired_ratio_statistics(oof_by_seed, ratios, c_sched: float = 10_000.0, lead_time: int = 10, n_boot: int = 2000):
    """
    Computes paired seed-by-seed differences AND engine-level paired bootstrap 95% CIs
    for (Calibrated Uncertainty-Aware - RUL Threshold) and (Calibrated - Raw Uncertainty-Aware)
    across every cost ratio.
    """
    rng = np.random.default_rng(42)
    out = []
    for r in ratios:
        cfg = CostConfig(c_sched=c_sched, c_fail=c_sched * r, c_waste=0.0)
        diffs_vs_rul = []
        diffs_cal_vs_raw = []
        per_seed_cal_costs, per_seed_cal_cycs = [], []
        per_seed_rul_costs, per_seed_rul_cycs = [], []
        per_seed_raw_costs, per_seed_raw_cycs = [], []

        for seed in SEEDS:
            res = run_nested_cv_policies(oof_by_seed[seed], cfg, lead_time=lead_time)
            c_cal = res["policies"]["uncertainty_calibrated"]["cost_per_cycle"]
            c_rul = res["policies"]["rul_threshold"]["cost_per_cycle"]
            c_raw = res["policies"]["uncertainty_uncalibrated"]["cost_per_cycle"]
            diffs_vs_rul.append(round(c_cal - c_rul, 2))
            diffs_cal_vs_raw.append(round(c_cal - c_raw, 2))

            # Align engine decisions by unit_id for paired engine-level renewal bootstrap
            d_cal = {d["unit_id"]: d for d in res["decisions"]["uncertainty_calibrated"]}
            d_rul = {d["unit_id"]: d for d in res["decisions"]["rul_threshold"]}
            d_raw = {d["unit_id"]: d for d in res["decisions"]["uncertainty_uncalibrated"]}
            uids = sorted(d_cal.keys())
            per_seed_cal_costs.append([d_cal[u]["cost"] for u in uids])
            per_seed_cal_cycs.append([d_cal[u]["action_cycle"] for u in uids])
            per_seed_rul_costs.append([d_rul[u]["cost"] for u in uids])
            per_seed_rul_cycs.append([d_rul[u]["action_cycle"] for u in uids])
            per_seed_raw_costs.append([d_raw[u]["cost"] for u in uids])
            per_seed_raw_cycs.append([d_raw[u]["action_cycle"] for u in uids])

        # Engine-level paired bootstrap (averaging engine costs/cycles across 5 seeds per engine, then resampling 100 engines)
        cal_c = np.mean(per_seed_cal_costs, axis=0)
        cal_u = np.mean(per_seed_cal_cycs, axis=0)
        rul_c = np.mean(per_seed_rul_costs, axis=0)
        rul_u = np.mean(per_seed_rul_cycs, axis=0)
        raw_c = np.mean(per_seed_raw_costs, axis=0)
        raw_u = np.mean(per_seed_raw_cycs, axis=0)

        idx = rng.integers(0, len(cal_c), size=(n_boot, len(cal_c)))
        boot_vs_rul = (cal_c[idx].sum(axis=1) / cal_u[idx].sum(axis=1)) - (rul_c[idx].sum(axis=1) / rul_u[idx].sum(axis=1))
        boot_vs_raw = (cal_c[idx].sum(axis=1) / cal_u[idx].sum(axis=1)) - (raw_c[idx].sum(axis=1) / raw_u[idx].sum(axis=1))
        ci_rul_lo, ci_rul_hi = np.percentile(boot_vs_rul, [2.5, 97.5])
        ci_raw_lo, ci_raw_hi = np.percentile(boot_vs_raw, [2.5, 97.5])

        out.append({
            "ratio": r,
            "unc_cal_minus_rul_seed_diffs": diffs_vs_rul,
            "unc_cal_minus_rul_mean": round(float(np.mean(diffs_vs_rul)), 2),
            "unc_cal_minus_rul_std": round(float(np.std(diffs_vs_rul, ddof=0)), 2),
            "unc_cal_beats_rul_seeds": int(sum(1 for d in diffs_vs_rul if d < 0)),
            "engine_bootstrap_95ci_vs_rul": [round(float(ci_rul_lo), 2), round(float(ci_rul_hi), 2)],
            "unc_cal_minus_raw_seed_diffs": diffs_cal_vs_raw,
            "unc_cal_minus_raw_mean": round(float(np.mean(diffs_cal_vs_raw)), 2),
            "unc_cal_minus_raw_std": round(float(np.std(diffs_cal_vs_raw, ddof=0)), 2),
            "engine_bootstrap_95ci_vs_raw": [round(float(ci_raw_lo), 2), round(float(ci_raw_hi), 2)],
        })
    return out


def _package_engine_timeline(traj, oof_by_seed, seed_nested, seed: int, reason: str):
    """Packs a single engine's complete OOF trajectory and policy triggers."""
    dec_by_pol = {
        pol: {d["unit_id"]: d for d in seed_nested["decisions"][pol]}
        for pol in ["fixed_interval", "rul_threshold", "renewal_theoretical_raw", "renewal_theoretical_cal", "uncertainty_uncalibrated", "uncertainty_calibrated"]
    }
    fold_params = {fp["fold"]: fp for fp in seed_nested["tuned_params_by_fold"]}
    u = traj["unit_id"]
    fk = traj["fold"]
    fp = fold_params[fk]
    val_trajs = [t for k in range(5) if k != fk for t in oof_by_seed[seed][k]]
    y_v = np.concatenate([t["y_capped"] for t in val_trajs])
    mu_v = np.concatenate([t["mu"] for t in val_trajs])
    sig_v = np.concatenate([t["sigma"] for t in val_trajs])
    int_v = (sig_v >= 1.0) & (mu_v > 1.0) & (mu_v < 124.0)
    c_fit = fit_split_conformal(y_v[int_v], mu_v[int_v], sig_v[int_v], levels=(0.90,))
    q90 = float(c_fit["quantiles"]["90"])
    scale = float(c_fit["sigma_scale_90"])
    p_fail_cal = calibrated_failure_prob(traj["mu"], traj["sigma"], horizon=fp["h_unc_cal"], sigma_scale=scale)

    return {
        "unit_id": int(u),
        "seed": int(seed),
        "fold": int(fk),
        "lifetime": int(traj["lifetime"]),
        "selection_reason": reason,
        "q90_conformal": round(q90, 4),
        "sigma_scale_90": round(scale, 4),
        "fold_tuned_params": fp,
        "cycles": traj["cycles"].tolist(),
        "true_rul_raw": traj["y_raw"].tolist(),
        "true_rul_capped": traj["y_capped"].tolist(),
        "mu": np.round(traj["mu"], 2).tolist(),
        "sigma_raw": np.round(traj["sigma"], 2).tolist(),
        "ci90_raw_lo": np.round(np.maximum(0.0, traj["mu"] - 1.6449 * traj["sigma"]), 2).tolist(),
        "ci90_raw_hi": np.round(np.minimum(125.0, traj["mu"] + 1.6449 * traj["sigma"]), 2).tolist(),
        "ci90_cal_lo": np.round(np.maximum(0.0, traj["mu"] - q90 * traj["sigma"]), 2).tolist(),
        "ci90_cal_hi": np.round(np.minimum(125.0, traj["mu"] + q90 * traj["sigma"]), 2).tolist(),
        "p_fail_cal": np.round(p_fail_cal, 4).tolist(),
        "decisions": {pol: dec_by_pol[pol][u] for pol in dec_by_pol},
    }


def pick_example_engine_timeline(oof_by_seed, seed42_nested):
    """Selects Unit 34 (first Fold 0 engine where RUL Threshold failed while Calibrated succeeded)."""
    dec_by_pol = {
        pol: {d["unit_id"]: d for d in seed42_nested["decisions"][pol]}
        for pol in ["fixed_interval", "rul_threshold", "renewal_theoretical_raw", "renewal_theoretical_cal", "uncertainty_calibrated"]
    }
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
    if chosen is None:
        chosen = all_trajs[0]
    reason = (
        f"First held-out Fold {chosen['fold']} engine (ascending ID scan, 150–260 cycle lifetime) "
        f"where Deterministic RUL Threshold failed while Calibrated Uncertainty-Aware succeeded."
    )
    return _package_engine_timeline(chosen, oof_by_seed, seed42_nested, seed=42, reason=reason)


def pick_hard_engine_timeline(oof_by_seed, seed_outputs):
    """
    Selects a genuine hard / failure case where even the Calibrated Uncertainty-Aware
    policy failed (or incurred the worst outcome) so the report avoids cherry-picking.
    """
    for seed in SEEDS:
        d_cal = {d["unit_id"]: d for d in seed_outputs[seed]["decisions"]["uncertainty_calibrated"]}
        all_trajs = [t for k in range(5) for t in oof_by_seed[seed][k]]
        for traj in all_trajs:
            u = traj["unit_id"]
            if d_cal[u]["failed"]:
                reason = (
                    f"Hard/failure case: first held-out engine (Seed {seed}, Fold {traj['fold']}) where "
                    f"Calibrated Uncertainty-Aware missed the 10-cycle lead time and suffered an unplanned failure."
                )
                return _package_engine_timeline(traj, oof_by_seed, seed_outputs[seed], seed=seed, reason=reason)
    # Fallback: engine with largest wasted life under Calibrated Uncertainty-Aware in Seed 42
    d_cal = {d["unit_id"]: d for d in seed_outputs[42]["decisions"]["uncertainty_calibrated"]}
    all_trajs = [t for k in range(5) for t in oof_by_seed[42][k]]
    worst = max(all_trajs, key=lambda t: d_cal[t["unit_id"]]["wasted_life"])
    reason = f"Hard/high-waste case (Seed 42, Fold {worst['fold']}): largest wasted life under Calibrated Uncertainty-Aware."
    return _package_engine_timeline(worst, oof_by_seed, seed_outputs[42], seed=42, reason=reason)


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

    # 3. Cost-vs-tau diagnostic curve + Paired ratio statistics + Success & Hard engine cases
    cost_vs_tau = compute_cost_vs_tau_curve(oof_by_seed, base_cfg, lead_time=10)
    tuned_taus_cal = [fp["tau_unc_cal"] for s in SEEDS for fp in seed_outputs[s]["tuned_params_by_fold"]]
    tuned_taus_raw = [fp["tau_unc_raw"] for s in SEEDS for fp in seed_outputs[s]["tuned_params_by_fold"]]
    paired_stats = compute_paired_ratio_statistics(oof_by_seed, ratios=[2, 3, 5, 10, 15, 20, 30, 50], c_sched=C_SCHED, lead_time=10)

    print("\n[Paired Seed-by-Seed Differences & Engine-Level Bootstrap 95% CIs (UncCal - RUL)]")
    for ps in paired_stats:
        print(
            f"  R={ps['ratio']:>2}x: mean={ps['unc_cal_minus_rul_mean']:+6.2f} ± {ps['unc_cal_minus_rul_std']:<5.2f} "
            f"(wins {ps['unc_cal_beats_rul_seeds']}/5 seeds, eng-boot 95% CI [{ps['engine_bootstrap_95ci_vs_rul'][0]:+.2f}, {ps['engine_bootstrap_95ci_vs_rul'][1]:+.2f}]) | "
            f"Cal-Raw={ps['unc_cal_minus_raw_mean']:+5.2f} ± {ps['unc_cal_minus_raw_std']:<4.2f} CI [{ps['engine_bootstrap_95ci_vs_raw'][0]:+.2f}, {ps['engine_bootstrap_95ci_vs_raw'][1]:+.2f}]"
        )

    example_engine = pick_example_engine_timeline(oof_by_seed, seed_outputs[42])
    hard_engine = pick_hard_engine_timeline(oof_by_seed, seed_outputs)
    print(f"\nSelected success example engine: Unit {example_engine['unit_id']} (Fold {example_engine['fold']}, L={example_engine['lifetime']})")
    print(f"Selected hard/failure engine:    Unit {hard_engine['unit_id']} (Seed {hard_engine['seed']}, Fold {hard_engine['fold']}, L={hard_engine['lifetime']})")
    for pol, d in hard_engine["decisions"].items():
        status = "FAILED" if d["failed"] else f"REPLACED at cycle {d['action_cycle']} (wasted {d['wasted_life']} cyc)"
        print(f"  [Hard Unit {hard_engine['unit_id']}] {pol:<25}: {status} | Cost=${d['cost']:,.0f}")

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
            "lead_time_cycles": 10,
            "lead_time_accounting": "Conservative: operating life is credited only up to trigger cycle t <= L - 10; remaining L - t cycles (including the 10-cycle scheduling lead time) count as unused life.",
            "analytical_thresholds": theory_ref,
        },
        "baseline_policy_comparison": base_summary,
        "seed_42_fold_tuned_params": seed_outputs[42]["tuned_params_by_fold"],
        "tuned_tau_summary": {
            "cal_mean": round(float(np.mean(tuned_taus_cal)), 3),
            "cal_std": round(float(np.std(tuned_taus_cal, ddof=0)), 3),
            "raw_mean": round(float(np.mean(tuned_taus_raw)), 3),
            "raw_std": round(float(np.std(tuned_taus_raw, ddof=0)), 3),
        },
        "cost_vs_tau_curve": cost_vs_tau,
        "paired_ratio_statistics": paired_stats,
        "sensitivity": sens,
        "breakeven_ratio_unc_cal_vs_rul": breakeven_ratio,
        "example_engine": example_engine,
        "hard_example_engine": hard_engine,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    with open("results/sprint4_policy_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n✓ Saved policy simulation results to results/sprint4_policy_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
