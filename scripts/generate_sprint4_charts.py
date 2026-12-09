#!/usr/bin/env python3
"""
Sprint 4 High-Resolution Publication Chart Generator.

Reads verified JSON outputs:
  - results/sprint4_calibration_results.json
  - results/sprint4_policy_results.json

Generates 4 multi-panel figures in results/sprint4_charts/:
  1. calibration_reliability_curve.png
  2. policy_comparison_bar.png
  3. sensitivity_cost_ratio.png
  4. example_engine_timeline.png
"""

import os
import json
import numpy as np

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

NAVY = "#1B365D"
TEAL = "#0D5C75"
GREEN = "#16A34A"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
PURPLE = "#7C3AED"


def plot_calibration_reliability(cal_data: dict, out_dir: str):
    rows = cal_data["sprint3_champion_oof_calibration"]["test_coverage_table"]
    nom = [r["nominal_pct"] for r in rows]
    raw = [r["raw_coverage_pct"] for r in rows]
    conf = [r["conformal_coverage_pct"] for r in rows]
    raw_err = [[r["raw_coverage_pct"] - r["raw_ci95"][0] for r in rows],
               [r["raw_ci95"][1] - r["raw_coverage_pct"] for r in rows]]
    conf_err = [[r["conformal_coverage_pct"] - r["conformal_ci95"][0] for r in rows],
                [r["conformal_ci95"][1] - r["conformal_coverage_pct"] for r in rows]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=220)

    # Panel A: Reliability Diagram
    ax1.plot([45, 100], [45, 100], "k--", lw=1.2, alpha=0.65, label="Ideal Calibration (y = x)")
    ax1.errorbar(nom, raw, yerr=raw_err, fmt="o-", color=RED, lw=2.0, capsize=3, label="Raw MC-Dropout (Before)")
    ax1.errorbar(nom, conf, yerr=conf_err, fmt="s-", color=GREEN, lw=2.2, capsize=3, label="Split Conformal (After)")
    ax1.set_xlim(45, 100)
    ax1.set_ylim(20, 105)
    ax1.set_xlabel("Nominal Coverage Level (%)")
    ax1.set_ylabel("Empirical Coverage on FD001 Test Engines (%)")
    ax1.set_title("A. Reliability Diagram (FD001 Test Fleet, N=100, 95% Boot CI)")
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Key Levels Bar Chart (50%, 80%, 90%)
    key_lvls = [50, 80, 90]
    sub = [r for r in rows if r["nominal_pct"] in key_lvls]
    x = np.arange(len(key_lvls))
    w = 0.28
    b1 = ax2.bar(x - w, [r["raw_coverage_pct"] for r in sub], w, color=RED, alpha=0.85, label="Raw MC-Dropout")
    b2 = ax2.bar(x, [r["conformal_coverage_pct"] for r in sub], w, color=GREEN, alpha=0.9, label="Split Conformal")
    b3 = ax2.bar(x + w, key_lvls, w, color=SLATE, alpha=0.45, hatch="//", edgecolor=NAVY, label="Nominal Target")

    for bars, rows_src, key_w in [(b1, sub, "raw_width"), (b2, sub, "conformal_width")]:
        for bar, r in zip(bars, rows_src):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}%\n(w={r[key_w]:.0f})",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{k}% Nominal" for k in key_lvls])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_title("B. Coverage & Mean Interval Width Before vs. After Calibration")
    ax2.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "calibration_reliability_curve.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_path}")


def plot_policy_comparison(pol_data: dict, out_dir: str):
    base = pol_data["baseline_policy_comparison"]
    order = [
        ("run_to_failure", "Run-to-Failure", RED),
        ("fixed_interval", "Fixed Interval", AMBER),
        ("rul_threshold", "RUL Threshold", TEAL),
        ("renewal_theoretical_raw", "Renewal (Raw σ)", "#9333EA"),
        ("renewal_theoretical_cal", "Renewal (Cal σ)", "#2563EB"),
        ("uncertainty_calibrated", "Unc.-Aware (Cal σ)", GREEN),
        ("oracle", "Oracle (Bound)", SLATE),
    ]

    labels = [o[1] for o in order]
    colors_bar = [o[2] for o in order]
    cpcs = [base[o[0]]["cost_per_cycle_mean"] for o in order]
    cpc_errs = [base[o[0]]["cost_per_cycle_std"] for o in order]
    fails = [base[o[0]]["n_failures_mean"] for o in order]
    fail_errs = [base[o[0]]["n_failures_std"] for o in order]
    wastes = [base[o[0]]["avg_wasted_life_mean"] for o in order]
    waste_errs = [base[o[0]]["avg_wasted_life_std"] for o in order]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), dpi=220)
    x = np.arange(len(order))

    # Panel A: Cost per Cycle
    bars0 = axes[0].bar(x, cpcs, yerr=cpc_errs, capsize=3, color=colors_bar, alpha=0.88)
    axes[0].set_title("A. Renewal Cost per Cycle ($/cyc)")
    axes[0].set_ylabel("Cost per Operating Cycle ($)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    for b, val, err in zip(bars0, cpcs, cpc_errs):
        axes[0].text(b.get_x() + b.get_width() / 2, val + err + max(cpcs) * 0.02, f"${val:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_ylim(0, max(cpcs) * 1.18)

    # Panel B: Unplanned Failures
    bars1 = axes[1].bar(x, fails, yerr=fail_errs, capsize=3, color=colors_bar, alpha=0.88)
    axes[1].set_title("B. Unplanned Failures (per 100 Engines)")
    axes[1].set_ylabel("Failures (Count / 100)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    for b, val, err in zip(bars1, fails, fail_errs):
        axes[1].text(b.get_x() + b.get_width() / 2, val + err + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_ylim(0, 114)

    # Panel C: Wasted Life
    bars2 = axes[2].bar(x, wastes, yerr=waste_errs, capsize=3, color=colors_bar, alpha=0.88)
    axes[2].set_title("C. Average Wasted Useful Life (Cycles)")
    axes[2].set_ylabel("Wasted Cycles per Engine")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    for b, val, err in zip(bars2, wastes, waste_errs):
        axes[2].text(b.get_x() + b.get_width() / 2, val + err + max(wastes) * 0.03 + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[2].set_ylim(0, max(wastes) * 1.2 + 3)

    fig.suptitle("Out-of-Sample Policy Comparison on 100 FD001 Full Trajectories (5-Seed Mean ± Std; Illustrative 10× Cost Ratio)", fontsize=10, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "policy_comparison_bar.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_path}")


def plot_sensitivity(pol_data: dict, out_dir: str):
    sweep = pol_data["sensitivity"]["ratio_sweep"]
    ratios = [r["ratio"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=220)

    series = [
        ("fixed_interval", "Fixed Interval PM", AMBER, "o--"),
        ("rul_threshold", "RUL Threshold", TEAL, "s-"),
        ("renewal_theoretical_raw", "Renewal Theory (Raw σ)", PURPLE, "^:"),
        ("renewal_theoretical_cal", "Renewal Theory (Cal σ)", "#2563EB", "d-."),
        ("uncertainty_calibrated", "Uncertainty-Aware (Cal σ)", GREEN, "D-"),
        ("oracle", "Oracle (Lower Bound)", SLATE, "k:"),
    ]
    for key, lbl, col, fmt in series:
        ys = [r["policies"][key]["cost_per_cycle_mean"] for r in sweep]
        es = [r["policies"][key]["cost_per_cycle_std"] for r in sweep]
        if fmt == "k:":
            ax1.plot(ratios, ys, "k:", lw=1.6, label=lbl)
        else:
            ax1.errorbar(ratios, ys, yerr=es, fmt=fmt, color=col, lw=1.9, capsize=2.5, markersize=5, label=lbl)

    be = pol_data.get("breakeven_ratio_unc_cal_vs_rul")
    if be is not None:
        ax1.axvline(be, color=GREEN, linestyle="--", alpha=0.55, lw=1.2)
        ax1.text(be + 0.8, ax1.get_ylim()[1] * 0.88, f"Break-even\nR = {be}×", color=GREEN, fontsize=8, fontweight="bold")

    ax1.set_xlabel("Failure-to-Planned Cost Ratio (C_fail / C_sched)")
    ax1.set_ylabel("Renewal Cost per Operating Cycle ($/cyc)")
    ax1.set_title(r"A. Cost-Ratio Sensitivity ($C_{\mathrm{sched}} = \$10\mathrm{k}$, $C_{\mathrm{waste}} = \$0$)")
    ax1.legend(loc="upper left", fontsize=7.5)

    # Panel B: Waste-cost sensitivity at Ratio = 10x and Ratio = 20x
    wg = pol_data["sensitivity"]["waste_grid"]
    waste_vals = sorted(list({r["c_waste"] for r in wg}))
    for ratio_sel, ls, alpha_v in [(10, "-", 0.95), (20, "--", 0.78)]:
        sub_r = [r for r in wg if r["ratio"] == ratio_sel]
        sub_r.sort(key=lambda x: x["c_waste"])
        ws = [r["c_waste"] for r in sub_r]
        y_rul = [r["policies"]["rul_threshold"]["cost_per_cycle_mean"] for r in sub_r]
        y_cal = [r["policies"]["uncertainty_calibrated"]["cost_per_cycle_mean"] for r in sub_r]
        ax2.plot(ws, y_rul, linestyle=ls, marker="s", color=TEAL, alpha=alpha_v, lw=1.8, label=f"RUL Threshold ({ratio_sel}×)")
        ax2.plot(ws, y_cal, linestyle=ls, marker="D", color=GREEN, alpha=alpha_v, lw=2.0, label=f"Unc.-Aware Cal σ ({ratio_sel}×)")

    ax2.set_xlabel("Explicit Wasted-Life Penalty C_waste ($/unused cycle)")
    ax2.set_ylabel("Renewal Cost per Operating Cycle ($/cyc)")
    ax2.set_title("B. Wasted-Life Cost Sensitivity (10× & 20× Ratios)")
    ax2.legend(loc="upper left", fontsize=7.8)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "sensitivity_cost_ratio.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_path}")


def plot_cost_vs_tau(pol_data: dict, out_dir: str):
    """
    Diagnostic figure explaining the ~66-80x gap between closed-form tau_renewal*=0.0054
    and validation-tuned tau* (~0.355 mean, 0.45 in Fold 0), and why tuned raw vs.
    tuned calibrated sigma achieve nearly identical decision cost.
    """
    curve = pol_data["cost_vs_tau_curve"]
    taus = np.array([r["tau"] for r in curve])
    raw_c = np.array([r["raw_cpc_mean"] for r in curve])
    raw_s = np.array([r["raw_cpc_std"] for r in curve])
    cal_c = np.array([r["cal_cpc_mean"] for r in curve])
    cal_s = np.array([r["cal_cpc_std"] for r in curve])
    cal_w = np.array([r["cal_waste_mean"] for r in curve])
    cal_f = np.array([r["cal_failures_mean"] for r in curve])
    oracle_c = pol_data["baseline_policy_comparison"]["oracle"]["cost_per_cycle_mean"]
    tau_tuned_mean = pol_data["tuned_tau_summary"]["cal_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0), dpi=220)

    # Panel A: Renewal Cost vs tau (log-x)
    ax1.plot(taus, raw_c, "o--", color=PURPLE, lw=2.0, markersize=4.5, label="Raw Uncalibrated σ")
    ax1.fill_between(taus, raw_c - raw_s, raw_c + raw_s, color=PURPLE, alpha=0.12)
    ax1.plot(taus, cal_c, "s-", color=GREEN, lw=2.2, markersize=5, label="Conformal-Calibrated σ")
    ax1.fill_between(taus, cal_c - cal_s, cal_c + cal_s, color=GREEN, alpha=0.14)
    ax1.axhline(oracle_c, color=SLATE, linestyle=":", lw=1.5, label=f"Oracle Bound (${oracle_c:.2f})")

    # Key vertical markers
    ax1.axvline(0.0054, color="#2563EB", linestyle="-.", lw=1.6, label=r"Closed-form $\tau^*_{\mathrm{renewal}} = 0.0054$")
    ax1.axvline(0.10, color=AMBER, linestyle="--", lw=1.5, label=r"Myopic $\tau_{\mathrm{myopic}} = 0.10$")
    ax1.axvline(tau_tuned_mean, color=RED, linestyle="-", lw=1.6, label=f"Val-tuned mean τ* = {tau_tuned_mean:.2f}")

    ax1.set_xscale("log")
    ax1.set_xlim(0.0009, 0.55)
    ax1.set_ylim(48, 96)
    ax1.set_xlabel("Decision Risk Threshold τ on Cumulative P(RUL ≤ 10) [Log Scale]")
    ax1.set_ylabel("Renewal Cost per Operating Cycle ($/cyc)")
    ax1.set_title("A. Renewal Cost vs. Threshold τ (Raw vs. Calibrated σ, 10× Ratio)")
    ax1.legend(loc="upper right", fontsize=7.0, ncol=1)

    # Panel B: Waste vs Failures trade-off for Calibrated σ
    l1 = ax2.plot(taus, cal_w, "s-", color=TEAL, lw=2.0, markersize=4.8, label="Avg Wasted Life (cycles, left)")
    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(taus, cal_f, "D--", color=RED, lw=2.0, markersize=4.8, label="Unplanned Failures / 100 (right)")
    ax2_r.grid(False)

    ax2.axvline(0.0054, color="#2563EB", linestyle="-.", lw=1.5)
    ax2.axvline(0.10, color=AMBER, linestyle="--", lw=1.4)
    ax2.axvline(tau_tuned_mean, color=RED, linestyle="-", lw=1.5)
    ax2.text(0.0058, 80, "τ=0.0054\n(54c waste,\n0 fail)", fontsize=7.2, color="#2563EB", fontweight="bold")
    ax2.text(tau_tuned_mean * 0.48, 65, f"Val-tuned\nτ≈{tau_tuned_mean:.2f}", fontsize=7.2, color=RED, fontweight="bold", ha="right")

    ax2.set_xscale("log")
    ax2.set_xlim(0.0009, 0.55)
    ax2.set_ylim(15, 95)
    ax2_r.set_ylim(-0.08, 1.55)
    ax2.set_xlabel("Decision Risk Threshold τ on Cumulative P(RUL ≤ 10) [Log Scale]")
    ax2.set_ylabel("Average Wasted Life (Cycles)", color=TEAL)
    ax2_r.set_ylabel("Unplanned Failures per 100 Engines", color=RED)
    ax2.set_title("B. Calibrated σ Trade-Off: Early Waste vs. Late Failures")
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=7.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "cost_vs_tau_diagnostic.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_path}")


def _plot_single_engine_col(ax_top, ax_bot, ex: dict, panel_tag: str):
    cyc = np.array(ex["cycles"])
    y_cap = np.array(ex["true_rul_capped"])
    mu = np.array(ex["mu"])
    raw_lo, raw_hi = np.array(ex["ci90_raw_lo"]), np.array(ex["ci90_raw_hi"])
    cal_lo, cal_hi = np.array(ex["ci90_cal_lo"]), np.array(ex["ci90_cal_hi"])
    p_fail = np.array(ex["p_fail_cal"])
    L = ex["lifetime"]
    decs = ex["decisions"]
    fp = ex["fold_tuned_params"]

    ax_top.fill_between(cyc, cal_lo, cal_hi, color=GREEN, alpha=0.18, label="Calibrated 90% Band")
    ax_top.fill_between(cyc, raw_lo, raw_hi, color=RED, alpha=0.22, label="Raw 90% Band")
    ax_top.plot(cyc, y_cap, "k-", lw=1.9, label="True Capped RUL")
    ax_top.plot(cyc, mu, color=NAVY, lw=1.6, label="LSTM Mean (μ)")

    markers = [
        ("fixed_interval", "Fixed PM", AMBER, ":"),
        ("rul_threshold", "RUL Thr.", TEAL, "--"),
        ("uncertainty_calibrated", "Unc.-Aware (Cal)", GREEN, "-."),
    ]
    for pol, lbl, col, ls in markers:
        d = decs[pol]
        t_act = d["action_cycle"]
        tag = f"{lbl}: {'FAILED' if d['failed'] else f't={t_act}'}"
        ax_top.axvline(t_act, color=col, linestyle=ls, lw=1.7, label=tag)

    ax_top.axvline(L, color=RED, linestyle="-", lw=1.9, alpha=0.85, label=f"Failure @ t={L}")
    ax_top.set_ylabel("Remaining Useful Life (Cycles)")
    ax_top.set_ylim(-3, 132)
    ax_top.set_title(panel_tag, fontsize=9.0, fontweight="bold")
    ax_top.legend(loc="lower left", fontsize=6.6, ncol=2)

    ax_bot.plot(cyc, p_fail, color=GREEN, lw=1.9, label=f"Calibrated P(RUL ≤ {fp['h_unc_cal']:.0f})")
    ax_bot.axhline(fp["tau_unc_cal"], color=RED, linestyle="--", lw=1.3, label=f"Tuned τ = {fp['tau_unc_cal']:.2f}")
    ax_bot.axhline(0.0054, color="#2563EB", linestyle=":", lw=1.2, label="Renewal τ = 0.0054")
    d_cal = decs["uncertainty_calibrated"]
    ax_bot.axvline(d_cal["action_cycle"], color=GREEN if not d_cal["failed"] else RED, linestyle="-.", lw=1.6)
    ax_bot.set_xlabel("Operating Flight Cycle (t)")
    ax_bot.set_ylabel("Failure Risk P(RUL ≤ h)")
    ax_bot.set_ylim(-0.05, 1.08)
    ax_bot.legend(loc="upper left", fontsize=6.8)


def plot_example_timeline(pol_data: dict, out_dir: str):
    ex_good = pol_data["example_engine"]
    ex_hard = pol_data["hard_example_engine"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 5.2), dpi=220, sharex="col", gridspec_kw={"height_ratios": [2.2, 1.1]})
    _plot_single_engine_col(
        axes[0, 0], axes[1, 0], ex_good,
        f"A. Success Case: FD001 Unit {ex_good['unit_id']} (Seed 42, Fold {ex_good['fold']}, L={ex_good['lifetime']})\nRUL Thr. Failed; Calibrated Unc.-Aware Replaced @ t={ex_good['decisions']['uncertainty_calibrated']['action_cycle']}"
    )
    _plot_single_engine_col(
        axes[0, 1], axes[1, 1], ex_hard,
        f"B. Hard Failure Case: FD001 Unit {ex_hard['unit_id']} (Seed {ex_hard['seed']}, Fold {ex_hard['fold']}, L={ex_hard['lifetime']})\nBoth RUL Thr. & Tuned Unc.-Aware Missed 10-Cycle Lead Time"
    )

    plt.tight_layout()
    out_path = os.path.join(out_dir, "example_engine_timeline.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_path}")


def main():
    out_dir = "results/sprint4_charts"
    os.makedirs(out_dir, exist_ok=True)
    with open("results/sprint4_calibration_results.json") as f:
        cal_data = json.load(f)
    with open("results/sprint4_policy_results.json") as f:
        pol_data = json.load(f)

    plot_calibration_reliability(cal_data, out_dir)
    plot_policy_comparison(pol_data, out_dir)
    plot_cost_vs_tau(pol_data, out_dir)
    plot_sensitivity(pol_data, out_dir)
    plot_example_timeline(pol_data, out_dir)
    print("✓ All Sprint 4 publication charts generated.")


if __name__ == "__main__":
    main()
