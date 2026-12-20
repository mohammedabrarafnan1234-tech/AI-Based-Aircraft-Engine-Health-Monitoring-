# Progress Report 4: Calibrated Uncertainty & Cost-Aware Maintenance Decision Support

**Project Title:** AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation  
**University:** University of Europe for Applied Sciences — M.Sc. Data Science Capstone  
**Student:** Mohammed Abrar (Matriculation No. 97193111)  
**Supervisor:** Dr. Humera Noor  
**Sprint Period:** Sprint 4 (7 December – 21 December 2026)  
**Standard Deviation Convention:** Population standard deviation (`np.std(..., ddof=0)`) used consistently across all tables and narrative.

---

## Executive Summary

Sprint 4 calibrates the champion default `W = 30` Stacked LSTM's epistemic uncertainty and evaluates renewal-cost maintenance policies on NASA C-MAPSS FD001 across 5 fixed seeds (`[42, 123, 456, 789, 2026]`). Split conformal calibration fitted strictly on interior non-clipped out-of-fold (OOF) windows lifts nested OOF 90% coverage from **48.2% to 89.8%**. On the truncated single-window FD001 test fleet ($N=100$), the **separate 3-way split (64/16/20)** is better calibrated at **94.0%** (95% CI `[89–98%]`, including 90%; and **86.0%** `[79–92%]` at 80%) than OOF-fit conformal at **96.0%** (`[91–99%]`, sitting slightly above 90%, and **91.0%** `[85–96%]` at 80%), with mean interval widths **about doubling** (`22.4 → 43.0` [1.92×] and `21.7 → 46.7` [2.15×] cycles). Replaying all 100 full OOF run-to-failure trajectories under an illustrative 10× cost model (\$10k planned vs. \$100k failure, conservative 10-cycle lead time), validation-tuned uncertainty-aware replacement reaches **\$56.86 ± \$3.21/cycle** (calibrated $\sigma$) vs. **\$57.29 ± \$2.70/cycle** (raw $\sigma$) — a paired difference of only `-\$0.43 ± \$2.24/cycle` (engine-level bootstrap 95% CI `[-\$2.44, +\$0.59]`, straddling zero). **Plainly stated, calibration did not improve decision cost once $\tau$ is tuned** (and under the untuned closed-form rule $\tau_{\text{renewal}}^* = 0.0054$, calibration increased cost from \$57.35 to \$65.85/cycle). The **18.1% saving** over Deterministic RUL Threshold (\$69.41 ± \$18.56/cycle) comes from incorporating predictive uncertainty $\sigma$ at all, not from calibrating it — though calibration remains essential for trustworthy intervals and probabilities when $\tau$ cannot be empirically tuned. Uncertainty-aware replacement achieves lower mean cost at every tested ratio (2×–50×, 4/5 seeds), with clearer economic separation from about **5× onward**.

---

## 1. Status Update Against Project Plan

| ID | Planned Sprint 4 Task | Status | Verified Outcomes & Evidence |
| :--- | :--- | :---: | :--- |
| **4.1** | Out-of-fold predictions & split conformal calibration of $\sigma$ | **Done** | Trained 25 default `W = 30` LSTMs (5 folds × 5 seeds, 50-pass MC Dropout). Fitted split conformal quantiles strictly on interior non-clipped windows (`1 < μ < 124`, `σ ≥ 1.0`). Nested OOF 90% coverage: `48.2% → 89.8%`; on FD001 test, 3-way split is better calibrated (`94.0% [89–98]` at 90%, `86.0% [79–92]` at 80%) than OOF-fit (`96.0% [91–99]` at 90%, `91.0% [85–96]` at 80%). |
| **4.2** | Renewal-cost model, lead-time accounting & decision rule | **Done** | Formulated long-run renewal cost per cycle ($\sum C_i / \sum U_i$) with conservative 10-cycle lead-time accounting. Derived single-step marginal renewal threshold $\tau_{\text{renewal}}^* = 0.0054$ vs. myopic `0.100`, and diagnosed the ~66–83× gap vs. tuned cumulative-risk $\tau^*$ (`0.355` mean / `0.45` Fold 0) via `results/sprint4_charts/cost_vs_tau_diagnostic.png`. |
| **4.3** | Full run-to-failure policy simulation (5 seeds) | **Done** | Replayed all 100 full OOF trajectories with all thresholds (`T, h, τ`) tuned on validation folds only. At 10×: Calibrated Unc.-Aware `\$56.86 ± \$3.21` vs. Raw Unc.-Aware `\$57.29 ± \$2.70` (calibration did not reduce cost once $\tau$ is tuned), both outperforming RUL Threshold (`\$69.41 ± \$18.56`) and Fixed PM (`\$91.27`); Oracle `\$50.94`. |
| **4.4** | Cost-ratio & wasted-life sensitivity + paired CIs | **Done** | Swept $R \in \{2, 3, 5, 10, 15, 20, 30, 50\}$ and $C_{\text{waste}} \in \{\$0, \$50, \$100, \$200\}$/cyc with paired 5-seed diffs and engine-level paired bootstrap 95% CIs. Lower mean cost at every ratio (4/5 seeds); clearer separation from ~5× onward (`-\$5.17/cyc`, CI `[-7.98, -2.51]`). |
| **4.5** | Report 4, charts, API prototype & CI evidence | **Done** | Compiled `reports/Progress_Report_4.pdf` (5 figures), packaged `models/champion_lstm_w30/` (`MODEL_CARD.md`), built FastAPI `/health` & `/predict` (`3.97 ms` mean / `4.52 ms` p95 across 30 in-process `TestClient` requests after 3 warmups on Apple M4 CPU, excl. TCP overhead; model-only `2.55 ms`; `results/api_latency_benchmark.json`), `Dockerfile`, verbatim `pytest -q` (`results/pytest_sprint4_output.txt`: `7 passed`), and verifiable [GitHub Actions CI](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-/actions/workflows/ci.yml). LinkedIn post: kept outside PDF (link to be added upon publication). |

---

## 2. Out-of-Fold Uncertainty Calibration (Task 4.1)

- **Interior-Window Scope:** Clipping MC Dropout passes to `[0, 125]` drives $\sigma \to 0$ near RUL = 0/125 on ~10% of OOF cycles. We applied a 1-cycle floor ($\sigma \ge 1.0$) and fitted split conformal quantiles $q_{1-\alpha}$ strictly on **interior non-clipped windows (`1 < μ < 124`, `σ ≥ 1.0`)**. Accordingly, the finite-sample conformal coverage guarantee holds for interior predictions and does **not** apply to predictions near the clipped `0` or `125` boundaries.
- **Test Calibration & Why the 3-Way Split Is Better Calibrated:** On nested interior OOF CV (5 seeds), empirical coverage matches nominal targets tightly: `14.9% → 50.6%` (50%), `36.4% → 79.8%` (80%), and `48.2% → 89.8%` (90%). On the FD001 test fleet ($N=100$), mean interval widths **about double** (`21.7 → 46.7` cycles [2.15×] for OOF fit; `22.4 → 43.0` cycles [1.92×] for the 3-way split), and the two protocols separate clearly:
  - **Separate 3-way split (better calibrated on test):** 95% bootstrap CIs include the nominal target at 90% (**94.0% `[89–98%]`**), 80% (**86.0% `[79–92%]`**), and 50% (**52.0% `[42–62%]`**).
  - **OOF-fit conformal (over-covers on test):** Sits slightly above 90% at the 90% level (**96.0% `[91–99%]`**) and clearly over-covers at 80% (**91.0% `[85–96%]`**) and 50% (**64.0% `[55–74%]`**), because OOF calibration pools **all cycles of full trajectories** (raw 90% coverage `48.2%`), whereas C-MAPSS test evaluates **one truncated window per engine** (raw 90% coverage `63.0%–67.0%`).

| Nominal Target | Sprint 3 Raw (Width) | Sprint 3 + OOF Conformal (Width) | 3-Way Split Raw (Width) | 3-Way + Separate Cal (Width) |
| :---: | :---: | :---: | :---: | :---: |
| **50%** | 37.0% [28–47] (w=9.4) | **64.0%** [55–74] (w=22.6) | 28.0% [20–37] (w=9.6) | **52.0%** [42–62] (w=18.3) |
| **80%** | 58.0% [48–68] (w=17.4) | **91.0%** [85–96] (w=37.4) | 51.0% [41–61] (w=17.8) | **86.0%** [79–92] (w=33.2) |
| **90%** | 63.0% [53–73] (w=21.7) | **96.0%** [91–99] (w=46.7) | 67.0% [58–77] (w=22.4) | **94.0%** [89–98] (w=43.0) |
| **95%** | 74.0% [66–83] (w=25.2) | **98.0%** [95–100] (w=55.8) | 75.0% [66–84] (w=26.2) | **99.0%** [97–100] (w=53.3) |

---

## 3. Renewal-Cost Model, Conservative Lead-Time Accounting & ~66–83× Threshold Gap (Task 4.2)

- **Illustrative Cost Assumptions:** $C_{\text{sched}} = \$10{,}000$, $C_{\text{fail}} = \$100{,}000$ (10× baseline, swept 2×–50×), $C_{\text{waste}} \in \{\$0, \$50, \$100, \$200\}$/cycle, and scheduling lead time $L_{\text{lead}} = 10$ flight cycles.
- **Conservative Lead-Time Accounting:** When a planned replacement triggers at cycle $t \le L_e - 10$, our simulator credits operating life strictly up to the trigger cycle ($U_i = t$) and counts the entire remaining $L_e - t$ cycles — including the 10-cycle scheduling lead window — as unused life (hence the Oracle records `10.0` wasted cycles). This is intentionally conservative: if an engine continues operating revenue flights during part of the 10-cycle routing window, realized wasted life and cost per cycle drop for every proactive policy.
- **Exact Probability Definitions & Why Closed-Form $\tau_{\text{renewal}}^* = 0.0054$ Differs by ~66–83× From Tuned $\tau^*$ (`0.355` Mean, `0.45` Fold 0):**
  - The closed-form renewal formula $\tau_{\text{renewal}}^* = \frac{(g^* + C_{\text{waste}})h}{(C_{\text{fail}} - C_{\text{sched}}) + (g^* + C_{\text{waste}})h} = 0.0054$ applies to a **single-step marginal failure hazard** over $h = 10$ cycles assuming an unbiased exact Gaussian tail.
  - Our operational policy triggers on the **cumulative horizon probability** $P(\text{RUL} \le 10) = \Phi((10 - \mu)/(c\cdot\sigma))$. Because conformal scaling $c \approx 2.13–2.53$ widens $\sigma$ to absorb heavy-tailed errors across the entire trajectory, the far-left Gaussian tail crosses `0.0054` roughly `~54 cycles` early (`\$65.85/cyc`, `0.0` failures). Empirical validation tuning corrects this model mismatch by shifting $\tau^*$ to **`0.355 ± 0.126`** across the 25 folds (see `results/sprint4_charts/cost_vs_tau_diagnostic.png`).

---

## 4. Full Run-to-Failure Policy Simulation (Task 4.3)

| Maintenance Policy | Cost / Cycle (\$) | Failures (/100) | Avg Wasted (cyc) | Shop Visits | vs. RUL Thr. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Run-to-Failure (RTF) | \$484.71 ± \$0.00 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 | +598.3% |
| Fixed-Interval PM ($T$ tuned) | \$91.27 ± \$0.00 | 1.0 ± 0.0 | 86.9 ± 0.0 | 99.0 | +31.5% |
| Deterministic RUL Threshold ($h$ tuned) | \$69.41 ± \$18.56 | 3.0 ± 3.6 | 22.8 ± 2.7 | 97.0 | 0.0% |
| Renewal Theory — Raw $\sigma$ ($\tau = 0.0054$) | \$57.35 ± \$1.68 | 0.2 ± 0.4 | 28.8 ± 2.7 | 99.8 | -17.4% |
| Renewal Theory — Cal $\sigma$ ($\tau = 0.0054$) | \$65.85 ± \$1.02 | 0.0 ± 0.0 | 54.4 ± 2.3 | 100.0 | -5.1% |
| **Uncertainty-Aware — Raw $\sigma$ ($\tau$ tuned)** | **\$57.29 ± \$2.70** | **0.6 ± 0.5** | **22.3 ± 1.3** | **99.4** | **-17.5%** |
| **Uncertainty-Aware — Cal $\sigma$ ($\tau$ tuned)** | **\$56.86 ± \$3.21** | **0.4 ± 0.5** | **24.0 ± 2.8** | **99.6** | **-18.1%** |
| Oracle (Lower Bound, $t = L - 10$) | \$50.94 ± \$0.00 | 0.0 ± 0.0 | 10.0 ± 0.0 | 100.0 | -26.6% |

**Sources of Variance:** Because the 5 seeds reuse the same 100 engines, the cross-seed standard deviation reflects model and initialization variation rather than engine sampling variation; the engine-level paired bootstrap 95% CIs capture that second source of uncertainty, which is why both metrics are reported.

**Plain Assessment of Calibration's Role:** Calibration did **not** improve decision cost once $\tau$ is tuned (`\$56.86` vs. `\$57.29`; paired diff `-\$0.43 ± \$2.24/cyc`, engine bootstrap 95% CI `[-2.44, +0.59]`), and worsened cost under fixed closed-form $\tau = 0.0054$ (`\$65.85` vs. `\$57.35`). The **18.1% cost reduction** vs. RUL Threshold stems from using predictive uncertainty $\sigma$ at all, not from calibrating it. Calibration remains valuable for honest coverage intervals and interpretable risk probabilities when $\tau$ cannot be tuned.

---

## 5. Cost-Ratio Sensitivity & Paired Statistical Verification (Task 4.4)

| Ratio ($R$) | Fixed PM | RUL Thr. | UncCal | Paired 5-Seed Diff (UncCal − RUL) | Engine Bootstrap 95% CI (UncCal − RUL) | Paired CI (Cal − Raw) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2×** | \$77.59 | \$55.66 | **\$54.67** | -0.99 ± 1.46 (4/5 wins) | **[-1.60, -0.42]** | [-0.21, +0.13] |
| **3×** | \$82.47 | \$57.28 | **\$54.91** | -2.38 ± 3.19 (4/5 wins) | **[-3.74, -1.15]** | [-0.52, +0.14] |
| **5×** | \$89.55 | \$60.92 | **\$55.75** | -5.17 ± 6.69 (4/5 wins) | **[-7.98, -2.51]** | [-0.83, +0.57] |
| **10×** | \$91.27 | \$69.41 | **\$56.86** | -12.54 ± 16.18 (4/5 wins) | **[-18.90, -6.44]** | [-2.44, +0.59] |
| **15×** | \$95.45 | \$77.69 | **\$57.98** | -19.71 ± 25.27 (4/5 wins) | **[-29.74, -10.34]** | [-4.11, +0.60] |
| **20×** | \$99.64 | \$85.97 | **\$59.09** | -26.87 ± 34.35 (4/5 wins) | **[-40.38, -14.08]** | [-5.81, +0.61] |
| **30×** | \$108.01 | \$102.53 | **\$61.32** | -41.20 ± 52.52 (4/5 wins) | **[-62.30, -21.49]** | [-9.02, +0.66] |
| **50×** | \$124.76 | \$135.64 | **\$65.78** | -69.86 ± 88.86 (4/5 wins) | **[-106.84, -36.77]** | [-15.59, +0.74] |

*Note:* `Paired 5-Seed Diff` reports the mean of per-seed differences and may differ by `±$0.01` from differences of rounded table means (e.g., `-$12.54` vs. `$56.86 - $69.41 = -$12.55` at 10×).

*Takeaway:* Uncertainty-Aware achieves **lower mean cost at every tested ratio (winning 4/5 seeds)**, with modest margin at 2× (`-\$0.99/cyc`, 1.8%) and **clearly substantial separation from approximately 5× onward**.

---

## 6. Held-Out Engine Case Studies: Illustrative Cases Chosen by Outcome (Disclosed)

*Disclosure:* The two timelines below are **illustrative cases chosen by outcome (disclosed)**; the statistical evidence for policy performance is the full 100-engine aggregate in Section 4.

- **Success Case — FD001 Unit 34 (Seed 42, Fold 0, True Lifetime `L = 195`):** Selected via ascending ID scan as the first Fold 0 engine (lifetime 150–260) where RUL Threshold failed while Calibrated Uncertainty-Aware succeeded. Fixed PM replaced at cycle `118` (`77` wasted cycles); RUL Threshold missed the 10-cycle lead time and failed (`\$100k`); Calibrated Uncertainty-Aware triggered at cycle **`185`** (exact 10-cycle lead time, `\$10k`).
- **Hard Failure Case — FD001 Unit 1 (Seed 123, Fold 1, True Lifetime `L = 192`):** Selected as the first held-out engine across seeds where even validation-tuned Calibrated Uncertainty-Aware failed. Late-life RUL overestimation delayed $P(\text{RUL} \le 10)$ past cycle `182`, causing **both** RUL Threshold and tuned Uncertainty-Aware (raw & calibrated) to fail (`\$100k`); only stricter closed-form Renewal Theory ($\tau = 0.0054$) caught it early (`t = 154` cal / `t = 177` raw).

---

## 7. Limitations & Sprint 5 Plan

- **Limitations:** (1) **FD001 only** (single sea-level regime, single HPC fault); (2) **one model architecture** (default `W = 30` Stacked LSTM); (3) **no multi-regime calibration test** (FD002/FD004 untested); (4) **interior-window conformal scope** (no guarantee near clipped `0`/`125` bounds) and OOF-vs-test truncation shift; (5) **assumed illustrative cost ratios** and conservative 10-cycle lead-time accounting; (6) **simulated telemetry** and finite $N = 100$ engine sample size.
- **Sprint 5 Plan:** Interactive Streamlit fleet dashboard connected to FastAPI, MLflow tracking, sensor-noise/dropout/cross-subset stress testing, and final thesis consolidation.
