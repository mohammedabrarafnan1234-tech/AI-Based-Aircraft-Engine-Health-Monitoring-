# Progress Report 4 (Sprint 4: 7 Dec – 21 Dec 2026)

**AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation**  
**University of Europe for Applied Sciences — M.Sc. Data Science Capstone**  
**Student:** Mohammed Abrar (Matriculation No. 97193111) | **Supervisor:** Dr. Humera Noor  
**GitHub Repository:** [https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-)  
**Execution Environment:** Apple Silicon (macOS arm64), Python 3.11, PyTorch 2.15.0, Scikit-Learn 1.9.1, SciPy 1.17.1, FastAPI 0.165.2, Pytest 9.2.0, ReportLab 5.1.0  

---

## Executive Summary

Sprint 4 closes the loop from prognostic RUL estimation to calibrated, cost-aware maintenance decisions on NASA C-MAPSS FD001 using the champion default `W = 30` Stacked LSTM across 5 fixed seeds (`ddof = 0` population std throughout). First, 5-fold engine-level out-of-fold (OOF) split conformal calibration fixes MC-dropout over-confidence: nested OOF 90% coverage rises from **48.2% to 89.8%**, Sprint 3 test coverage rises from **63.0% to 96.0%** (50%: 37%→64%; 80%: 58%→91%), and a separate 64/16/20 calibration split yields **94.0%** test coverage (50%: 28%→52%; 80%: 51%→86%). Next, replaying all 100 full run-to-failure OOF trajectories under an illustrative 10× renewal-cost model ($C_{sched}=\$10\text{k}$, $C_{fail}=\$100\text{k}$, 10-cycle scheduling lead time), the calibrated uncertainty-aware policy achieves **$56.86 ± $3.21/cycle** (`0.4 ± 0.5` failures/100)—cutting cost by **18.1%** vs. RUL Threshold (**$69.41/cycle**, `3.0` failures) and **37.7%** vs. Fixed-Interval PM (**$91.27/cycle**), within 11.6% of the Oracle (**$50.94/cycle**). It beats RUL Threshold across every tested cost ratio from 2× to 50×.

---

## 1. Status Update: Sprint 4 Tasks Against Project Plan

**Overall status vs. plan:** On track. All planned Sprint 4 tasks (4.1–4.5) have been executed, verified across 5-fold cross-validation and 5 random seeds with zero leakage, and supported by a containerized FastAPI inference prototype and automated pytest CI pipeline.

| ID | Planned Task (from Project Plan) | Status | Comments & Verified Technical Findings |
| :--- | :--- | :---: | :--- |
| **4.1** | Out-of-fold predictions & conformal calibration of $\sigma$ | **Done** | Trained 25 default `W = 30` Stacked LSTMs (5 engine-disjoint folds × 5 seeds, 50-pass MC Dropout) over all 100 FD001 training engines (`scripts/run_sprint4_oof_calibration.py`). Fitted split conformal quantiles on interior non-clipped standardized residuals $|y-\mu|/\sigma$ ($\sigma \ge 1.0$). Nested OOF coverage improved from 14.9%→50.6% (50%), 36.4%→79.8% (80%), and 48.2%→89.8% (90%). On FD001 test engines ($N=100$), Sprint 3 `lstm_fd001_mc.csv` 90% coverage rose from 63.0% to 96.0%; a separate 64/16/20 split achieved 52.0% / 86.0% / 94.0% at nominal 50% / 80% / 90%. |
| **4.2** | Renewal-cost model & decision rule derivation | **Done** | Formulated long-run renewal cost per operating cycle $\bar{c}(\pi) = \sum C_i / \sum U_i$ under illustrative costs ($C_{sched}=\$10\text{k}$, $C_{fail}=\$100\text{k}$, $C_{waste}$ per unused cycle, 10-cycle MRO scheduling lead time). Derived the renewal-adjusted failure risk threshold $\tau_{renewal}^*$ explicitly accounting for future replacement of surviving engines (correcting the myopic $C_{sched}/C_{fail}$ first approximation). |
| **4.3** | Full run-to-failure policy simulation (5 seeds, nested CV) | **Done** | Replayed all 100 full run-to-failure OOF trajectories cycle-by-cycle (`scripts/run_sprint4_policy_simulation.py`) comparing RTF, Fixed-Interval PM, RUL Threshold, Renewal Theoretical (Raw & Calibrated $\sigma$), Uncertainty-Aware (Raw & Calibrated $\sigma$), and Oracle. All parameters ($T, h, \tau, c_{90}$) tuned strictly on non-test folds (80 engines) and evaluated on unseen folds (20 engines × 5 folds × 5 seeds). At 10× ratio, Calibrated Uncertainty-Aware won at **$56.86 ± $3.21/cycle** (`0.4 ± 0.5` failures/100) vs. **$69.41 ± $18.56** for RUL Threshold (`3.0 ± 3.6` failures). |
| **4.4** | Cost-ratio & wasted-life sensitivity analysis | **Done** | Swept $C_{fail}/C_{sched} \in \{2, 3, 5, 10, 15, 20, 30, 50\}$ and $C_{waste} \in \{\$0, \$50, \$100, \$200\}$/cycle across all 5 seeds. Calibrated Uncertainty-Aware outperformed Deterministic RUL Threshold at every ratio from **2× upward** (savings growing from −$0.99/cycle at 2× to −$12.55/cycle at 10× and −$69.86/cycle at 50×), and across all four $C_{waste}$ levels. |
| **4.5** | Report 4, charts, API prototype, Docker & CI tests | **Done** | Generated 4 publication figures, compiled `Progress_Report_4.pdf`, packaged versioned champion artifact (`models/champion_lstm_w30/`), built FastAPI `/health` & `/predict` service (`mean = 3.97 ms` for 50 MC passes), `Dockerfile`, `docker-compose.yml`, 7 passing `pytest` tests, GitHub Actions CI, and a separate LinkedIn post draft (`reports/Sprint_4_LinkedIn_Post.md`). |

---

## 2. Out-of-Fold Uncertainty Calibration (Task 4.1)

### 2.1 Zero-Leakage 5-Fold Cross-Validation & Boundary-Clipping Diagnostic
In Sprint 3, the default `W = 30` Stacked LSTM achieved only **63.0%** empirical coverage for nominal 90% Monte Carlo Dropout intervals on the 100 FD001 test engines—too over-confident to drive maintenance triggers directly. To calibrate $\sigma$ without any test leakage:
1. **5-Fold Engine-Disjoint Cross-Validation (5 Seeds):** The 100 FD001 training engines were partitioned into 5 disjoint folds of 20 engines each (`[42, 123, 456, 789, 2026]`). For each held-out fold $k$, the remaining 80 engines were split disjointly into **64 training engines** (used to fit Min-Max scalers and train the default `W = 30` LSTM) and **16 early-stopping validation engines** (used strictly for early stopping and LR scheduling). Fifty-pass MC Dropout was then evaluated across every monitored cycle ($t = 30 \dots L_e$) of the 20 unseen engines in fold $k$ (`results/sprint4_oof_predictions.npz`, 17,731 OOF windows per seed).
2. **Separate 3-Way Split (64 Train / 16 Early-Stop / 20 Calibration):** Independently, we trained a single champion model on engines 1–64, early-stopped on engines 65–80, and fitted split conformal quantiles strictly on **20 separate calibration engines** (units 81–100, never exposed to training or early stopping), saving the artifact to `models/champion_lstm_w30/`.
3. **Diagnostic Fix for Boundary Clipping:** Clipping MC Dropout forward passes to `[0, 125]` collapses raw $\sigma \to 0$ on ~10% of OOF cycles near `RUL = 0` or `RUL = 125`, causing unregularized standardized residuals $|y - \mu| / \sigma$ to explode. Applying a 1-cycle uncertainty floor ($\sigma_{\text{eff}} = \max(\sigma, 1.0)$) and fitting split conformal quantiles on interior non-clipped windows ($1 < \mu < 124$, $\sigma \ge 1.0$) resolves this cleanly.

### 2.2 Split Conformal Calibration Formula
For calibration windows $i = 1, \dots, n$, standardized nonconformity scores are computed as $s_i = |y_i - \hat{\mu}_i| / \max(\hat{\sigma}_i, 1.0)$. For target coverage $1 - \alpha$, the finite-sample split conformal quantile is:
$$\hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{s_i\}_{i=1}^n,\; \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)$$
yielding calibrated prediction intervals $[\hat{\mu} - \hat{q}_{1-\alpha}\hat{\sigma},\; \hat{\mu} + \hat{q}_{1-\alpha}\hat{\sigma}]$ clipped to $[0, 125]$, and a corresponding Gaussian tail-probability scale factor $c_{90} = \hat{q}_{0.90} / 1.6449$ so $\hat{\sigma}_{\text{cal}} = c_{90}\hat{\sigma}$.

### 2.3 Calibration Results: Before vs. After (OOF Nested CV & FD001 Test Fleet)

**A. Nested Out-of-Fold Verification on 100 Full Trajectories (5 Seeds, Mean ± Std, `ddof=0`):**
When each fold $k$ is calibrated strictly on the other 4 folds (80 engines) and evaluated on fold $k$'s interior windows, empirical coverage hits nominal targets almost exactly:
- **50% Nominal:** Raw **14.9 ± 1.1%** → Calibrated **50.6 ± 0.2%**
- **80% Nominal:** Raw **36.4 ± 3.6%** → Calibrated **79.8 ± 0.2%**
- **90% Nominal:** Raw **48.2 ± 3.5%** → Calibrated **89.8 ± 0.2%**

**B. FD001 Test Fleet ($N = 100$ Test Engines, 95% Bootstrap CIs over 2,000 Resamples):**

| Nominal Level | Sprint 3 `lstm_fd001_mc.csv` Raw Coverage (Width) | Sprint 3 + OOF Conformal (`q_90=4.16, c=2.53`) | 3-Way Split (64/16/20) Raw Coverage (Width) | 3-Way Split + Separate Cal (`q_90=3.50, c=2.13`) |
| :---: | :---: | :---: | :---: | :---: |
| **50%** | 37.0% `[28–47]` (9.4) | **64.0%** `[55–74]` (22.6) | 28.0% `[20–37]` (9.6) | **52.0%** `[42–62]` (18.3) |
| **60%** | 43.0% `[34–53]` (11.7) | **80.0%** `[72–88]` (26.7) | 34.0% `[25–44]` (11.9) | **67.0%** `[58–77]` (22.1) |
| **70%** | 52.0% `[43–62]` (14.3) | **88.0%** `[82–94]` (31.5) | 39.0% `[30–49]` (14.5) | **79.0%** `[71–87]` (26.8) |
| **80%** | 58.0% `[48–68]` (17.4) | **91.0%** `[85–96]` (37.4) | 51.0% `[41–61]` (17.8) | **86.0%** `[79–92]` (33.2) |
| **90%** | **63.0%** `[53–73]` (21.7) | **96.0%** `[91–99]` (46.7) | **67.0%** `[58–77]` (22.4) | **94.0%** `[89–98]` (43.0) |
| **95%** | 74.0% `[66–83]` (25.2) | **98.0%** `[95–100]` (55.8) | 75.0% `[66–84]` (26.2) | **99.0%** `[97–100]` (53.3) |

*Key Calibration Finding:* Both leak-free calibration methods completely eliminate the severe under-coverage observed in Sprint 3. On the matched 3-way split (where training and test share the exact same 64-engine model), nominal 50%, 80%, and 90% all lie inside their 95% bootstrap confidence intervals (**52.0%**, **86.0%**, **94.0%**). Applying 64-engine OOF quantiles to the 80-engine Sprint 3 model (`lstm_fd001_mc.csv`) produces slightly conservative coverage (**96.0%** at nominal 90%) because the 80-engine model has lower test RMSE (14.00 vs. 17.59 OOF), widening the mean 90% interval from 21.7 to 46.7 cycles.

---

## 3. Renewal-Cost Model & Decision Rule Derivation (Task 4.2)

### 3.1 Illustrative Cost Parameters & Operational Lead Time
All monetary figures below are **illustrative academic assumptions** (not proprietary airline or MRO financial data) and are varied widely in Section 5:
- **Scheduled Replacement Cost:** $C_{\text{sched}} = \$10,000$ per planned shop visit.
- **Unplanned Failure / AOG Cost:** $C_{\text{fail}} = \$100,000$ per unplanned failure (baseline ratio $R = C_{\text{fail}}/C_{\text{sched}} = 10$, swept over $R \in [2, 50]$).
- **Wasted Useful Life Penalty:** $C_{\text{waste}}$ per unused flight cycle (baseline $\$0$/cycle since early replacement already shortens operating cycles in the renewal denominator; swept over $C_{\text{waste}} \in \{\$0, \$50, \$100, \$200\}$/cycle).
- **Operational Scheduling Lead Time:** $L_{\text{lead}} = 10$ flight cycles. To avoid an unplanned in-service failure, a replacement alert must trigger at $t \le L_e - L_{\text{lead}}$ so the aircraft can be routed to an MRO hangar before failure at $L_e$.

### 3.2 Renewal Cost per Operating Cycle
Evaluating total cost alone ignores that replacing an engine early reduces its delivered flight cycles. By the **Renewal-Reward Theorem**, the long-run expected cost per operating cycle across a fleet of $N$ full engine lifecycles is:
$$\bar{c}(\pi) = \frac{\sum_{i=1}^{N} C_i}{\sum_{i=1}^{N} U_i}$$
where an engine replaced early at $t_i \le L_i - L_{\text{lead}}$ incurs $C_i = C_{\text{sched}} + C_{\text{waste}}(L_i - t_i)$ over $U_i = t_i$ operating cycles, whereas an engine that fails in service incurs $C_i = C_{\text{fail}}$ over $U_i = L_i$ operating cycles.

### 3.3 Proper Renewal-Adjusted Threshold vs. Myopic First Approximation
The simple one-step threshold $\tau_{\text{myopic}} = C_{\text{sched}} / C_{\text{fail}}$ (`0.100` at 10×) assumes that an engine surviving the current horizon incurs zero future cost. In reality, a surviving engine **still requires scheduled replacement later** at cost $C_{\text{sched}}$ while delivering extra operating cycles valued at the long-run renewal rate $g^* \approx C_{\text{sched}} / \bar{L}$ (`$48.47/cycle` for FD001 mean lifetime $\bar{L} = 206.3$ cycles). Balancing marginal excess failure risk $p \cdot (C_{\text{fail}} - C_{\text{sched}})$ against the renewal value of deferring maintenance by planning horizon $h = L_{\text{lead}}$ yields:
$$\tau_{\text{renewal}}^* = \frac{(g^* + C_{\text{waste}}) \cdot h}{(C_{\text{fail}} - C_{\text{sched}}) + (g^* + C_{\text{waste}}) \cdot h}$$
At the 10× baseline ($h = 10, C_{\text{waste}} = 0$), $\tau_{\text{renewal}}^* = \mathbf{0.0054}$—nearly 20× stricter than the myopic `0.100`, reflecting that sacrificing 10 cycles of useful life costs only ~$485 in renewal value whereas preventing an unplanned failure saves $90,000 in excess cost. In practice, we evaluate both this closed-form renewal threshold (zero parameter tuning) and a validation-tuned threshold $\tau$ on $P(\text{RUL} \le h \mid \hat{\mu}, \hat{\sigma}_{\text{cal}}) \ge \tau$.

---

## 4. Full Run-to-Failure Policy Simulation (Task 4.3)

### 4.1 Zero-Leakage Nested Evaluation Protocol
Because the 100 C-MAPSS test engines truncate before failure, policies **cannot** be replayed to failure on the test set. Instead, we replay all **100 full run-to-failure FD001 trajectories** using strictly out-of-fold predictions across all 5 seeds (`scripts/run_sprint4_policy_simulation.py`). For every held-out fold $k \in \{0, \dots, 4\}$ (20 engines), the conformal scaling factor $c_{90}$ and every tunable policy parameter ($T, h, \tau$) are fitted **strictly on the other 4 folds (80 engines)** and evaluated frozen on the 20 unseen engines of fold $k$.

### 4.2 Baseline Policy Comparison (10× Illustrative Ratio, 10-Cycle Lead Time, 5 Seeds Mean ± Std)

| Maintenance Policy | Cost / Operating Cycle ($/cyc) | Unplanned Failures (/100) | Avg. Wasted Life (cyc) | Planned Shop Visits (/100) | Relative Cost vs. RUL Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Run-to-Failure (RTF)** | $484.71 ± $0.00 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 | +598.3% |
| **Fixed-Interval PM** ($T$ tuned) | $91.27 ± $0.00 | 1.0 ± 0.0 | 86.9 ± 0.0 | 99.0 | +31.5% |
| **Deterministic RUL Threshold** ($h$ tuned) | $69.41 ± $18.56 | 3.0 ± 3.6 | 22.8 ± 2.7 | 97.0 | Baseline (0.0%) |
| **Renewal Theory — Raw $\sigma$** ($\tau=0.0054$) | $57.35 ± $1.68 | 0.2 ± 0.4 | 28.8 ± 2.7 | 99.8 | −17.4% |
| **Renewal Theory — Calibrated $\sigma$** ($\tau=0.0054$) | $65.85 ± $1.02 | **0.0 ± 0.0** | 54.4 ± 2.3 | 100.0 | −5.1% |
| **Uncertainty-Aware — Raw $\sigma$** ($\tau$ tuned) | $57.29 ± $2.70 | 0.6 ± 0.5 | 22.3 ± 1.3 | 99.4 | −17.5% |
| **Uncertainty-Aware — Calibrated $\sigma$** ($\tau$ tuned) | **$56.86 ± $3.21** | **0.4 ± 0.5** | 24.0 ± 2.8 | 99.6 | **−18.1%** |
| **Oracle (Theoretical Lower Bound)** | $50.94 ± $0.00 | 0.0 ± 0.0 | 10.0 ± 0.0 | 100.0 | −26.6% |

### 4.3 Key Simulation Findings
1. **Calibrated Uncertainty-Aware Wins Overall:** At the 10× baseline, the validation-tuned Calibrated Uncertainty-Aware policy achieves the lowest renewal cost (**$56.86 ± $3.21/cycle**), cutting cost by **18.1%** vs. Deterministic RUL Threshold (**$69.41 ± $18.56/cycle**) and **37.7%** vs. Fixed-Interval PM (**$91.27/cycle**), while sitting within **11.6%** of the theoretical Oracle (**$50.94/cycle**).
2. **86.7% Failure Reduction at Nearly Identical Wasted Life:** Deterministic RUL Threshold suffers **3.0 ± 3.6** unplanned failures per 100 engines (with large seed-to-seed volatility: `± $18.56/cycle`) because point estimates occasionally overestimate RUL near the 10-cycle lead time. Calibrated Uncertainty-Aware slashes failures to **0.4 ± 0.5** per 100 engines (−86.7%) while adding only **1.2 cycles** of wasted life (`24.0` vs. `22.8` cycles).
3. **Closed-Form Renewal Theory vs. Validation-Tuned $\tau$:** Plugging calibrated $\sigma_{\text{cal}}$ (`2.5×` wider) directly into the strict zero-tuning theoretical threshold $\tau_{\text{renewal}}^* = 0.0054$ eliminates failures completely (**0.0 ± 0.0** failures across all 500 engine-seed replays!) at **$65.85 ± $1.02/cycle**, still beating both Fixed PM and RUL Threshold, though its conservative Gaussian far-tail assumption wastes 54.4 cycles. Validation-tuning $\tau$ recovers those wasted cycles while preserving near-zero failure risk.

---

## 5. Sensitivity Analysis & Break-Even Cost Ratio (Task 4.4)

### 5.1 Cost-Ratio Sensitivity ($C_{\text{fail}}/C_{\text{sched}} \in [2, 50]$, $C_{\text{waste}}=\$0$, 5-Seed Mean $/cycle)

| Ratio ($R$) | RTF | Fixed PM | RUL Threshold | Renewal (Raw $\sigma$) | Renewal (Cal $\sigma$) | Unc.-Aware (Cal $\sigma$) | Oracle | Savings: Unc.-Cal vs. RUL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2×** | $96.94 | $77.59 | $55.66 | $55.38 | $59.56 | **$54.67** | $50.94 | **−$0.99/cyc (−1.8%)** |
| **3×** | $145.41 | $82.47 | $57.28 | $55.80 | $61.45 | **$54.91** | $50.94 | **−$2.37/cyc (−4.1%)** |
| **5×** | $242.35 | $89.55 | $60.92 | $56.45 | $63.42 | **$55.75** | $50.94 | **−$5.17/cyc (−8.5%)** |
| **10×** | $484.71 | $91.27 | $69.41 | $57.35 | $65.85 | **$56.86** | $50.94 | **−$12.55/cyc (−18.1%)** |
| **15×** | $727.06 | $95.45 | $77.69 | $58.12 | $67.68 | **$57.98** | $50.94 | **−$19.71/cyc (−25.4%)** |
| **20×** | $969.41 | $99.64 | $85.97 | $58.79 | $69.62 | **$59.09** | $50.94 | **−$26.88/cyc (−31.3%)** |
| **30×** | $1,454.12 | $108.01 | $102.53 | $60.07 | $74.75 | **$61.32** | $50.94 | **−$41.21/cyc (−40.2%)** |
| **50×** | $2,423.54 | $124.76 | $135.64 | $62.57 | $87.66 | **$65.78** | $50.94 | **−$69.86/cyc (−51.5%)** |

### 5.2 Explicit Wasted-Life Cost Sensitivity ($C_{\text{waste}} \in \{\$0, \$50, \$100, \$200\}$/cycle)

| $C_{\text{waste}}$ ($/cyc) | Ratio 5× (RUL vs. Unc.-Cal) | Ratio 10× (RUL vs. Unc.-Cal) | Ratio 20× (RUL vs. Unc.-Cal) | Ratio 50× (RUL vs. Unc.-Cal) |
| :---: | :---: | :---: | :---: | :---: |
| **$0** | $60.92 vs. **$55.75** | $69.41 vs. **$56.86** | $85.97 vs. **$59.09** | $135.64 vs. **$65.78** |
| **$50** | $66.28 vs. **$61.54** | $75.46 vs. **$63.46** | $92.19 vs. **$65.69** | $141.87 vs. **$72.37** |
| **$100** | $72.04 vs. **$67.73** | $80.10 vs. **$69.67** | $98.41 vs. **$72.28** | $148.09 vs. **$78.97** |
| **$200** | $83.36 vs. **$79.82** | $91.63 vs. **$81.21** | $109.01 vs. **$85.46** | $160.54 vs. **$92.15** |

*Break-Even & Regime Interpretation:*
- **Break-Even Ratio:** Under the 10-cycle lead-time renewal model, the validation-tuned Calibrated Uncertainty-Aware policy beats Deterministic RUL Threshold across the **entire tested range starting at $R = 2\times$** (where savings are modest at −$0.99/cycle) and becomes decisively superior above **$R \ge 5\times$** (−$5.17/cycle at 5×, −$12.55/cycle at 10×, −$26.88/cycle at 20×, and −$69.86/cycle at 50×).
- **Failure of Point-Estimate Thresholds at High Asymmetry:** At $R = 50\times$, Deterministic RUL Threshold (**$135.64/cycle**) actually becomes **worse than naive Fixed-Interval PM ($124.76/cycle)** because its `3.0` unplanned failures per 100 engines dominate total cost.
- **No Single Policy Dominates Everywhere:** Notice that closed-form `Renewal (Cal σ)` is overly conservative at low cost ratios ($R = 2\times$–$5\times$, costing $59.56–$63.42 vs. $55.66–$60.92 for RUL Threshold), whereas at $R \ge 10\times$ it beats RUL Threshold with zero failures. Conversely, at $R \ge 20\times$, closed-form `Renewal (Raw σ)` edges out validation-tuned `Unc.-Aware (Cal σ)` slightly ($58.79 vs. $59.09 at 20×; $62.57 vs. $65.78 at 50×) because `tau = 0.0054` on unscaled $\sigma$ happens to sit right in the sweet spot of 0.2 failures and 28.8 wasted cycles—confirming that both $\sigma$ calibration and validation-set policy tuning must be evaluated together across regimes rather than assuming one rule always wins.

---

## 6. Example Held-Out Engine Decision Timeline (FD001 Unit 34)

To illustrate how calibrated uncertainty operates cycle-by-cycle, **FD001 Unit 34** (Fold 0 held-out engine, true failure lifetime $L = 195$ cycles, never seen by Fold 0's model during training, early stopping, or calibration) shows all four regimes clearly (`results/sprint4_charts/example_engine_timeline.png`):
- **Mid-Life Calibration Contrast (Cycles 110–155):** The raw uncalibrated 90% MC-dropout band misses the true RUL trajectory when the LSTM briefly overestimates RUL, whereas the split conformal 90% band encloses the true trajectory safely.
- **Fixed-Interval PM ($T = 118$):** Replaces the engine at **cycle 118**, wasting **77 flight cycles** of healthy life (cost `$10,000`).
- **Deterministic RUL Threshold ($h = 5$):** Because the point estimate stays above 5 cycles past cycle 185, it misses the 10-cycle scheduling lead time and suffers an **unplanned failure at cycle 195** (cost `$100,000`).
- **Calibrated Uncertainty-Aware ($h = 10, \tau = 0.45$):** As the engine approaches end-of-life, calibrated failure probability $P(\text{RUL} \le 10)$ rises sharply and crosses $\tau = 0.45$ at **cycle 185**—triggering a planned shop visit with **exact 10-cycle lead time** (`$10,000` cost, preventing a `$100,000` failure and saving 67 operating cycles over Fixed-Interval PM).

---

## 7. Engineering Prototype, Limitations & Sprint 5 Plan

### 7.1 Alongside-Sprint-4 Production Engineering Steps
To prepare smoothly for Sprint 5 without delaying Sprint 4's core research deliverables, the following production foundations were implemented and verified:
- **Versioned Champion Model Artifact (`models/champion_lstm_w30/`):** Saved `model.pt`, `preprocessor.json`, `calibration.json`, and `MODEL_CARD.md` from the leak-free 64/16/20 split.
- **FastAPI Inference Service (`api/main.py`):** Exposes `GET /health` and `POST /predict` (accepting a `30 × 14` sensor window, validating finite shapes via Pydantic, enabling Dropout-only MC inference while keeping `BatchNorm1d` frozen in eval mode, and returning RUL, calibrated 90% conformal interval, failure risk, and recommended action). Benchmarked over 30 requests (`scripts/benchmark_api.py`): **mean latency 3.97 ms, p50 3.90 ms, p95 4.52 ms** for 50 MC passes.
- **Containerization & CI:** Added `Dockerfile`, `docker-compose.yml`, `Makefile`, `.github/workflows/ci.yml`, and `tests/test_pipeline.py` (**7/7 pytest tests passing in 2.53s**, covering zero-leakage engine splits, exact RMSE/MAE/NASA metrics, split conformal coverage, exact renewal-cost accounting, and FastAPI endpoints).

### 7.2 Methodological Limitations
1. **Simulated Telemetry:** NASA C-MAPSS FD001 represents simulated single-regime HPC degradation without sensor dropouts, maintenance resets, or unmodeled external faults.
2. **Illustrative Cost Assumptions:** All dollar figures ($C_{\text{sched}}, C_{\text{fail}}, C_{\text{waste}}$) and the 10-cycle lead time are illustrative assumptions; real airline/MRO deployments require site-specific AOG, hangar, and lease-rate inputs.
3. **Single-Subset Scope & Finite Sample Size:** Sprint 4 policy simulations cover the 100 FD001 trajectories (and test coverage uses 100 test engines, yielding ~±5–10% bootstrap CI widths). Multi-regime extension (FD002/FD004) remains future work.
4. **Gaussian Tail Approximation in $P(\text{RUL} \le h)$:** While split conformal intervals are distribution-free, computing $P(\text{RUL} \le h)$ via $\mathcal{N}(\hat{\mu}, \hat{\sigma}_{\text{cal}}^2)$ assumes symmetric residuals; quantile regression or empirical residual CDFs could sharpen extreme tail probabilities.

### 7.3 Sprint 5 Plan (21 Dec 2026 – 4 Jan 2027)
1. **Interactive Streamlit Fleet Dashboard:** Live fleet view connected to the FastAPI backend featuring calibrated 90% RUL bands, alert priority queue, and interactive what-if cost-ratio sliders.
2. **Experiment Tracking & Reproducibility Hardening:** Integrate MLflow run logging for training/calibration runs and expand pytest + CI coverage (linting, schema tests, robustness under sensor noise/missingness).
3. **Final Capstone Report Compilation:** Consolidate Sprints 1–5 into the final submission thesis document with complete appendices and reproducibility instructions.

---

## Verification & Traceability Confirmation
Every figure and table in this report traces directly to saved files in this repository:
- 5-Fold × 5-Seed OOF & Calibration: `scripts/run_sprint4_oof_calibration.py` → `results/sprint4_oof_predictions.npz`, `results/sprint4_calibration_results.json`
- Policy Simulation & Sensitivity Sweep: `scripts/run_sprint4_policy_simulation.py` → `results/sprint4_policy_results.json`
- Sprint 4 Charts: `scripts/generate_sprint4_charts.py` → `results/sprint4_charts/*.png`
- FastAPI Benchmark & Tests: `scripts/benchmark_api.py` → `results/api_latency_benchmark.json`; `pytest -v tests/`
