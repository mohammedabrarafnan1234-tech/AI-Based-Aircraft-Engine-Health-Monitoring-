# Sprint 4 Deliverables Charter

**Project:** AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation  
**University:** University of Europe for Applied Sciences — M.Sc. Data Science Capstone  
**Student:** Mohammed Abrar (Matriculation No. 97193111)  
**Supervisor:** Dr. Humera Noor  
**Sprint Window:** 7 December – 21 December 2026  
**Standard Deviation Convention:** Population standard deviation (`ddof = 0`) throughout.

---

## Deliverables Checklist

| ID | Deliverable | Artifact / File Path | Status | Verification Summary |
| :--- | :--- | :--- | :---: | :--- |
| **DEL-4.1** | 5-Fold × 5-Seed OOF Conformal Calibration & Separate 64/16/20 Split | `src/uncertainty/conformal.py`<br/>`scripts/run_sprint4_oof_calibration.py`<br/>`results/sprint4_oof_predictions.npz`<br/>`results/sprint4_calibration_results.json` | **Verified** | Fitted on interior non-clipped windows (`1 < μ < 124`, `σ ≥ 1.0`). Nested OOF 90% coverage `48.2% → 89.8%`; on FD001 test, 3-way split is better calibrated (`94.0% [89–98]` at 90%, `86.0% [79–92]` at 80%; width `1.92×`) than OOF-fit (`96.0% [91–99]` at 90%, `91.0% [85–96]` at 80%; width `2.15×`). |
| **DEL-4.2** | Renewal-Cost Model, Conservative Lead-Time Accounting & Cost-vs-$\tau$ Diagnosis | `src/decision/cost_policy.py`<br/>`results/sprint4_charts/cost_vs_tau_diagnostic.png` | **Verified** | Derived single-step marginal $\tau_{\text{renewal}}^* = 0.0054$ vs. myopic `0.100`, documented conservative 10-cycle lead-time accounting, and diagnosed the ~66–83× gap vs. tuned cumulative-risk $\tau^*$ (`0.355` mean / `0.45` Fold 0). |
| **DEL-4.3** | Full Run-to-Failure Policy Simulation (100 OOF Engines × 5 Seeds) | `scripts/run_sprint4_policy_simulation.py`<br/>`results/sprint4_policy_results.json` | **Verified** | Strictly nested out-of-sample CV. At 10×: Calibrated Unc.-Aware `\$56.86 ± \$3.21` vs. Raw Unc.-Aware `\$57.29 ± \$2.70` (calibration did not reduce cost once $\tau$ is tuned), both outperforming RUL Threshold (`\$69.41 ± \$18.56`) and Fixed PM (`\$91.27`); Oracle `\$50.94`. |
| **DEL-4.4** | Sensitivity Sweep with Paired 5-Seed Diffs & Engine Bootstrap 95% CIs | `results/sprint4_policy_results.json`<br/>`results/sprint4_charts/sensitivity_cost_ratio.png` | **Verified** | Lower mean cost at every ratio `2×–50×` (4/5 seeds), clearly better from `~5×` onward (`-\$5.17/cyc`, CI `[-7.98, -2.51]`); Cal−Raw CI straddles zero at all ratios. |
| **DEL-4.5** | Progress Report 4 (PDF & MD), 5 Charts & Prototype Evidence | `reports/Progress_Report_4.pdf`<br/>`reports/Report_4_CostAware_Decision_Support.md`<br/>`scripts/make_sprint4_report.py`<br/>`scripts/generate_sprint4_charts.py`<br/>`results/sprint4_charts/*.png`<br/>`results/pytest_sprint4_output.txt`<br/>`results/api_latency_benchmark.json` | **Verified** | Branded PDF with 5 multi-panel figures (reliability curve, policy bars, cost-vs-$\tau$, sensitivity, dual Unit 34 + Hard Unit 1 illustrative timelines), verbatim `pytest -q` (`7 passed`), FastAPI latency benchmark (`3.97 ms` mean / `4.52 ms` p95 across 30 in-process `TestClient` requests on Apple M4 CPU, excl. TCP overhead), and [GitHub Actions CI](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-/actions/workflows/ci.yml). |
| **DEL-4.6** | Packaged Champion Artifact, FastAPI Service, Docker & CI | `models/champion_lstm_w30/*`<br/>`api/main.py`<br/>`Dockerfile`, `docker-compose.yml`, `Makefile`<br/>`tests/test_pipeline.py`, `.github/workflows/ci.yml` | **Verified** | Self-contained 64/16/20 artifact + `MODEL_CARD.md`; Dropout-only MC FastAPI `/health` & `/predict` (`BatchNorm1d` frozen in eval); 7 passing `pytest` tests & CI. |
