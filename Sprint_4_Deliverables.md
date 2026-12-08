# Sprint 4 Deliverables Checklist & Technical Verification

**Project Title:** AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation  
**Student:** Mohammed Abrar (Matriculation No. 97193111)  
**Supervisor:** Dr. Humera Noor  
**Institution:** University of Europe for Applied Sciences — M.Sc. Data Science Capstone  
**Sprint Window:** Sprint 4 (7 Dec – 21 Dec 2026)  
**GitHub Repository:** [https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-)  

---

## Deliverables Checklist & File Traces

| Deliverable ID | Component / Task | Primary Files in Repository | Status | Verified Result |
| :---: | :--- | :--- | :---: | :--- |
| **DEL-4.1** | 5-Fold × 5-Seed OOF LSTM & Split Conformal Calibration | `src/uncertainty/conformal.py`<br/>`scripts/run_sprint4_oof_calibration.py`<br/>`results/sprint4_oof_predictions.npz`<br/>`results/sprint4_calibration_results.json` | **Verified** | 25 default `W=30` LSTMs (5 disjoint engine folds × 5 seeds). Nested OOF 90% coverage: **48.2% → 89.8%**. Sprint 3 test (`lstm_fd001_mc.csv`) 90% coverage: **63.0% → 96.0%**. Separate 64/16/20 calibration split test coverage: **52.0% / 86.0% / 94.0%** at 50% / 80% / 90% nominal. |
| **DEL-4.2** | Renewal-Cost Model & Decision Rule Derivation | `src/decision/cost_policy.py`<br/>`reports/Report_4_CostAware_Decision_Support.md` | **Verified** | Renewal cost per operating cycle $\bar{c}(\pi) = \sum C_i / \sum U_i$ with 10-cycle MRO lead time. Renewal-adjusted threshold $\tau_{\text{renewal}}^* = 0.0054$ vs. myopic $0.100$ at illustrative 10× ratio. |
| **DEL-4.3** | Full Run-to-Failure Policy Simulation (5 Seeds, Nested CV) | `scripts/run_sprint4_policy_simulation.py`<br/>`results/sprint4_policy_results.json` | **Verified** | At 10× baseline ($C_{sched}=\$10\text{k}, C_{fail}=\$100\text{k}$): **Unc.-Aware (Cal $\sigma$)** = **$56.86 ± $3.21/cyc** (`0.4 ± 0.5` failures) vs. **RUL Threshold** = **$69.41 ± $18.56/cyc** (`3.0 ± 3.6` failures), **Fixed PM** = **$91.27/cyc**, **RTF** = **$484.71/cyc**, **Oracle** = **$50.94/cyc**. |
| **DEL-4.4** | Cost-Ratio & Wasted-Life Sensitivity Analysis | `results/sprint4_policy_results.json`<br/>`results/sprint4_charts/sensitivity_cost_ratio.png` | **Verified** | Swept $R \in [2, 50]$ and $C_{waste} \in [\$0, \$200]$/cyc. Calibrated Uncertainty-Aware beats Deterministic RUL Threshold at every ratio from **2× upward** (−$0.99/cyc at 2×, −$12.55/cyc at 10×, −$26.88/cyc at 20×, −$69.86/cyc at 50×). |
| **DEL-4.5** | Progress Report 4 (PDF & MD), 4 Charts & LinkedIn Post | `reports/Progress_Report_4.pdf`<br/>`reports/Report_4_CostAware_Decision_Support.md`<br/>`scripts/make_sprint4_report.py`<br/>`scripts/generate_sprint4_charts.py`<br/>`results/sprint4_charts/*.png`<br/>`reports/Sprint_4_LinkedIn_Post.md` | **Verified** | Branded PDF report with 4 multi-panel figures (reliability curve, policy bar chart, sensitivity curves, FD001 Unit 34 timeline) + separate LinkedIn post draft. |
| **DEL-4.6** | Production Engineering Foundations (API, Docker, Pytest, CI) | `api/main.py`<br/>`models/champion_lstm_w30/*`<br/>`scripts/benchmark_api.py`<br/>`results/api_latency_benchmark.json`<br/>`Dockerfile`, `docker-compose.yml`, `Makefile`<br/>`tests/test_pipeline.py`, `.github/workflows/ci.yml` | **Verified** | FastAPI `/health` & `/predict` live-tested (**3.97 ms mean, 4.52 ms p95** for 50 MC passes). **7/7 pytest tests pass** (zero-leakage split, metrics, conformal calibration, renewal-cost simulator, FastAPI endpoints). |
