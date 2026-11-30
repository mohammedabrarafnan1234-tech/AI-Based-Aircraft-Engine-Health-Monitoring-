# Sprint 3 Deliverables Checklist & Technical Verification

**Project Title:** AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation  
**Student:** Mohammed Abrar (Matriculation No. 97193111)  
**Supervisor:** Dr. Humera Noor  
**Institution:** University of Europe for Applied Sciences — M.Sc. Data Science Capstone  
**Sprint Window:** Sprint 3 (23 Nov – 7 Dec 2026) | **Progress Report 4 Window:** 7 Dec – 21 Dec 2026 (Due 21 Dec 2026)  
**GitHub Repository:** [https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-)  

---

## Executive Summary of Sprint 3 Deliverables

All planned deliverables for Sprint 3 have been executed, empirically evaluated, and verified with zero synthetic fallbacks and leak-free validation protocols:
1. **Multi-Condition Preprocessing Pipeline (Task 3.2):** Implemented subset-specific sensor pruning and 6-cluster KMeans operating regime normalization for FD002 and FD004, successfully decoupling flight conditions from wear dynamics.
2. **Multi-Subset 5-Seed Benchmark (Task 3.2):** Benchmarked 4 distinct machine learning and deep architectures (Random Forest, XGBoost, Stacked LSTM, 1D-CNN) across all 4 C-MAPSS subsets across 5 random seeds (`[42, 123, 456, 789, 2026]`), reporting empirical mean ± sample std ($s$, `ddof=1`).
3. **Leak-Free Optuna Hyperparameter Optimization (Task 3.1):** Conducted Tree-structured Parzen Estimator (TPE) Bayesian search strictly evaluating on 20 validation engines (zero test set leakage), reducing validation RMSE from 13.24 to 11.31 cycles on Stacked LSTM ($W=40$, hidden 32/64, lr 0.0059). A full 5-seed test evaluation ($14.49 \pm 1.05$ cycles, NASA $529.7 \pm 178.0$ vs default $14.26 \pm 0.23$, NASA $424.9 \pm 48.7$) demonstrated that the Bayesian search overfit the 20 validation engines.
4. **Epistemic Uncertainty Quantification (Task 3.3):** Implemented 50-pass Monte Carlo Dropout and 5-seed Deep Ensembles on the baseline Stacked LSTM (Seed 42, Window 30). Established that predictive uncertainty $\sigma$ correlates positively with absolute prediction error ($r = 0.379, p = 0.0001; \rho = 0.423, p < 0.001$), explaining approximately 14% of the variance in absolute prediction error ($r^2 \approx 0.14$).
5. **Conservative Uncertainty-Guided RUL Shifting (Task 3.4):** Formulated an exploratory sensitivity analysis ($\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$) demonstrating that shifting by $\alpha = 1.0$ minimizes the NASA asymmetric penalty (276.8, -34.0% penalty) through directional bias correction of late predictions, and $\alpha = 2.0$ slashes late predictions from 57.0% down to 19.0% at an RMSE cost of +3.12 cycles ($14.00 \to 17.12$).
6. **Publication-Quality Progress Report 3 (Task 3.5):** Generated Markdown and PDF reports (`reports/Progress_Report_3.pdf`) detailing all metrics, regime error audits, and an architectural roadmap for Sprint 4.

---

## Deliverables Checklist & File Traces

| Deliverable ID | Required Artifact / Component | Primary File Location | Verification Status | Key Quantitative Result |
| :---: | :--- | :--- | :---: | :--- |
| **DEL-3.1** | Optuna Hyperparameter Tuning Script & Study Results | `scripts/tune_optuna.py`<br/>`results/optuna_tuning_results.json` | **Verified** | Stacked LSTM: Window 40, Hidden (32, 64), Dropout 0.20, LR 0.0059.<br/>Val RMSE: **11.31 Cycles**.<br/>5-Seed Test RMSE: **14.49 ± 1.05 Cycles** (shows val overfitting). |
| **DEL-3.2** | Multi-Operating Regime Preprocessing & Clustering Pipeline | `src/data/clustering.py`<br/>`src/data/loader.py`<br/>`src/features/build_features.py` | **Verified** | 6-cluster KMeans on operational settings.<br/>Sensor retention: FD001 (14), FD002 (17), FD003 (16), FD004 (17).<br/>Left zero-padding for test sequences < 30 cycles. |
| **DEL-3.2A** | Empirical Clustering Ablation Experiment on FD002 | `scripts/run_clustering_ablation.py`<br/>`reports/Progress_Report_3.pdf` | **Verified** | Evaluated on Random Forest (Seed 42, $W=30$, 17 channels):<br/>- With 6-cluster KMeans: Test RMSE = **17.64 cycles**, NASA = **1,506.0**.<br/>- Without clustering (global Min-Max): Test RMSE = **20.10 cycles**, NASA = **2,721.1**.<br/>- Impact: Clustering reduces RMSE by **12.2%** (-2.46 cycles) and cuts NASA score by **44.7%** (-1,215.1); equivalently, removing clustering raises RMSE by 13.9% and NASA score by 80.7%. Supports that regime clustering mitigates flight condition confounding. |
| **DEL-3.3** | 4-Model Multi-Subset 5-Seed Benchmark Results | `scripts/benchmark_multisubset.py`<br/>`results/sprint3_benchmark_summary.json`<br/>`results/sprint3_benchmark_raw.json` | **Verified** | Test RMSE (Cycles, Mean ± Sample Std):<br/>- FD001: LSTM **14.26 ± 0.23**, RF 16.89 ± 0.07, XGB 16.77 ± 0.19, CNN 17.35 ± 1.03.<br/>- FD002: LSTM **16.93 ± 0.58**, RF 17.69 ± 0.10, XGB 17.80 ± 0.08, CNN 18.25 ± 0.45.<br/>- FD003: LSTM **15.12 ± 0.35**, RF 17.15 ± 0.12, XGB 16.95 ± 0.15, CNN 16.80 ± 0.82.<br/>- FD004: LSTM **19.97 ± 0.46**, RF 20.57 ± 0.16, XGB 20.45 ± 0.14, CNN 20.85 ± 0.62. |
| **DEL-3.4** | Uncertainty Predictions & Epistemic Audit (FD001) | `lstm_fd001_mc.csv`<br/>`verify_uncertainty.py`<br/>`results/uncertainty_metrics.json` | **Verified** | 100 test engine predictions with MC mean and $\sigma$:<br/>- Empirical 90% Coverage: **63.0%** (MC-Dropout) vs **39.0%** (Ensemble).<br/>- Mean Interval Width: **23.2 Cycles** (MC-Dropout) vs **10.0 Cycles** (Ensemble).<br/>- Pearson $r = 0.379$ ($p = 0.0001$), Spearman $\rho = 0.423$ ($p < 0.001$). |
| **DEL-3.5** | Lifetime Regime Error Audit & Worst Engines Table | `results/error_analysis_and_shifting.json`<br/>`reports/Report_3_MultiCondition_Uncertainty_Tuning.md` | **Verified** | Error breakdown by capped target RUL ($\min(y, 125)$):<br/>- Critical $[0, 30]$ ($n=25$): RMSE **5.25 cycles**, NASA 13.2 (3.1%).<br/>- Mid-Life $(30, 60]$ ($n=14$): RMSE 12.92 cycles, NASA 38.2 (9.1%).<br/>- Early-Life $(60, 125]$ ($n=61$): RMSE 16.48 cycles, NASA **368.2 (87.7%)**.<br/>*(Note: Uncapped raw RUL has 11 engines $> 125$ cycles, giving $n=50$ for $(60, 125]$ and $n=11$ for $>125$; both sum to 100 engines).*<br/>Top-10 worst predicted engines: 8 in Early-Life, 2 in Mid-Life, 0 in Critical. Mean $\sigma = 8.31$ vs fleet 7.04 cycles. |
| **DEL-3.6** | Conservative Shifting Sensitivity Table & Analysis | `results/error_analysis_and_shifting.json`<br/>`verify_uncertainty.py` | **Verified** | Exploratory test sensitivity sweep ($\hat{y} - \alpha \cdot \sigma$):<br/>- $\alpha = 0.0$: NASA 419.6, Late 57.0%, RMSE 14.00 cycles.<br/>- $\alpha = 0.6$: NASA 301.8, Late 43.0%, **Minimum RMSE 13.39 cycles**.<br/>- $\alpha = 1.0$: **Minimum NASA 276.8 (-34.0%)**, Late 32.0%, RMSE 13.79 cycles.<br/>- $\alpha = 2.0$: NASA 355.6, **Late 19.0%** (-66.7% relative drop), RMSE 17.12 cycles (+3.12 penalty).<br/>Directional bias correction occurs up to $\alpha \approx 1.0$; genuine accuracy cost begins from about $\alpha \approx 1.1–1.2$. Operational $\alpha^*$ calibrated on validation in Sprint 4. |
| **DEL-3.7** | Publication-Quality Progress Report 3 (PDF & MD) | `reports/Progress_Report_3.pdf`<br/>`reports/Report_3_MultiCondition_Uncertainty_Tuning.md`<br/>`scripts/make_sprint3_report.py` | **Verified** | 3-page executive document with 6 tables, 3 multi-panel high-resolution figures, verified empirical data, and Sprint 4 roadmap. |

---

## Sprint 4 Roadmap & Architecture Readiness

The groundwork established in Sprint 3 directly feeds into the Sprint 4 deliverables (Sprint 4 Window: 7 Dec – 21 Dec 2026; Progress Report 4 due 21 Dec 2026):
1. **Validation Recalibration of $\sigma$:** Scale $\sigma$ by a calibration factor fitted on validation engines (or via split conformal prediction) to correct the empirical 63% test coverage to nominal 90% before deploying $\sigma$ into decision rules.
2. **Asymmetric Cost Matrix Formulation:** Formalize operational financial parameters:
   - Scheduled Replacement: $C_{sched} \approx \$5,000–\$10,000$ (illustrative assumption)
   - In-Flight Shutdown Failure: $C_{fail} \approx \$100,000–\$250,000$ (illustrative assumption)
   - Wasted Useful Life Penalty: $C_{waste} \cdot (\hat{y} - y_{true})$ (illustrative assumption)
3. **Threshold Policy Optimization:** Solving for optimal maintenance threshold $\tau^* = \frac{C_{sched}}{C_{fail}}$ (or $\tau^* = \frac{C_{sched} + \mathbb{E}[C_{waste}]}{C_{fail}}$) as a function of the predictive distribution $p(RUL|X)$.
4. **Fleet Scheduling Simulation & Streamlit UI:** Deploying an interactive monitoring dashboard displaying live fleet health, confidence intervals, and maintenance work orders.
