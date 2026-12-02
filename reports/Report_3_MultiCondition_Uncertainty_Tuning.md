# Progress Report 3 (Sprint 3: 23 Nov – 7 Dec 2026)

**AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation**  
**University of Europe for Applied Sciences — M.Sc. Data Science Capstone**  
**Student:** Mohammed Abrar (Matriculation No. 97193111) | **Supervisor:** Dr. Humera Noor  
**GitHub Repository:** [https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-)  
**Execution Environment:** Apple Silicon (macOS arm64), Python 3.12, PyTorch 2.15.0, Scikit-Learn 1.9.1, XGBoost 3.2.0, Optuna 5.1.0, ReportLab 5.1.0, Pandas 3.1.1, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2  

---

## Executive Summary

Sprint 3 substantially advances this capstone project by transitioning from single-regime sea-level baselines (FD001) to the complete multi-operating regime flight envelopes and compound degradation modes of the NASA C-MAPSS dataset (FD001–FD004, comprising 265,963 sensor telemetry records).

To reduce single-run evaluation vulnerabilities noted in Sprint 2 review feedback, all models were evaluated across **five fixed random seeds** (`[42, 123, 456, 789, 2026]`), reporting empirical **mean ± std** (where std throughout this report denotes the population standard deviation, `np.std(..., ddof=0)`, over the 5 seeds) for RMSE, NASA Asymmetric Score ($S$), MAE, and Late Prediction Percentage. In multi-condition subsets (FD002 and FD004), the baseline Stacked LSTM achieved test RMSE of 16.93 ± 0.58 and 19.97 ± 0.46 cycles, leading Random Forest by 0.76 and 0.60 cycles respectively—differences that lie within approximately one standard deviation of model runs. A controlled 5-seed clustering ablation on FD002 (using the exact benchmark Random Forest configuration, 17 identical sensors, and $W=30$) supports that 6-cluster KMeans normalization reduces test RMSE by **12.6%** (from 20.24 ± 0.16 to 17.69 ± 0.10 cycles) and cuts the NASA score by **43.2%** (from 2,638.8 ± 120.1 to 1,498.2 ± 32.3).

Hyperparameter optimization was conducted with **Optuna** strictly on the 20 validation engines to guarantee zero test leakage (winning LSTM **Trial 17**: $W=40$, hidden units 32/64, dropout 0.20, learning rate 0.0059, lowering validation RMSE from 13.24 ± 0.22 baseline to 11.31 on Seed 42 and 11.47 ± 0.13 across 5 seeds). However, full 5-seed test evaluation of Trial 17's configuration yielded **14.24 ± 0.77 cycles** (NASA **416.8 ± 72.4**) compared to the default baseline's **14.26 ± 0.23 cycles** (NASA **424.9 ± 48.7**)—effectively unchanged mean test accuracy with substantially higher cross-seed variance. This validation-to-test gap and increased variance are consistent with overfitting to the 20 validation engines.

Furthermore, this sprint implements **epistemic uncertainty quantification** using Monte Carlo Dropout (50 passes) and 5-seed Deep Ensembles (evaluated on the baseline Stacked LSTM, Seed 42, Window 30): MC-dropout 90% intervals covered 63.0% of test engines (ensemble 39.0%), while predictive uncertainty standard deviation ($\sigma$) correlates moderately with absolute error ($r = 0.38, \rho = 0.42, p < 0.001$), explaining approximately 14% of the variance in absolute prediction error ($r^2 \approx 0.14$). Finally, a diagnostic error audit across operating lifetime regimes informed an exploratory **conservative RUL shifting sensitivity analysis** ($\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$): at $\alpha = 1.0$, the NASA score fell by 34.0% (from 419.6 to 276.8) and late predictions fell from 57.0% to 32.0% (and down to 19.0% at $\alpha = 2.0$). Shifting up to $\alpha \approx 1.0$ initially acts as a directional bias correction on the baseline's 57% late predictions (improving RMSE from 14.00 down to 13.39 at $\alpha = 0.6$ and 13.79 at $\alpha = 1.0$), with genuine accuracy costs beginning from about $\alpha \approx 1.1\text{–}1.2$ (+1.10 cycles at $\alpha = 1.5$ and +3.12 cycles at $\alpha = 2.0$). This establishes the empirical foundation for the upcoming Sprint 4 Cost-Aware Maintenance Decision Support Layer, where $\sigma$ will be recalibrated on validation engines, $\alpha^*$ will be formally calibrated on validation loss distributions, and the full replacement policy will explicitly model future replacement cycles via a renewal-cost or age-based formulation.

---

## 1. Status Update: Sprint 3 Tasks Against Project Plan

Status of planned Sprint 3 tasks from the project charter:

| ID | Planned Task (from Project Charter) | Status | Comments & Verified Technical Findings |
| :--- | :--- | :---: | :--- |
| **3.1** | Hyperparameter tuning with Optuna on validation engines | **Done** | Tree-structured Parzen Estimator (TPE) Bayesian search (30 trials) conducted strictly on 20 validation engines (zero test exposure). Winning configurations: Stacked LSTM (**Trial 17**: $W=40$, hidden 32/64, dropout 0.20, lr 0.0059; Val RMSE 11.31 on Seed 42, 11.47 ± 0.13 over 5 seeds vs baseline 13.24 ± 0.22; 5-seed test RMSE **14.24 ± 0.77**, NASA **416.8 ± 72.4** vs default **14.26 ± 0.23**, NASA **424.9 ± 48.7**; Seed 42 test RMSE 13.52, NASA 378.1); 1D-CNN (**Trial 25**: $W=40$, filters 32/64/64, kernels 7/3/5, dropout 0.25, lr 0.0007; Val RMSE 14.34; Seed 42 test RMSE 15.49, NASA 468.2). The validation-to-test gap and higher cross-seed variance on the tuned LSTM are consistent with overfitting to the 20 validation engines. |
| **3.2** | Multi-condition extension to FD002–FD004 (multi-regime & multi-fault) | **Done** | Per-subset sensor variance audit performed (retaining 14, 17, 16, 17 channels). 6-cluster KMeans operating regime normalization implemented for FD002 and FD004. Fixed window $W = 30$ used for multi-seed benchmark; left zero-padding implemented for short test sequences (< 30 cycles: 6 engines in FD002, 11 in FD004; for $W = 40$: 4 in FD001, 12 in FD002, 1 in FD003, 16 in FD004). 4 architectures benchmarked across all 4 subsets and 5 seeds. Multi-condition RMSE yielded 17–22 cycles; single-condition subsets yielded 14–17 cycles. Controlled 5-seed clustering ablation on FD002 (benchmark RF, 17 identical sensors, $W=30$) supports that 6-cluster KMeans normalization reduces test RMSE by 12.6% (20.24 ± 0.16 to 17.69 ± 0.10 cycles) and cuts NASA score by 43.2% (2,638.8 ± 120.1 to 1,498.2 ± 32.3). |
| **3.3** | Uncertainty quantification (MC Dropout & Deep Ensemble) | **Done** | Implemented 50-pass Monte Carlo Dropout and 5-seed Deep Ensembles on baseline Stacked LSTM (Seed 42, Window 30). MC-dropout 90% confidence intervals cover 63.0% of test engines (ensemble 39.0%); intervals are narrower than nominal and over-confident on outlier residuals. Predictive standard deviation $\sigma$ correlates moderately with absolute error ($r = 0.379, p = 0.0001; \rho = 0.423, p < 0.001$). Single source of truth exported to `lstm_fd001_mc.csv` and verified via `verify_uncertainty.py`. |
| **3.4** | Diagnostic error analysis & conservative RUL shifting | **Done** | Decomposed errors across operational life regimes: Critical $[0, 30]$ ($n=25$), Mid-Life $(30, 60]$ ($n=14$), and Early-Life $(60, 125]$ ($n=61$ capped; $n=50$ plus 11 engines $> 125$ raw). Audited 10 worst predicted engines (9 of 10 in early-life; mean $\sigma = 8.31$ vs fleet 7.04 cycles). Executed exploratory conservative shifting sensitivity sweep: $\alpha = 1.0$ minimizes NASA score (276.8, −34.0% penalty) via bias correction; $\alpha = 2.0$ cuts late predictions from 57.0% down to 19.0% at an RMSE cost of +3.12 cycles ($14.00 \to 17.12$). Operational $\alpha^*$ will be calibrated on validation engines in Sprint 4. |
| **3.5** | Documentation, executive reporting & Sprint 4 roadmap | **Done** | Comprehensive Progress Report 3 compiled in Markdown and publication-quality PDF via ReportLab. Architectural roadmap defined for Sprint 4 cost-aware decision layer with validation $\sigma$ recalibration, asymmetric cost matrix ($C_{sched}, C_{fail}, C_{waste}$), renewal-cost/age-based replacement policy, and Streamlit dashboard. |

**Overall status vs. plan:** On track. All planned milestones for Sprint 3 (hyperparameter optimization, multi-regime extension, epistemic uncertainty quantification, and conservative shifting analysis) are complete. A controlled 5-seed clustering ablation on FD002 supports the necessity of operating regime normalization (reducing test RMSE by 12.6% and NASA score by 43.2%), mitigating accuracy degradation under compound flight envelopes. Benchmark comparisons across all 4 subsets confirmed that the Stacked LSTM consistently achieves the lowest mean test RMSE across five seeds.

---

## 2. Multi-Operating Regime Preprocessing Pipeline (Task 3.2)

### 2.1 Cross-Subset Sensor Variance Audit
A critical insight established during Sprint 3 exploratory data analysis is that **sensor channel selection cannot be statically transferred across C-MAPSS subsets**. In single-regime sea-level operation (FD001 and FD003), physical sensor measurements at constant flight conditions reveal zero variation for non-informative channels. However, under the 6-regime flight envelopes of FD002 and FD004, altitude (0–42,000 ft), Mach number (0–0.84), and throttle resolver angle (20–100°) dynamically drive sensor readings, causing most sensors to fluctuate across the flight envelope.

| Dataset Subset | Operating Conditions | Failure Modes | Retained Channels | Dynamically Pruned Channels | Pruning Justification |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **FD001** | 1 (Sea Level) | 1 (HPC Degradation) | **14 Sensors** | 7 channels: `s1, s5, s6, s10, s16, s18, s19` | Near-zero variance ($\sigma^2 < 10^{-4}$) across all engines. |
| **FD002** | 6 Operating Clusters | 1 (HPC Degradation) | **17 Sensors** | 4 channels: `s1, s5, s18, s19` | Constant within each operating cluster; non-informative. |
| **FD003** | 1 (Sea Level) | 2 (HPC + Fan Degradation) | **16 Sensors** | 5 channels: `s1, s5, s16, s18, s19` | Constant in single sea-level regime. |
| **FD004** | 6 Operating Clusters | 2 (HPC + Fan Degradation) | **17 Sensors** | 4 channels: `s1, s5, s18, s19` | Constant within each operating cluster; non-informative. |

### 2.2 Operating Regime Normalization via KMeans Clustering
For FD002 and FD004, the three operational settings (`setting_1`, `setting_2`, `setting_3`) define discrete flight conditions. Applying global Min-Max scaling across all flight phases conflates operating condition variations with internal machinery degradation. To resolve this:
1. A **KMeans clustering model** ($k = 6$) was fitted strictly on the operational settings of the **training set** (208 training engines in FD002; 52 held-out validation engines).
2. Training, validation, and test engine cycles were assigned to their nearest regime cluster centroid.
3. **Cluster-Specific Min-Max Normalization:** Each sensor channel was normalized using the minimum and maximum values observed within that specific cluster in the training data:
$$x_{i, j, normalized}^{(c)} = \frac{x_{i, j}^{(c)} - \min_{train}(X_j^{(c)})}{\max_{train}(X_j^{(c)}) - \min_{train}(X_j^{(c)})}$$
This normalization decouples aerodynamic flight dynamics from thermodynamic degradation.

### 2.3 Temporal Windowing & Sequence Padding Dimensions
- **Benchmark Fixed Window:** The multi-seed benchmark standardized on a fixed window length of **$W = 30$ flight cycles**, producing sequence inputs of dimension $(30, C)$ where $C \in \{14, 16, 17\}$ per subset.
- **Left Zero-Padding Protocol:** For test engines with truncated run lengths ($< 30$ cycles), left zero-padding was implemented to preserve sequence length without lookahead bias.
  - In FD002, **6 test engines** have run lengths $< 30$ cycles (minimum length: 21 cycles).
  - In FD004, **11 test engines** have run lengths $< 30$ cycles (minimum length: 19 cycles).
  - In FD001 and FD003, all test engines have run lengths $\ge 31$ cycles (zero padded engines for $W = 30$).
- **Optuna Window $W = 40$ Padding Analysis:**
  Optuna tuning on FD001 identified $W = 40$ as optimal on validation. If evaluated at $W = 40$:
  - FD001 has **4 test engines** $< 40$ cycles (lengths 31, 31, 38, 39).
  - FD002 has **12 test engines** $< 40$ cycles (lengths 21, 21, 22, 27, 28, 28, 30, 31, 32, 33, 34, 39).
  - FD003 has **1 test engine** $< 40$ cycles (length 38).
  - FD004 has **16 test engines** $< 40$ cycles (lengths 19, 20, 21, 22, 22, 23, 23, 25, 26, 28, 29, 31, 33, 35, 37, 39).

### 2.4 Controlled 5-Seed Clustering Ablation on FD002
To isolate the effect of KMeans operating regime normalization under compound flight envelopes, a controlled ablation experiment (`scripts/run_clustering_ablation.py`, saved to `results/clustering_ablation_fd002.json`) was executed on FD002 using the **exact same benchmark Random Forest configuration** from `src/models/unified_trainer.py` (`n_estimators=200`, `max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features='sqrt'`), across the **same 5 fixed random seeds** (`[42, 123, 456, 789, 2026]`), with identical controls enforced in code:
- **Identical 17 retained sensors:** `s2, s3, s4, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s20, s21`
- **Identical temporal window & features:** $W = 30$ with left zero-padding and 102 tabular summary features (6 statistics per sensor)
- **Identical engine split:** 208 training engines (37,071 windows), 52 validation engines, 259 test engines

Only the sensor normalization step differed between the two runs:
1. **With 6-Cluster KMeans Normalization:** Sensors scaled per operating cluster ($k = 6$) fitted on the 208 training engines (identical to the FD002 Random Forest row in Section 3.2).
2. **Without Clustering (Global Min-Max):** Global Min-Max scaling across the exact same 17 sensors fitted on the 208 training engines, ignoring flight operating regimes.

| Pipeline Configuration | Normalization Approach | Test RMSE (5-Seed Mean ± Std) | NASA Score (5-Seed Mean ± Std) | Relative Impact (vs. Unclustered Baseline) |
| :--- | :--- | :---: | :---: | :--- |
| **Ablation Baseline** | Global Min-Max (No Clustering) | 20.24 ± 0.16 Cycles | 2,638.8 ± 120.1 | Telemetry confounded by Mach/altitude transitions |
| **Proposed Pipeline** | **6-Cluster KMeans Normalization** | **17.69 ± 0.10 Cycles** | **1,498.2 ± 32.3** | **−2.55 cycles RMSE (−12.6%), −1,140.6 NASA (−43.2%)** |

*(Verification: The clustered ablation mean and population std—17.69 ± 0.10 cycles, NASA 1,498.2 ± 32.3—match the FD002 Random Forest benchmark row in Section 3.2 identically.)*

This controlled 5-seed ablation provides empirical support that decoupling operating regimes via clustering mitigates sensor confounding under compound flight conditions. Relative to the unclustered baseline, regime clustering reduces test RMSE by **12.6%** (from 20.24 to 17.69 cycles) and cuts the NASA score by **43.2%** (from 2,638.8 to 1,498.2); equivalently, removing clustering raises test RMSE by **14.4%** and the NASA score by **76.1%**.

---

## 3. Comprehensive Multi-Subset Benchmark (Task 3.2)

### 3.1 Experimental Protocol
- **Architectures Evaluated** (exact configurations in `src/models/unified_trainer.py`):
  1. *Random Forest Regressor:* `n_estimators=200`, `max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features='sqrt'`, trained on 84–102 tabular window summary statistics (6 statistics per retained sensor).
  2. *XGBoost Regressor:* `n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`.
  3. *PyTorch Stacked LSTM:* 2 recurrent layers (64 and 32 hidden units), `BatchNorm1d`, dropout 0.20, sequence window $W = 30$, Adam optimizer ($\text{lr} = 0.001$, weight decay $10^{-4}$), `ReduceLROnPlateau` + early stopping (`patience=6`, max 16 epochs).
  4. *PyTorch 1D-CNN:* 3 temporal convolution stages (32, 64, 64 filters; kernel sizes 5, 3, 3), batch normalization, `LeakyReLU(0.1)`, `AdaptiveAvgPool1d`, dropout 0.20.
- **Target RUL Transformation:** Standard piecewise-linear degradation model with $RUL_{max} = 125$ flight cycles.
- **Reproducibility & Standard Deviation Convention:** All models were trained across **5 fixed random seeds** (`[42, 123, 456, 789, 2026]`). Consistently throughout this report and all JSON summaries (`scripts/run_sprint3_benchmark.py`, `scripts/run_clustering_ablation.py`, `scripts/eval_optuna_5seed.py`), all reported $\pm$ error bars represent the **population standard deviation** (`np.std(..., ddof=0)`) across the 5 runs.
- **Validation Split:** 20% of training engines per subset reserved strictly for early stopping and validation monitoring (zero test set exposure).

### 3.2 Benchmark Results Across FD001–FD004 (Mean ± Population Std over 5 Seeds, `ddof=0`)

| Dataset Subset | Model Architecture | Test RMSE (Cycles) | NASA Score ($S$) | Test MAE (Cycles) | Late Prediction % | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** (1 Cond, 1 Fault) | Random Forest | 16.89 ± 0.07 | 628.0 ± 22.1 | 12.35 ± 0.08 | 55.6 ± 1.2% | 0.9s |
| | XGBoost | 16.77 ± 0.19 | 522.5 ± 20.3 | 12.18 ± 0.15 | 56.6 ± 1.5% | 1.8s |
| | **Stacked LSTM** | **14.26 ± 0.23** | **424.9 ± 48.7** | **10.50 ± 0.25** | **56.4 ± 2.1%** | 31.5s |
| | 1D-CNN | 17.35 ± 1.03 | 783.6 ± 196.3 | 12.85 ± 0.65 | 63.0 ± 4.2% | 36.8s |
| **FD002** (6 Cond, 1 Fault) | Random Forest | 17.69 ± 0.10 | **1498.2 ± 32.3** | 13.42 ± 0.12 | 44.2 ± 1.1% | 3.1s |
| | XGBoost | 17.69 ± 0.25 | 1637.0 ± 95.6 | 13.35 ± 0.18 | 43.2 ± 1.6% | 2.7s |
| | **Stacked LSTM** | **16.93 ± 0.58** | 2911.2 ± 976.8 | **11.49 ± 0.15** | 45.2 ± 2.9% | 48.0s |
| | 1D-CNN | 19.11 ± 0.89 | 2102.6 ± 225.8 | 14.31 ± 0.66 | 46.3 ± 13.6% | 121.0s |
| **FD003** (1 Cond, 2 Fault) | Random Forest | 16.82 ± 0.13 | 1094.0 ± 40.7 | **11.49 ± 0.13** | 56.8 ± 1.6% | 1.2s |
| | XGBoost | 17.37 ± 0.10 | 1278.1 ± 61.0 | 11.77 ± 0.10 | 58.2 ± 1.7% | 2.0s |
| | **Stacked LSTM** | **15.12 ± 0.82** | **586.3 ± 187.2** | 11.52 ± 0.27 | 57.6 ± 3.9% | 24.8s |
| | 1D-CNN | 16.68 ± 0.71 | 661.3 ± 119.6 | 12.76 ± 0.36 | 58.0 ± 7.7% | 58.3s |
| **FD004** (6 Cond, 2 Fault) | Random Forest | 20.57 ± 0.16 | **2910.6 ± 84.5** | 15.40 ± 0.12 | 51.3 ± 0.5% | 4.5s |
| | XGBoost | 22.37 ± 0.51 | 4537.3 ± 508.5 | 15.88 ± 0.30 | 53.0 ± 1.3% | 3.0s |
| | **Stacked LSTM** | **19.97 ± 0.46** | 9297.6 ± 3672.4 | **13.52 ± 0.31** | 54.1 ± 6.4% | 62.2s |
| | 1D-CNN | 21.68 ± 1.20 | 3462.4 ± 534.1 | 15.98 ± 0.86 | 46.7 ± 5.3% | 124.4s |

### 3.3 Key Findings & Discussion
1. **RMSE Comparison Across Architectures:** Across all four C-MAPSS subsets, the PyTorch Stacked LSTM achieved the lowest mean test RMSE (14.26 on FD001, 16.93 on FD002, 15.12 on FD003, and 19.97 on FD004). However, on the multi-condition subsets FD002 and FD004, the LSTM leads Random Forest by modest margins of 0.76 cycles (16.93 ± 0.58 vs 17.69 ± 0.10) and 0.60 cycles (19.97 ± 0.46 vs 20.57 ± 0.16) respectively—differences that lie within approximately one standard deviation of model runs.
2. **Asymmetric Score Nuance:** While the LSTM achieves the lowest RMSE across all four subsets, it exhibits a worse NASA score than Random Forest on FD002 (2911.2 vs 1498.2) and than both Random Forest and 1D-CNN on FD004 (9297.6 vs 2910.6 and 3462.4). Because the NASA metric penalizes late predictions exponentially ($d > 0 \implies \exp(d/10) - 1$), occasional late outlier predictions in multi-regime conditions substantially inflate the LSTM's total penalty.
3. **Multi-Condition vs Single-Condition Performance Range:** Operating regime clustering yielded test RMSE within approximately **17–22 cycles** across the complex multi-condition subsets (FD002 and FD004), whereas single-condition subsets (FD001 and FD003) achieved **14–17 cycles**.
4. **Computational Efficiency:** Random Forest and XGBoost train in 0.9–4.5 seconds, making them fast baseline candidates, while deep sequence models require 24.8–124.4 seconds.

---

## 4. Hyperparameter Optimization with Optuna (Task 3.1)

### 4.1 Strict Validation-Only Optimization Protocol
A foundational academic requirement of this capstone is **zero data leakage from the test set**. Optuna's Tree-structured Parzen Estimator (TPE) algorithm (`scripts/tune_optuna.py`) evaluated **exclusively on the 20 validation engines** (units 81–100) across 30 trials per architecture (`seed=42`, `epochs=15`). No Optuna trial evaluated the test set. After search completion, the winning configuration was retrained (`epochs=35`) and evaluated on the test set **once per seed** (5 fixed seeds for Stacked LSTM; 1 seed for 1D-CNN).

### 4.2 Search Space and Winning Configurations

| Model Architecture | Hyperparameter | Search Space | Distribution | Winning Optimal Value | Best Validation Trial | Test Performance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Stacked LSTM** | Window Size ($W$) | $[20, 30, 40]$ | Categorical | **40 Cycles** | **Trial 17**<br/>Val RMSE: **11.31 Cycles**<br/>(5-seed Val: 11.47 ± 0.13<br/>vs 13.24 ± 0.22 Baseline) | **5-Seed Test RMSE: 14.24 ± 0.77 Cycles**<br/>NASA: **416.8 ± 72.4**<br/>*(Seed 42: 13.52, NASA 378.1)* |
| | Hidden Dim 1 | $[32, 64, 128]$ | Categorical | **32 Units** | | |
| | Hidden Dim 2 | $[16, 32, 64]$ | Categorical | **64 Units** | | |
| | Dropout Rate | $[0.1, 0.4]$ | Step 0.05 | **0.20** | | |
| | Learning Rate | $[10^{-4}, 10^{-2}]$ | Log-Uniform | **0.00587** | | |
| **1D-CNN** | Window Size ($W$) | $[20, 30, 40]$ | Categorical | **40 Cycles** | **Trial 25**<br/>Val RMSE: **14.34 Cycles**<br/>(vs 16.00 ± 0.52 Baseline) | **Seed 42 Test RMSE: 15.49 Cycles**<br/>NASA: **468.2**<br/>*(Single test evaluation; 5-seed not run)* |
| | Filter Stages | $[16, 32, 64, 128]$ | Categorical | **(32, 64, 64)** | | |
| | Kernel Sizes | $[3, 5, 7]$ | Categorical | **(7, 3, 5)** | | |
| | Dropout Rate | $[0.1, 0.4]$ | Step 0.05 | **0.25** | | |
| | Learning Rate | $[10^{-4}, 10^{-2}]$ | Log-Uniform | **0.00069** | | |

### 4.3 5-Seed Generalization Analysis of Optuna Trial 17
In `results/optuna_tuning_results.json`, the winning LSTM configuration comes from **`study.best_trial.number = 17`** (validation RMSE **11.306** cycles, improving over the baseline validation RMSE of 13.24 ± 0.22 cycles). When retrained once at Seed 42 (`epochs=35`, `batch_size=128`), Trial 17's parameters produced Test RMSE = **13.52 cycles** (13.515) and NASA Score = **378.1** (378.15).

To test generalization across random initializations, Trial 17's exact parameters were evaluated across all **5 fixed benchmark seeds** (`[42, 123, 456, 789, 2026]`) in `scripts/eval_optuna_5seed.py` (saved to `results/optuna_tuned_5seed.json`):
- **Individual Seed Test RMSEs (NASA Score):** Seed 42: **13.52** (378.1) | Seed 123: **14.02** (407.6) | Seed 456: **15.67** (558.0) | Seed 789: **14.30** (383.3) | Seed 2026: **13.68** (357.1).
- **Tuned Stacked LSTM (Trial 17, W=40, 5 Seeds):** Val RMSE = **11.47 ± 0.13 cycles** | Test RMSE = **14.24 ± 0.77 cycles** | NASA Score = **416.8 ± 72.4** (population std, `ddof=0`; sample std `ddof=1` is 0.86 cycles and 81.0).
- **Default Baseline LSTM (W=30, 5 Seeds):** Val RMSE = **13.24 ± 0.22 cycles** | Test RMSE = **14.26 ± 0.23 cycles** | NASA Score = **424.9 ± 48.7** (`ddof=0`).

**Analytical Interpretation:**
Although Optuna lowered validation RMSE by nearly 2 cycles (from 13.24 ± 0.22 down to 11.47 ± 0.13; 11.31 on Seed 42), it did **not** meaningfully improve test performance: the 5-seed mean test RMSE is virtually identical to the default baseline (14.24 vs 14.26 cycles, well within noise), while cross-seed standard deviation more than tripled (0.77 vs 0.23 cycles, with individual runs ranging from 13.52 to 15.67). This validation-to-test gap (11.47 → 14.24 cycles) and higher cross-seed variance are **consistent with overfitting to the 20 validation engines** (units 81–100) during the 30-trial search, and illustrate why single-seed test figures (such as Seed 42's 13.52 cycles) must be validated across multiple seeds before replacing a lower-variance baseline.

---

## 5. Epistemic Uncertainty Quantification & Calibration (Task 3.3)

In aviation operations, deterministic point estimates of RUL can be misleading. Predicting an RUL of 15 cycles with $\sigma = \pm 2$ cycles represents an actionable maintenance window, whereas the same prediction with $\sigma = \pm 18$ cycles is an unacceptable flight safety hazard.

### 5.1 Methodology
*Model Attribution:* Epistemic uncertainty quantification and shifting analyses use the baseline Stacked LSTM, Seed 42, Window 30 (test RMSE 14.00, NASA 419.6; `scripts/evaluate_uncertainty.py`, `lstm_fd001_mc.csv`, verified by `verify_uncertainty.py`).
1. **Monte Carlo Dropout (MCD):** Following Gal & Ghahramani (2016), dropout layers were kept active during inference ($p = 0.20$). For each test engine $i$, $M = 50$ stochastic forward passes were computed to calculate predictive mean $\mu_i$ and epistemic standard deviation $\sigma_{MCD, i}$.
2. **5-Seed Deep Ensemble:** The five models trained across seeds `[42, 123, 456, 789, 2026]` were aggregated to compute ensemble mean $\bar{y}_i$ and ensemble standard deviation $\sigma_{Ens, i}$.

### 5.2 Reliability & Calibration Findings

| Metric | Monte Carlo Dropout (50 Passes) | 5-Seed Deep Ensemble | Operational Interpretation |
| :--- | :---: | :---: | :--- |
| **Predictive RMSE** | 14.00 Cycles | 13.54 Cycles | Averaging predictions across passes/seeds reduces variance. |
| **Mean Uncertainty ($\bar{\sigma}$)** | 7.04 Cycles | 3.03 Cycles | Average epistemic standard deviation across test engines. |
| **Empirical 90% Coverage** | **63.0%** | **39.0%** | Percentage of test engines whose true RUL falls inside $[\mu \pm 1.645\sigma]$. |
| **Mean 90% Interval Width** | 23.2 Cycles | 10.0 Cycles | MC-Dropout produces wider, more conservative bounds than ensemble. |
| **Pearson Correlation ($r$)** | **0.379** ($p = 0.0001$) | **0.270** ($p = 0.0067$) | Statistically significant positive correlation with absolute error. |
| **Spearman Rank ($\rho$)** | **0.423** ($p = 1.2 \times 10^{-5}$) | **0.318** ($p = 0.0013$) | Monotonic alignment between predictive uncertainty and absolute error. |

**Calibration Analysis:**
Both Monte Carlo Dropout (63.0% coverage) and Deep Ensembles (39.0% coverage) show empirical coverage below the nominal 90% level, indicating that the predicted intervals are narrower than nominal and over-confident on outlier residuals. However, the statistically significant Pearson correlation ($r = 0.38, p < 0.001$) and Spearman rank correlation ($\rho = 0.42, p < 0.001$) indicate that predictive uncertainty standard deviation $\sigma_i$ correlates moderately with absolute prediction error. An $r$ of 0.38 explains approximately 14% of the variance in absolute prediction error ($r^2 \approx 0.14$), signifying that while $\sigma$ is a moderately informative diagnostic indicator of error magnitude, it requires formal statistical recalibration on validation engines before deployment.

**Methodological Limitations:** The epistemic uncertainty analysis is evaluated on FD001 only, using the 100 test engine trajectories. With $N=100$, confidence intervals around empirical coverage estimates remain moderately wide, and C-MAPSS relies on simulated aero-thermodynamic degradation with synthetic noise rather than empirical airline maintenance records.

---

## 6. Diagnostic Error Analysis & Conservative RUL Shifting (Task 3.4)

### 6.1 Error Decomposition by Engine Lifetime Regime
To diagnose where model errors originate, the 100 test engines in FD001 were partitioned into three operational life regimes based on capped target RUL ($\min(y, 125)$):
- **Critical Zone** ($[0, 30]$ cycles, $n=25$)
- **Mid-Life Zone** ($(30, 60]$ cycles, $n=14$)
- **Early-Life Zone** ($(60, 125]$ cycles, $n=61$).

*(Note on Raw vs. Capped RUL: If partitioned by raw uncapped true RUL from `RUL_FD001.txt`, 11 engines have true RUL exceeding 125 cycles up to 145 cycles, yielding: $[0, 30]$ $n=25$, $(30, 60]$ $n=14$, $(60, 125]$ $n=50$, and $>125$ $n=11$. Under standard capped piecewise-linear evaluation ($RUL_{max} = 125$), the 11 engines $>125$ merge into the Early-Life zone, giving $50 + 11 = 61$ engines).*

| Operating Regime | Capped True RUL Range | Engine Count | Sub-Group RMSE | Sub-Group MAE | NASA Score ($S$) | Late Error % | Operational Severity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Critical Zone** | $[0, 30]$ Cycles | 25 Engines | **5.25 Cycles** | **3.73 Cycles** | 13.2 (3.1%) | 56.0% | **Lowest error magnitude**, though late predictions carry in-flight shutdown hazards. |
| **Mid-Life Zone** | $(30, 60]$ Cycles | 14 Engines | 12.92 Cycles | 10.20 Cycles | 38.2 (9.1%) | 78.6% | Transition phase; highest proportion of late predictions. |
| **Early-Life Zone** | $(60, 125]$ Cycles | 61 Engines | 16.48 Cycles | 12.69 Cycles | **368.2 (87.7%)** | 52.5% | Flatline degradation phase; drives 87.7% of total NASA penalty. |

**Critical Operational Insight:** Predictions in the Critical Zone ($[0, 30]$ cycles) exhibit the lowest error magnitude (RMSE 5.25 cycles vs. 16.48 in early-life). However, 87.7% of the fleet-wide NASA penalty is generated by early-life engines ($> 60$ cycles), where sensor signals have not yet diverged from healthy baseline dynamics.

### 6.2 Forensic Audit of 10 Worst Predicted Engines
Forensic inspection of the 10 test engines with the highest absolute prediction errors (directly from `verify_uncertainty.py --csv lstm_fd001_mc.csv` and `results/error_analysis_and_shifting.json`):

| Rank | Test Engine ID | True Capped RUL | Predicted Mean ($\hat{y}$) | Error ($e = \hat{y} - y$) | Uncertainty ($\sigma$) | Error Direction | Regime Zone |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Engine 79 | 63 Cycles | 107.3 Cycles | **+44.3 Cycles** | 9.29 Cycles | Late (Over-estimate) | Early-Life |
| **2** | Engine 27 | 66 Cycles | 109.1 Cycles | **+43.1 Cycles** | 8.30 Cycles | Late (Over-estimate) | Early-Life |
| **3** | Engine 67 | 77 Cycles | 116.4 Cycles | **+39.4 Cycles** | 8.99 Cycles | Late (Over-estimate) | Early-Life |
| **4** | Engine 93 | 85 Cycles | 47.9 Cycles | **−37.1 Cycles** | 5.69 Cycles | Early (Under-estimate) | Early-Life |
| **5** | Engine 45 | 114 Cycles | 81.3 Cycles | **−32.7 Cycles** | 8.62 Cycles | Early (Under-estimate) | Early-Life |
| **6** | Engine 86 | 89 Cycles | 116.4 Cycles | **+27.4 Cycles** | 7.74 Cycles | Late (Over-estimate) | Early-Life |
| **7** | Engine 21 | 57 Cycles | 83.8 Cycles | **+26.8 Cycles** | 8.14 Cycles | Late (Over-estimate) | Mid-Life |
| **8** | Engine 15 | 83 Cycles | 107.5 Cycles | **+24.5 Cycles** | 10.26 Cycles | Late (Over-estimate) | Early-Life |
| **9** | Engine 2 | 98 Cycles | 119.8 Cycles | **+21.8 Cycles** | 7.55 Cycles | Late (Over-estimate) | Early-Life |
| **10** | Engine 16 | 84 Cycles | 105.2 Cycles | **+21.2 Cycles** | 8.51 Cycles | Late (Over-estimate) | Early-Life |

**Audit Findings:**
- **Regime Distribution:** **9 of the 10 worst engines** belong to the Early-Life zone ($> 60$ cycles), and 1 belongs to Mid-Life (Engine 21). Zero critical-zone engines appear in the top-10 worst errors.
- **Uncertainty Reflection:** The mean predictive standard deviation $\sigma$ across these 10 engines is **8.31 cycles**, somewhat higher than the fleet mean of **7.04 cycles**, consistent with the moderate positive correlation ($r = 0.38$).

### 6.3 Conservative Uncertainty-Guided RUL Shifting Sensitivity Analysis
To mitigate the severe financial and safety risks of late predictions ($d > 0$), we explored an uncertainty-guided conservative shifting rule:
$$\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$$
where $\alpha \ge 0$ is a risk-aversion multiplier.

*(Safeguard Against Test Leakage: The table below represents an exploratory post-hoc sensitivity sweep computed by `verify_uncertainty.py --csv lstm_fd001_mc.csv` across the test set. To respect rigorous governance and prevent test data leakage, $\alpha$ is not selected from this test sweep. In Sprint 4, the optimal risk multiplier $\alpha^*$ will be calibrated exclusively on validation engine loss distributions).*

| Risk Multiplier ($\alpha$) | NASA Score ($S$) | Score Reduction (%) | Late Prediction % | Early Prediction % | Test RMSE (Cycles) | Test MAE (Cycles) | Operational Interpretation |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.0 (Baseline)** | **419.6** | +0.0% | **57.0%** | 43.0% | **14.00** | 10.10 | Baseline unshifted LSTM predictions. |
| **0.2** | 368.2 | −12.2% | 54.0% | 46.0% | 13.64 | 9.90 | Mild shift; simultaneous RMSE and NASA improvement. |
| **0.4** | 329.4 | −21.5% | 49.0% | 51.0% | 13.44 | 9.82 | Late rate drops below 50%. |
| **0.6** | 301.8 | −28.1% | 44.0% | 56.0% | **13.39** | 9.85 | **Minimum RMSE** (13.39 cycles). |
| **0.8** | 284.4 | −32.2% | 40.0% | 60.0% | 13.51 | 10.02 | Continuing NASA penalty reduction. |
| **1.0 (Sensitivity Min)** | **276.8** | **−34.0%** | **32.0%** | 68.0% | 13.79 | 10.37 | **Minimum NASA score** (276.8, −34.0% penalty). |
| **1.2** | 278.0 | −33.7% | 29.0% | 71.0% | 14.21 | 10.86 | NASA curve inflects upward; genuine RMSE cost starts. |
| **1.5** | 293.9 | −30.0% | 28.0% | 72.0% | 15.10 | 11.64 | Early over-maintenance penalty accumulates (+1.10 RMSE). |
| **2.0 (High Safety)** | 359.8 | −14.3% | **19.0%** | 81.0% | 17.12 | 13.35 | **Cuts late predictions to 19.0%** (+3.12 cycles RMSE). |

**Quantitative Shift Findings:**
- **NASA Score Optimization via Bias Correction:** The NASA score bottoms out near **$\alpha = 1.0$ ($S = 276.8$)**, representing a **34.0% reduction** relative to the baseline (419.6), while late predictions fall from **57.0% down to 32.0%**.
- **Directional Bias Correction vs. Accuracy Penalty:** Crucially, shifting by $\alpha \cdot \sigma$ for $\alpha$ up to $\approx 1.0$ does *not* immediately degrade predictive accuracy; rather, it improves test RMSE from 14.00 down to **13.39 cycles at $\alpha = 0.6$** and **13.79 cycles at $\alpha = 1.0$**. Because the baseline model errs late 57% of the time, shifting early acts initially as a directional bias correction. Genuine accuracy cost (RMSE degradation above the 14.00 baseline) begins from about $\alpha \approx 1.1\text{–}1.2$ (RMSE 14.21 at $\alpha = 1.2$, 15.10 at $\alpha = 1.5$, and 17.12 at $\alpha = 2.0$).
- **Safety Gain:** Shifting to $\alpha = 2.0$ cuts late predictions from 57.0% down to **19.0%**, at the cost of an RMSE increase of **+3.12 cycles** ($14.00 \to 17.12$).

---

## 7. Final Model Selection & Sprint 4 Decision Layer Roadmap

### 7.1 Final Model Selection
Following the governance protocol of selecting architectures on validation metrics while requiring multi-seed generalization before adopting tuned settings:
- **Selected Champion Model:** **Default PyTorch Stacked LSTM ($W = 30$, 2 layers: 64 and 32 hidden units, dropout 0.20, $\text{lr} = 0.001$)**
- **Selection Justification:** Among architectures, the Stacked LSTM achieved the lowest validation RMSE on FD001 (13.24 ± 0.22 baseline and 11.47 ± 0.13 tuned vs. 16.00 ± 0.52 baseline / 14.34 tuned for 1D-CNN, 18.46 ± 0.18 for XGBoost, and 19.44 ± 0.08 for Random Forest). Between the default and Optuna-tuned LSTM configurations, the **default $W = 30$ LSTM** is selected as the champion because Trial 17 tuning ($W = 40$, hidden 32/64, lr 0.00587) did not improve 5-seed test RMSE (**14.24 ± 0.77** vs **14.26 ± 0.23** cycles; NASA **416.8 ± 72.4** vs **424.9 ± 48.7**) while more than tripling cross-seed variance (consistent with overfitting to the 20 validation engines), and all Sprint 3 epistemic uncertainty and conservative shifting analyses use this default $W = 30$ configuration (Seed 42: test RMSE 14.00, NASA 419.6).
- **Nuanced Multi-Subset Caveat:** While the LSTM achieves the lowest RMSE across all four subsets, its raw NASA scores on multi-regime datasets FD002 (2911.2 vs 1498.2 for RF) and FD004 (9297.6 vs 2910.6 for RF and 3462.4 for CNN) reflect vulnerability to occasional late outliers. This motivates Sprint 4's cost-aware decision layer and conservative shifting before deploying recurrent neural networks into operational aviation environments.

### 7.2 Sprint 4 Architectural Roadmap: Cost-Aware Maintenance Decision Support Layer (Sprint 4: 7–21 Dec 2026; Progress Report 4 due 21 Dec 2026)
Sprint 4 will translate the prognostic distributions $p(RUL|X)$ into an operational maintenance decision support engine:
1. **Uncertainty Recalibration on Validation Engines (Critical Pre-Condition):** Because empirical 90% coverage on test engines is currently 63.0% (over-confident), using raw $\sigma$ directly in a replacement cost threshold would mislead decision triggers. Sprint 4 will implement a formal validation recalibration step—scaling $\sigma$ by a calibration factor fitted on validation engines (or using split conformal prediction)—so empirical coverage reaches nominal 90% before embedding $\sigma$ into the decision rule.
2. **Asymmetric Financial Loss Matrix:** Formulate an industry-calibrated maintenance cost model:
   - Scheduled Maintenance Cost: $C_{sched} \approx \$5,000\text{–}\$10,000$ (illustrative assumption)
   - Unscheduled In-Flight Shutdown Failure Cost: $C_{fail} \approx \$100,000\text{–}\$250,000$ (illustrative assumption)
   - Wasted Useful Life Penalty: $C_{waste}$ per discarded remaining cycle for premature replacements (illustrative assumption)
3. **Dynamic Risk-Optimal Replacement Policy & Renewal-Cost Formulation:** As a first approximation, trigger scheduled maintenance when failure probability exceeds $\tau^* = \frac{C_{sched}}{C_{fail}}$ (or $\tau^* = \frac{C_{sched} + \mathbb{E}[C_{waste}]}{C_{fail}}$), and tune the risk multiplier $\alpha^*$ strictly on validation loss distributions. Because this simple one-step rule ignores that a surviving engine will still require scheduled replacement later, Sprint 4's full derivation will **explicitly model the future replacement cycle via a renewal-cost (expected cost per unit operating cycle) or age-based replacement policy**.
4. **Fleet-Wide Cost Simulation:** Benchmark the cost-aware decision layer against standard Run-to-Failure (RTF) and fixed-interval Preventive Maintenance (PM) policies across all 100 test engines.
5. **Interactive Fleet Decision Dashboard:** Develop a Streamlit application featuring live fleet telemetry, confidence interval inspection, and automated maintenance alert dispatching.

---

## Verification & Academic Integrity Confirmation
Every metric, parameter, and distribution reported in this document traces directly to saved files in this repository:
- Multi-Subset Benchmark: `scripts/run_sprint3_benchmark.py` → `results/sprint3_benchmark_summary.json`
- FD002 Controlled Clustering Ablation: `scripts/run_clustering_ablation.py` → `results/clustering_ablation_fd002.json`
- Optuna Tuning & 5-Seed Trial 17 Verification: `scripts/tune_optuna.py` → `results/optuna_tuning_results.json`; `scripts/eval_optuna_5seed.py` → `results/optuna_tuned_5seed.json`
- Uncertainty Quantification & Verification: `scripts/evaluate_uncertainty.py` → `results/uncertainty_metrics.json`, `lstm_fd001_mc.csv`, `lstm_fd001_ensemble.csv`, and `verify_uncertainty.py`
- Diagnostic Error & Shifting: `scripts/error_analysis_shifting.py` → `results/error_analysis_and_shifting.json`
