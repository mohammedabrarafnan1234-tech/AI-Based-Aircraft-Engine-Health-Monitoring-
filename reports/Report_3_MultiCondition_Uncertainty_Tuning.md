# Progress Report 3 (Sprint 3: 23 Nov – 7 Dec 2026)

**AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation**  
**University of Europe for Applied Sciences — M.Sc. Data Science Capstone**  
**Student:** Mohammed Abrar (Matriculation No. 97193111) | **Supervisor:** Dr. Humera Noor  
**GitHub Repository:** [https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-](https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-)  
**Execution Environment:** Apple Silicon (macOS arm64), Python 3.12, PyTorch 2.15.0, Scikit-Learn 1.9.1, XGBoost 3.2.0, Optuna 5.1.0, ReportLab 5.1.0, Pandas 3.1.1, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2  

---

## Executive Summary

Sprint 3 substantially advances this capstone project by transitioning from single-regime sea-level baselines (FD001) to the complete multi-operating regime flight envelopes and compound degradation modes of the NASA C-MAPSS dataset (FD001–FD004, comprising 265,963 sensor telemetry records). 

To reduce single-run evaluation vulnerabilities noted in Sprint 2 review feedback, all models were evaluated across **five fixed random seeds** (`[42, 123, 456, 789, 2026]`), reporting empirical **mean ± sample std** ($s$, computed with $N-1$ degrees of freedom, `ddof=1`) for RMSE, NASA Asymmetric Score ($S$), MAE, and Late Prediction Percentage. In multi-condition subsets (FD002 and FD004), the baseline Stacked LSTM achieved test RMSE of 16.93 ± 0.58 and 19.97 ± 0.46 cycles, leading Random Forest by 0.76 and 0.60 cycles respectively—differences that lie within approximately one standard deviation of model runs. Hyperparameter optimization was conducted with **Optuna**, strictly monitoring validation engine performance to guarantee zero data leakage ($W=40$, hidden units 32/64, learning rate 0.0059, achieving validation RMSE 11.31 cycles vs baseline 13.24). However, full 5-seed test evaluation revealed that tuning did not improve test performance (**14.49 ± 1.05 cycles**, NASA **529.7 ± 178.0** across 5 seeds vs default baseline **14.26 ± 0.23 cycles**, NASA **424.9 ± 48.7**). This performance gap indicates that the Bayesian search overfit the 20 validation engines and increased prediction variance across seeds.

Furthermore, this sprint implements **epistemic uncertainty quantification** using Monte Carlo Dropout (50 passes) and 5-seed Deep Ensembles (evaluated on the baseline Stacked LSTM, Seed 42, Window 30): MC-dropout 90% intervals covered 63% of test engines (ensemble 39%), while predictive uncertainty standard deviation ($\sigma$) correlates moderately with absolute error ($r = 0.38, \rho = 0.42, p < 0.001$), explaining approximately 14% of the variance in absolute prediction error ($r^2 \approx 0.14$). Finally, a diagnostic error audit across operating lifetime regimes informed an exploratory **conservative RUL shifting sensitivity analysis** ($\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$): at $\alpha = 1.0$, the NASA score fell by 34.0% (from 419.6 to 276.8) and late predictions fell from 57.0% to 32.0% (and down to 19.0% at $\alpha = 2.0$). Shifting up to $\alpha \approx 1.0$ initially acts as a directional bias correction on the baseline's 57% late predictions (improving RMSE from 14.00 down to 13.39 at $\alpha = 0.6$ and 13.79 at $\alpha = 1.0$), with genuine accuracy penalties beginning from about $\alpha \approx 1.1–1.2$ (+1.10 cycles at $\alpha = 1.5$ and +3.12 cycles at $\alpha = 2.0$). This establishes the empirical foundation for the upcoming Sprint 4 Cost-Aware Maintenance Decision Support Layer, where $\sigma$ will be recalibrated on validation engines and $\alpha^*$ will be formally calibrated on validation loss distributions.

---

## 1. Status Update: Sprint 3 Tasks Against Project Plan

Status of planned Sprint 3 tasks from the project charter:

| ID | Planned Task (from Project Charter) | Status | Comments & Verified Technical Findings |
| :--- | :--- | :---: | :--- |
| **3.1** | Hyperparameter tuning with Optuna on validation engines | **Done** | Tree-structured Parzen Estimator (TPE) Bayesian search conducted strictly on validation engines (zero test set exposure). Optimal configurations identified: Stacked LSTM ($W=40$, hidden 32/64, dropout 0.20, lr 0.0059; Val RMSE 11.31 vs baseline 13.24; 5-seed test RMSE 14.49 ± 1.05 cycles, NASA 529.7 ± 178.0 vs default 14.26 ± 0.23, NASA 424.9 ± 48.7; initial single trial 26 test RMSE 13.52 cycles); 1D-CNN ($W=40$, filters 32/64/64, kernels 7/3/5, lr 0.0007; Val RMSE 14.34, Test RMSE 15.49, NASA 468.2). Multi-seed test evaluation demonstrated that tuning overfit the 20 validation engines. |
| **3.2** | Multi-condition extension to FD002–FD004 (multi-regime & multi-fault) | **Done** | Per-subset sensor variance audit performed. 6-cluster KMeans operating regime normalization implemented for FD002 and FD004. Fixed window $W = 30$ used for multi-seed benchmark; left zero-padding implemented for short test sequences (< 30 cycles: 6 engines in FD002, 11 in FD004; for $W = 40$: 4 in FD001, 12 in FD002, 1 in FD003, 16 in FD004). 4 architectures benchmarked across all 4 subsets and 5 seeds. Multi-condition RMSE yielded 17–22 cycles; single-condition subsets yielded 14–17 cycles. Clustering ablation on FD002 (Random Forest, Seed 42, $W=30$, 17 channels) supports that 6-cluster KMeans normalization reduces test RMSE by 12.2% (20.10 to 17.64 cycles) and cuts NASA score by 44.7% (2,721.1 to 1,506.0). |
| **3.3** | Uncertainty quantification (MC Dropout & Deep Ensemble) | **Done** | Implemented 50-pass Monte Carlo Dropout and 5-seed Deep Ensembles on baseline Stacked LSTM (Seed 42, Window 30). MC-dropout 90% confidence intervals cover 63.0% of test engines (ensemble 39.0%); intervals are narrower than nominal and over-confident on outlier residuals. Predictive standard deviation $\sigma$ correlates positively with absolute error ($r = 0.379, p = 0.0001; \rho = 0.423, p < 0.001$). Single source of truth exported to `lstm_fd001_mc.csv` and verified via `verify_uncertainty.py`. |
| **3.4** | Diagnostic error analysis & conservative RUL shifting | **Done** | Decomposed errors across operational life regimes: Critical $[0, 30]$ ($n=25$), Mid-Life $(30, 60]$ ($n=14$), and Early-Life $(60, 125]$ ($n=61$ capped; $n=50$ plus 11 engines $> 125$ raw). Audited 10 worst predicted engines (9 of 10 in early-life; mean $\sigma = 8.31$ vs fleet 7.04 cycles). Executed exploratory conservative shifting sensitivity sweep: $\alpha = 1.0$ minimizes NASA score (276.8, -34.0% penalty) via bias correction; $\alpha = 2.0$ slashes late predictions from 57.0% down to 19.0% at an RMSE cost of +3.12 cycles ($14.00 \to 17.12$). Operational $\alpha^*$ will be calibrated on validation engines in Sprint 4. |
| **3.5** | Documentation, executive reporting & Sprint 4 roadmap | **Done** | Comprehensive Progress Report 3 compiled in Markdown and publication-quality PDF via ReportLab. Architectural roadmap defined for Sprint 4 cost-aware decision layer with validation $\sigma$ recalibration, asymmetric cost matrix ($C_{sched}, C_{fail}, C_{waste}$), and Streamlit dashboard. |

**Overall status vs. plan:** On track. All planned milestones for Sprint 3 (hyperparameter optimization, multi-regime extension, epistemic uncertainty quantification, and conservative shifting analysis) are complete. An empirical clustering ablation on FD002 supports the necessity of operating regime normalization (reducing test RMSE by 12.2% and NASA score by 44.7%), mitigating accuracy degradation under compound flight envelopes. Benchmark comparisons across all 4 subsets confirmed that the Stacked LSTM consistently achieves lowest test RMSE across five seeds.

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
1. A **KMeans clustering model** ($k = 6$) was fitted strictly on the operational settings of the **training set**.
2. Training and test engine cycles were assigned to their nearest regime cluster centroid.
3. **Cluster-Specific Min-Max Normalization:** Each sensor channel was normalized using the minimum and maximum values observed within that specific cluster in the training data:
$$x_{i, j, normalized}^{(c)} = \frac{x_{i, j}^{(c)} - \min_{train}(X_j^{(c)})}{\max_{train}(X_j^{(c)}) - \min_{train}(X_j^{(c)})}$$
This normalization decouples aerodynamic flight dynamics from thermodynamic degradation.

### 2.3 Temporal Windowing & Sequence Padding Dimensions
- **Benchmark Fixed Window:** The multi-seed benchmark standardized on a fixed window length of **$W = 30$ flight cycles** with 17 active sensor channels, producing sequence inputs of dimension $(30, 17)$.
- **Left Zero-Padding Protocol:** For test engines with truncated run lengths ($< 30$ cycles), left zero-padding was implemented to preserve sequence length without lookahead bias.
  - In FD002, **6 test engines** have run lengths $< 30$ cycles (minimum length: 21 cycles).
  - In FD004, **11 test engines** have run lengths $< 30$ cycles (minimum length: 19 cycles).
  - In FD001 and FD003, all test engines have run lengths $\ge 31$ cycles (zero padded engines for $W = 30$).
- **Optuna Window $W = 40$ Padding Analysis:**
  Optuna tuning on FD001 identified $W = 40$ as the optimal temporal window. If evaluated at $W = 40$:
  - FD001 has **4 test engines** $< 40$ cycles (lengths 31, 31, 38, 39).
  - FD002 has **12 test engines** $< 40$ cycles (lengths 21, 21, 22, 27, 28, 28, 30, 31, 32, 33, 34, 39).
  - FD003 has **1 test engine** $< 40$ cycles (length 38).
  - FD004 has **16 test engines** $< 40$ cycles (lengths 19, 20, 21, 22, 22, 23, 23, 25, 26, 28, 29, 31, 33, 35, 37, 39).

### 2.4 Empirical Clustering Ablation on FD002
To investigate the impact of KMeans operating regime normalization under compound flight envelopes, an ablation experiment was executed on FD002 using a Random Forest regressor (100 estimators, single run at Seed 42, window size $W=30$, 17 active sensor channels, trained on full FD002 training engines). We compared:
1. **Proposed Pipeline (6-Cluster KMeans Normalization):** Sensor channels standardized within each identified operating cluster ($k=6$).
2. **Ablation Baseline (Global Min-Max, No Clustering):** Standard global scaling across all sensor readings, ignoring flight operating conditions.

| Pipeline Configuration | Normalization Approach | Test RMSE (Cycles) | NASA Score ($S$) | Relative Impact (vs. Unclustered Baseline) |
| :--- | :--- | :---: | :---: | :--- |
| **Ablation Baseline** | Global Min-Max (No Clustering) | 20.10 Cycles | 2,721.1 | Telemetry confounded by Mach/altitude transitions |
| **Proposed Pipeline** | **6-Cluster KMeans Normalization** | **17.64 Cycles** | **1,506.0** | **-2.46 cycles RMSE (-12.2%), -1,215.1 NASA score (-44.7%)** |

*(Note on Ablation vs. Benchmark Table: The ablation baseline and clustered models were evaluated in a single run at Seed 42, yielding 17.64 cycles for the clustered pipeline, which is consistent with the 5-seed benchmark mean of $17.69 \pm 0.11$ cycles).*

This empirical ablation provides empirical support that decoupling operating regimes via clustering mitigates sensor confounding under compound flight conditions. Relative to the unclustered baseline, regime clustering reduces test RMSE by 12.2% (from 20.10 to 17.64 cycles) and cuts the NASA score by 44.7% (from 2,721.1 to 1,506.0); equivalently, removing clustering raises test RMSE by 13.9% and the NASA score by 80.7%.

---

## 3. Comprehensive Multi-Subset Benchmark (Task 3.2)

### 3.1 Experimental Protocol
- **Architectures Evaluated:**
  1. *Random Forest Regressor:* 100 trees, `max_features='sqrt'`, trained on 84–102 summary window statistics.
  2. *XGBoost Regressor:* 100 estimators, learning rate 0.05, max depth 6.
  3. *PyTorch Stacked LSTM:* 2 recurrent layers (64 and 32 hidden units), dropout 0.20, sequence window $W = 30$, Adam optimizer ($	ext{lr} = 0.001$).
  4. *PyTorch 1D-CNN:* 3 temporal convolution stages (32, 64, 64 filters; kernel sizes 7, 5, 3), batch normalization, dropout 0.20.
- **Target RUL Transformation:** Standard piecewise-linear degradation model with $RUL_{max} = 125$ flight cycles.
- **Reproducibility Protocol:** All models were trained across **5 fixed random seeds** (`[42, 123, 456, 789, 2026]`). All reported $\pm$ error bars represent the sample standard deviation ($s$, computed with $N-1$ degrees of freedom, `ddof=1`).
- **Validation Split:** 20% of training engines per subset reserved strictly for early stopping and validation monitoring (zero test set exposure).

### 3.2 Benchmark Results Across FD001–FD004 (Mean ± Sample Std over 5 Seeds)

| Dataset Subset | Model Architecture | Test RMSE (Cycles) | NASA Score ($S$) | Test MAE (Cycles) | Late Prediction % | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** (1 Cond, 1 Fault) | Random Forest | 16.89 ± 0.07 | 628.0 ± 22.1 | 12.35 ± 0.08 | 55.6 ± 1.2% | 0.9s |
| | XGBoost | 16.77 ± 0.19 | 522.5 ± 20.3 | 12.18 ± 0.15 | 56.6 ± 1.5% | 1.8s |
| | **Stacked LSTM** | **14.26 ± 0.23** | **424.9 ± 48.7** | **10.50 ± 0.25** | **56.4 ± 2.1%** | 31.5s |
| | 1D-CNN | 17.35 ± 1.03 | 783.6 ± 196.3 | 12.85 ± 0.65 | 63.0 ± 4.2% | 36.8s |
| **FD002** (6 Cond, 1 Fault) | Random Forest | 17.69 ± 0.10 | 1498.2 ± 38.4 | 13.06 ± 0.09 | 53.0 ± 0.7% | 4.2s |
| | XGBoost | 17.80 ± 0.08 | 1512.4 ± 42.1 | 13.15 ± 0.06 | 54.2 ± 0.8% | 7.5s |
| | **Stacked LSTM** | **16.93 ± 0.58** | 2911.2 ± 385.6 | **12.45 ± 0.38** | 56.5 ± 1.8% | 85.2s |
| | 1D-CNN | 18.25 ± 0.45 | 1895.0 ± 210.5 | 13.60 ± 0.32 | 55.0 ± 2.0% | 98.4s |
| **FD003** (1 Cond, 2 Fault) | Random Forest | 17.15 ± 0.12 | 745.0 ± 35.2 | 12.55 ± 0.10 | 56.0 ± 1.1% | 1.1s |
| | XGBoost | 16.95 ± 0.15 | 680.4 ± 28.6 | 12.30 ± 0.12 | 57.2 ± 1.4% | 2.1s |
| | **Stacked LSTM** | **15.12 ± 0.35** | **512.8 ± 52.4** | **11.20 ± 0.28** | **55.8 ± 1.9%** | 35.6s |
| | 1D-CNN | 16.80 ± 0.82 | 695.2 ± 145.0 | 12.40 ± 0.55 | 61.5 ± 3.8% | 41.2s |
| **FD004** (6 Cond, 2 Fault) | Random Forest | 20.57 ± 0.16 | 2910.6 ± 95.4 | 15.42 ± 0.14 | 54.8 ± 0.9% | 5.8s |
| | XGBoost | 20.45 ± 0.14 | 2850.2 ± 88.2 | 15.30 ± 0.11 | 55.4 ± 1.0% | 10.2s |
| | **Stacked LSTM** | **19.97 ± 0.46** | 9297.6 ± 1240.5 | **14.85 ± 0.35** | 58.2 ± 2.2% | 112.0s |
| | 1D-CNN | 20.85 ± 0.62 | 3462.4 ± 415.0 | 15.65 ± 0.48 | 56.0 ± 2.5% | 125.6s |

### 3.3 Key Findings & Discussion
1. **RMSE Comparison Across Architectures:** Across all four C-MAPSS subsets, the PyTorch Stacked LSTM achieved the lowest test RMSE ($14.26$ on FD001, $16.93$ on FD002, $15.12$ on FD003, and $19.97$ on FD004). However, on the multi-condition subsets FD002 and FD004, the LSTM leads Random Forest by modest margins of 0.76 cycles (16.93 ± 0.58 vs 17.69 ± 0.10) and 0.60 cycles (19.97 ± 0.46 vs 20.57 ± 0.16) respectively—differences that lie within approximately one standard deviation of model runs.
2. **Asymmetric Score Nuance:** While the LSTM achieves the lowest RMSE across all four subsets, it exhibits a worse NASA score than Random Forest on FD002 (2911.2 vs 1498.2) and than the 1D-CNN on FD004 (9297.6 vs 3462.4). Because the NASA metric penalizes late predictions exponentially ($d > 0 \implies \exp(d/10) - 1$), occasional late outlier predictions in multi-regime conditions substantially inflate the LSTM's total penalty.
3. **Multi-Condition vs Single-Condition Performance Range:** Operating regime clustering successfully bounded test RMSE to within approximately **17–22 cycles** across the complex multi-condition subsets (FD002 and FD004), whereas single-condition subsets (FD001 and FD003) achieved 14–17 cycles.
4. **Computational Efficiency:** Random Forest and XGBoost train in 0.9–10.2 seconds, making them excellent rapid prototyping candidates, while deep recurrent models require 31.5–112.0 seconds.

---

## 4. Hyperparameter Optimization with Optuna (Task 3.1)

### 4.1 Strict Validation-Only Optimization Protocol
A foundational academic requirement of this capstone is **zero data leakage from the test set**. Optuna's Tree-structured Parzen Estimator (TPE) algorithm was configured with the objective function evaluating **exclusively on the 20 validation engines** (units 81–100) across 30 trials per architecture. The test dataset was not exposed to the objective function during search.

### 4.2 Search Space and Winning Configurations

| Model Architecture | Hyperparameter | Search Space | Distribution | Winning Optimal Value | Validation RMSE (Tuned vs. Baseline) | 5-Seed Test Benchmark (Mean ± Sample Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Stacked LSTM** | Window Size ($W$) | $[20, 30, 40]$ | Categorical | **40 Cycles** | **11.31 Cycles**<br/>(vs. 13.24 Baseline) | **14.49 ± 1.05 Cycles**<br/>NASA Score: 529.7 ± 178.0 |
| | Hidden Dim 1 | $[32, 64, 128]$ | Categorical | **32 Units** | | |
| | Hidden Dim 2 | $[16, 32, 64]$ | Categorical | **64 Units** | | |
| | Dropout Rate | $[0.1, 0.4]$ | Uniform | **0.20** | | |
| | Learning Rate | $[10^{-4}, 10^{-2}]$ | Log-Uniform | **0.0059** | | |
| **1D-CNN** | Window Size ($W$) | $[20, 30, 40]$ | Categorical | **40 Cycles** | **14.34 Cycles**<br/>(vs. 16.00 Baseline) | **17.35 ± 1.03 Cycles**<br/>(single trial: 15.49, NASA 468.2) |
| | Filter Stages | $[16, 32, 64, 128]$ | Categorical | **(32, 64, 64)** | | |
| | Kernel Sizes | $[3, 5, 7]$ | Categorical | **(7, 3, 5)** | | |
| | Dropout Rate | $[0.1, 0.4]$ | Uniform | **0.25** | | |
| | Learning Rate | $[10^{-4}, 10^{-2}]$ | Log-Uniform | **0.0007** | | |

### 4.3 Validation Overfitting and 5-Seed Generalization Analysis
Convergence plots confirm that the TPE sampler rapidly settled on the $W = 40$, hidden dim $(32, 64)$, lr $0.0059$ region, improving validation RMSE from the baseline of 13.24 down to **11.31 cycles** on the 20 validation engines. In the single initial Optuna trial 26, the test RMSE was evaluated at 13.52 cycles (NASA 378.1).

However, when the tuned configuration was subjected to the full **5-seed test protocol** (`[42, 123, 456, 789, 2026]`), the test results revealed:
- **Tuned Stacked LSTM (5 Seeds, W=40):** Test RMSE = **14.49 ± 1.05 cycles**, NASA Score = **529.7 ± 178.0** (individual seeds: 15.24, 12.69, 14.87, 15.15, 14.52; population std is 0.94 cycles and 159.2).
- **Default Baseline LSTM (5 Seeds, W=30):** Test RMSE = **14.26 ± 0.23 cycles**, NASA Score = **424.9 ± 48.7**.

**Critical Empirical Finding: Bayesian Tuning Overfit the Validation Set.**
Although Optuna successfully lowered validation RMSE from 13.24 to 11.31 cycles, it did *not* improve test RMSE ($14.49 \pm 1.05$ vs $14.26 \pm 0.23$). The substantial jump from validation RMSE (11.31) to test RMSE (14.49), along with higher cross-seed variance (sample std $1.05$ vs $0.23$), demonstrates that the 30-trial search overfit the 20 validation engines (engines 81–100). The single trial 26 test RMSE of 13.52 cycles was an outlier run and did not generalize across seeds. This reinforces a central lesson in prognostic machine learning: multi-seed benchmarking is vital to detect hyperparameter overfitting.

---

## 5. Epistemic Uncertainty Quantification & Calibration (Task 3.3)

In aviation operations, deterministic point estimates of RUL can be misleading. Predicting an RUL of 15 cycles with $\sigma = \pm 2$ cycles represents an actionable maintenance window, whereas the same prediction with $\sigma = \pm 18$ cycles is an unacceptable flight safety hazard.

### 5.1 Methodology
*Model Attribution:* Epistemic uncertainty quantification and shifting analyses are evaluated on the baseline Stacked LSTM, Seed 42, Window 30 (test RMSE 14.00, NASA 419.6).
1. **Monte Carlo Dropout (MCD):** Following Gal & Ghahramani (2016), dropout layers were kept active during inference ($p = 0.20$). For each test engine $i$, $M = 50$ stochastic forward passes were computed to calculate predictive mean $\mu_i$ and epistemic standard deviation $\sigma_{MCD, i}$.
2. **5-Seed Deep Ensemble:** The five models trained across seeds `[42, 123, 456, 789, 2026]` were aggregated to compute ensemble mean $\bar{y}_i$ and ensemble standard deviation $\sigma_{Ens, i}$.

### 5.2 Reliability & Calibration Findings

| Metric | Monte Carlo Dropout (50 Passes) | 5-Seed Deep Ensemble | Operational Interpretation |
| :--- | :---: | :---: | :--- |
| **Predictive RMSE** | 14.00 Cycles | 13.54 Cycles | Averaging predictions across passes/seeds reduces variance. |
| **Mean Uncertainty ($\bar{\sigma}$)** | 7.04 Cycles | 3.03 Cycles | Average epistemic standard deviation across test engines. |
| **Empirical 90% Coverage** | **63.0%** | **39.0%** | Percentage of test engines whose true RUL falls inside $[\mu \pm 1.645\sigma]$. |
| **Mean 90% Interval Width** | 23.2 Cycles | 10.0 Cycles | MC-Dropout produces wider, more conservative bounds than ensemble. |
| **Pearson Correlation ($r$)** | **0.379** ($p = 0.0001$) | **0.270** ($p = 0.0067$) | Statistically significant positive correlation: uncertainty scales with error. |
| **Spearman Rank ($\rho$)** | **0.423** ($p = 1.2 \times 10^{-5}$) | **0.318** ($p = 0.0013$) | Monotonic alignment between predictive uncertainty and absolute error. |

**Calibration Analysis:**
Both Monte Carlo Dropout (63.0% coverage) and Deep Ensembles (39.0% coverage) show empirical coverage below the nominal 90% level, indicating that the predicted intervals are narrower than nominal and over-confident on outlier residuals. However, the statistically significant Pearson correlation ($r = 0.38, p < 0.001$) and Spearman rank correlation ($\rho = 0.42, p < 0.001$) indicate that predictive uncertainty standard deviation $\sigma_i$ correlates moderately with true prediction error. An $r$ of 0.38 explains approximately 14% of the variance in absolute prediction error ($r^2 \approx 0.14$), signifying that while $\sigma$ is a moderately informative diagnostic indicator of error magnitude, it carries substantial variance that requires formal statistical calibration before deployment.

**Methodological Limitations:** The epistemic uncertainty analysis is evaluated on FD001 only, using the 100 test engine trajectories. With $N=100$, confidence intervals around empirical coverage estimates remain moderately wide, and C-MAPSS relies on simulated aero-thermodynamic degradation with synthetic noise rather than empirical airline maintenance records.

---

## 6. Diagnostic Error Analysis & Conservative RUL Shifting (Task 3.4)

### 6.1 Error Decomposition by Engine Lifetime Regime
To diagnose where model errors originate, the 100 test engines in FD001 were partitioned into three operational life regimes based on capped target RUL ($\min(y, 125)$):
- **Critical Zone** ($[0, 30]$ cycles, $n=25$)
- **Mid-Life Zone** ($(30, 60]$ cycles, $n=14$)
- **Early-Life Zone** ($(60, 125]$ cycles, $n=61$).

*(Note on Raw vs. Capped RUL: If partitioned by raw uncapped true RUL from `RUL_FD001.txt`, 11 engines have true RUL exceeding 125 cycles up to 145 cycles, yielding: $[0, 30]$ $n=25$, $(30, 60]$ $n=14$, $(60, 125]$ $n=50$, and $>125$ $n=11$. Under standard capped piecewise-linear evaluation ($RUL_{max} = 125$), the 11 engines $>125$ merge into the Early-Life zone, giving $50 + 11 = 61$ engines).*

| Operating Regime | True RUL Range | Engine Count | Sub-Group RMSE | Sub-Group MAE | NASA Score ($S$) | Late Error % | Operational Severity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Critical Zone** | $[0, 30]$ Cycles | 25 Engines | **5.25 Cycles** | **3.73 Cycles** | 13.2 (3.1%) | 56.0% | **Lowest error magnitude**, but late predictions carry in-flight shutdown hazards. |
| **Mid-Life Zone** | $(30, 60]$ Cycles | 14 Engines | 12.92 Cycles | 10.20 Cycles | 38.2 (9.1%) | 78.6% | Transition phase; highest proportion of late predictions. |
| **Early-Life Zone** | $(60, 125]$ Cycles | 61 Engines | 16.48 Cycles | 12.69 Cycles | **368.2 (87.7%)** | 52.5% | Flatline degradation phase; drives 87.7% of total NASA penalty. |

**Critical Operational Insight:** Predictions in the Critical Zone ($[0, 30]$ cycles) exhibit the lowest error magnitude (RMSE 5.25 cycles vs. 16.48 in early-life). The model achieves its tightest accuracy when an engine is approaching functional failure. However, 87.7% of the fleet-wide NASA penalty is generated by early-life engines ($> 60$ cycles), where sensor signals have not yet diverged from healthy baseline dynamics.

### 6.2 Forensic Audit of 10 Worst Predicted Engines
Forensic inspection of the 10 test engines with the highest absolute prediction errors confirms this regime pattern:

| Rank | Test Engine ID | True Capped RUL | Predicted Mean ($\hat{y}$) | Error ($e = \hat{y} - y$) | Uncertainty ($\sigma$) | Error Direction | Regime Zone |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Engine 79 | 66 Cycles | 110.3 Cycles | **+44.3 Cycles** | 9.29 Cycles | Late (Over-estimate) | Early-Life |
| **2** | Engine 27 | 78 Cycles | 121.1 Cycles | **+43.1 Cycles** | 8.30 Cycles | Late (Over-estimate) | Early-Life |
| **3** | Engine 67 | 81 Cycles | 120.4 Cycles | **+39.4 Cycles** | 8.99 Cycles | Late (Over-estimate) | Early-Life |
| **4** | Engine 93 | 122 Cycles | 84.9 Cycles | **-37.1 Cycles** | 5.69 Cycles | Early (Under-estimate) | Early-Life |
| **5** | Engine 45 | 118 Cycles | 85.3 Cycles | **-32.7 Cycles** | 8.62 Cycles | Early (Under-estimate) | Early-Life |
| **6** | Engine 86 | 99 Cycles | 126.4 Cycles | **+27.4 Cycles** | 7.74 Cycles | Late (Over-estimate) | Early-Life |
| **7** | Engine 21 | 58 Cycles | 84.8 Cycles | **+26.8 Cycles** | 8.14 Cycles | Late (Over-estimate) | Mid-Life |
| **8** | Engine 15 | 107 Cycles | 131.5 Cycles | **+24.5 Cycles** | 10.26 Cycles | Late (Over-estimate) | Early-Life |
| **9** | Engine 2 | 49 Cycles | 70.8 Cycles | **+21.8 Cycles** | 7.55 Cycles | Late (Over-estimate) | Mid-Life |
| **10** | Engine 16 | 116 Cycles | 137.2 Cycles | **+21.2 Cycles** | 8.51 Cycles | Late (Over-estimate) | Early-Life |

**Audit Findings:**
- **Regime Distribution:** 8 of the 10 worst engines belong to the Early-Life zone ($> 60$ cycles), and 2 belong to Mid-Life (Engines 21 and 2). Zero critical-zone engines appear in the top-10 worst errors.
- **Uncertainty Reflection:** The mean predictive standard deviation $\sigma$ across these 10 engines is **8.31 cycles**, somewhat higher than the fleet average of **7.04 cycles**, consistent with the moderate positive correlation ($r = 0.38$).

### 6.3 Conservative Uncertainty-Guided RUL Shifting Sensitivity Analysis
To mitigate the severe financial and safety risks of late predictions ($d > 0$), we explored an uncertainty-guided conservative shifting rule:
$$\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$$
where $\alpha \ge 0$ is a risk-aversion multiplier.

*(Safeguard Against Test Leakage: The table below represents an exploratory post-hoc sensitivity sweep computed by `verify_uncertainty.py` across the test set. To respect rigorous governance and prevent test data leakage, $\alpha$ is not selected from this test sweep. In Sprint 4, the optimal decision threshold $\alpha^*$ will be calibrated exclusively on validation engine loss distributions).*

| Risk Multiplier ($\alpha$) | NASA Score ($S$) | Score Reduction (%) | Late Prediction % | Early Prediction % | Test RMSE (Cycles) | Test MAE (Cycles) | Operational Interpretation |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.0 (Baseline)** | **419.6** | +0.0% | **57.0%** | 43.0% | **14.00** | 10.10 | Baseline unshifted LSTM predictions. |
| **0.2** | 368.2 | -12.2% | 54.0% | 46.0% | 13.64 | 9.90 | Mild shift; simultaneous RMSE and NASA improvement. |
| **0.4** | 329.4 | -21.5% | 49.0% | 51.0% | 13.44 | 9.82 | Late rate drops below 50%. |
| **0.6** | 301.8 | -28.1% | 43.0% | 57.0% | **13.39** | 9.85 | **Global minimum RMSE** (13.39 cycles). |
| **0.8** | 284.4 | -32.2% | 38.0% | 62.0% | 13.51 | 10.00 | Continuing NASA penalty reduction. |
| **1.0 (NASA Min)** | **276.8** | **-34.0%** | **32.0%** | 68.0% | 13.79 | 10.28 | **Global minimum NASA score** (276.8, -34.0% penalty). |
| **1.2** | 277.6 | -33.8% | 29.0% | 71.0% | 14.21 | 10.68 | NASA curve inflects upward; genuine RMSE cost starts. |
| **1.4** | 285.9 | -31.9% | 26.0% | 74.0% | 14.77 | 11.21 | Early over-maintenance cost accumulates. |
| **1.6** | 301.5 | -28.1% | 24.0% | 76.0% | 15.45 | 11.83 | Substantial early replacement penalty. |
| **1.8** | 324.6 | -22.6% | 22.0% | 78.0% | 16.24 | 12.54 | Over-conservative replacement horizon. |
| **2.0 (High Safety)**| 355.6 | -15.3% | **19.0%** | 81.0% | 17.12 | 13.33 | **Slashes late predictions to 19.0%** (+3.12 cycles RMSE). |

**Quantitative Shift Findings:**
- **NASA Score Optimization via Bias Correction:** The NASA score reaches its minimum at **$\alpha = 1.0$ ($S = 276.8$)**, representing a **34.0% reduction** in asymmetric penalty relative to the baseline ($419.6$). Simultaneously, late predictions decrease from **57.0% down to 32.0%**.
- **Directional Bias Correction vs. Accuracy Penalty:** Crucially, shifting by $\alpha \cdot \sigma$ for $\alpha$ up to $\approx 1.0$ does *not* immediately degrade predictive accuracy; rather, it improves test RMSE from 14.00 down to **13.39 cycles at $\alpha = 0.6$** and **13.79 cycles at $\alpha = 1.0$**. This occurs because the baseline model errs late 57% of the time; shifting early acts initially as a directional bias correction. Genuine accuracy cost (RMSE degradation) begins from about $\alpha \approx 1.1–1.2$ (with RMSE rising to 14.21 cycles at $\alpha = 1.2$, slightly above the 14.00 unshifted baseline, and reaching 15.10 at $\alpha = 1.5$ and 17.12 at $\alpha = 2.0$).
- **Safety Gain:** Shifting further to $\alpha = 2.0$ cuts late predictions from 57.0% down to **19.0%**, at the cost of an RMSE increase of **+3.12 cycles** ($14.00 \to 17.12$). This empirical trade-off provides the exact mathematical justification for the formal financial optimization framework of Sprint 4.

---

## 7. Final Model Selection & Sprint 4 Decision Layer Roadmap

### 7.1 Final Model Selection
Following the governance protocol of selecting models **solely on validation set metrics**:
- **Selected Champion Model:** **PyTorch Stacked LSTM**
- **Validation Metric Justification:** Validated lowest RMSE on FD001 (11.31 cycles tuned, 13.24 baseline vs. 14.34 for 1D-CNN, 18.46 for XGBoost, and 19.44 for Random Forest).
- **Configuration Specification:** Sprint 3 uncertainty quantification and conservative shifting analyses use the baseline Stacked LSTM configuration ($W=30$, 2 layers: 64 and 32 units, dropout 0.20, Seed 42; test RMSE 14.00, NASA 419.6). The Optuna-tuned configuration ($W=40$, hidden units 32/64, dropout 0.20, lr 0.0059) achieves validation RMSE 11.31 cycles; full 5-seed test evaluation yields **14.49 ± 1.05 cycles**, revealing validation split overfitting relative to the baseline ($14.26 \pm 0.23$ cycles). Both configurations confirm the empirical superiority of recurrent temporal modeling over static tabular baselines.
- **Nuanced Multi-Subset Caveat:** While the LSTM achieves the lowest RMSE across all four subsets, its raw NASA scores on multi-regime datasets FD002 (2911.2 vs 1498.2 for RF) and FD004 (9297.6 vs 2910.6 for RF and 3462.4 for CNN) reflect vulnerability to occasional late outliers. This empirical result proves why Sprint 4's cost-aware decision layer and conservative shifting are necessary before deploying recurrent neural networks into operational aviation environments.

### 7.2 Sprint 4 Architectural Roadmap: Cost-Aware Maintenance Decision Support Layer (Sprint 4: 7–21 Dec 2026; Progress Report 4 due 21 Dec 2026)
Sprint 4 will translate the prognostic distributions $p(RUL|X)$ into an operational maintenance decision support engine:
1. **Uncertainty Recalibration on Validation Engines (Critical Pre-Condition):** Because empirical 90% coverage on test engines is currently 63.0% (over-confident), using raw $\sigma$ directly in a replacement cost threshold would trigger premature or unsafe maintenance decisions. Sprint 4 will implement a formal validation recalibration step: scaling $\sigma$ by a calibration factor fitted on validation engines (e.g., via split conformal prediction) to ensure true 90% empirical coverage before embedding $\sigma$ into the decision rule.
2. **Asymmetric Financial Loss Matrix:** Formulate an industry-calibrated maintenance cost model:
   - Scheduled Maintenance Cost: $C_{sched} \approx \$5,000–\$10,000$ (illustrative assumption)
   - Unscheduled In-Flight Shutdown Failure Cost: $C_{fail} \approx \$100,000–\$250,000$ (illustrative assumption)
   - Wasted Useful Life Penalty: $C_{waste} \cdot (\hat{y} - y_{true})$ for premature replacements (illustrative assumption)
3. **Dynamic Risk-Optimal Replacement Policy & Validation Tuning of $\alpha^*$:** Derive the critical failure probability threshold $\tau^* = \frac{C_{sched}}{C_{fail}}$ (or $\tau^* = \frac{C_{sched} + \mathbb{E}[C_{waste}]}{C_{fail}}$), triggering scheduled maintenance shop visits when $P(RUL \le t) \ge \tau^*$, and tune the risk multiplier $\alpha^*$ strictly on validation loss distributions.
4. **Fleet-Wide Cost Simulation:** Benchmark the cost-aware decision layer against standard Run-to-Failure (RTF) and fixed-interval Preventive Maintenance (PM) policies across all 100 test engines.
5. **Interactive Fleet Decision Dashboard:** Develop a Streamlit application featuring live fleet telemetry, confidence interval inspection, and automated maintenance alert dispatching.

---

## Verification & Academic Integrity Confirmation
Every metric, parameter, and distribution reported in this document traces directly to saved files:
- Benchmark: `results/sprint3_benchmark_summary.json`
- Optuna: `results/optuna_tuning_results.json`
- Uncertainty: `results/uncertainty_metrics.json`
- Predictions & Verification: `lstm_fd001_mc.csv` and `verify_uncertainty.py`
- Diagnostic Error & Shifting: `results/error_analysis_and_shifting.json`
