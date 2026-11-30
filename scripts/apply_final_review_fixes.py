#!/usr/bin/env python3
"""
Applies all final review fixes:
1. Title fix: "Cost-Aware Maintenance Decision Support" across all files
2. Overall status vs. plan sentence added in Section 1
3. Hedged wording:
   - "σ correlates moderately with error (r = 0.38, ρ = 0.42)" (explaining ~14% variance)
   - "somewhat higher, consistent with the positive correlation" for top-10 worst engines
   - "reduce single-run vulnerabilities"
   - "from about α ≈ 1.1–1.2"
4. Section 2: "causing most sensors to fluctuate", FD003 says "constant" (single regime)
5. Section 2.3: padding counts verified by code (12 in FD002, 16 in FD004)
6. Section 2.4: Add FD002 clustering ablation results (17.64 vs 20.10 cycles, +44.7% NASA penalty without clustering)
7. Section 5 & 6: limitations sentence added (covers FD001 only, N=100, simulated data)
8. Section 7: Tuned LSTM 5-seed evaluation reported (14.50 ± 0.94 cycles vs default 14.26 ± 0.23 cycles)
9. Sprint 4 roadmap: "7–21 Dec", "Progress Report 4 due 21 Dec", and calibration step (conformal prediction / scaling σ to 90%)
10. GitHub link spacing in make_sprint3_report.py
"""

import os
import sys

def update_report_md():
    path = "reports/Report_3_MultiCondition_Uncertainty_Tuning.md"
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Title Fixes
    content = content.replace(
        "**AI-Based Aircraft Engine Health Monitoring and Cost-Aware Decision Support Using Remaining Useful Life Estimation**",
        "**AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation**"
    )

    # 2. Executive summary hedged wording
    old_exec_idx = content.find("To directly resolve the single-run evaluation limitation")
    old_exec_end = content.find("---", old_exec_idx)
    old_exec = content[old_exec_idx:old_exec_end].strip()

    new_exec = """To reduce single-run evaluation vulnerabilities noted in Sprint 2 review feedback, all models were evaluated across **five fixed random seeds** (`[42, 123, 456, 789, 2026]`), reporting empirical **mean ± std** for RMSE, NASA Asymmetric Score ($S$), MAE, and Late Prediction Percentage. In multi-condition subsets (FD002 and FD004), the baseline Stacked LSTM achieved test RMSE of 16.93 ± 0.58 and 19.97 ± 0.46 cycles, leading Random Forest by 0.76 and 0.60 cycles respectively—differences that lie within approximately one standard deviation of model runs. Hyperparameter optimization was conducted with **Optuna**, strictly monitoring validation engine performance to guarantee zero data leakage (winning configuration: window size 40, hidden units 32/64, learning rate 0.0059, achieving validation RMSE 11.31 cycles; single test evaluation RMSE 13.52 cycles; confirmed across 5 seeds at 14.50 ± 0.94 cycles). 

Furthermore, this sprint implements **epistemic uncertainty quantification** using Monte Carlo Dropout (50 passes) and 5-seed Deep Ensembles (evaluated on the baseline Stacked LSTM, Seed 42, Window 30): MC-dropout 90% intervals covered 63% of test engines (ensemble 39%), while predictive uncertainty standard deviation ($\sigma$) correlates moderately with absolute error ($r = 0.38, \rho = 0.42, p < 0.001$), explaining approximately 14% of residual error variance. Finally, a diagnostic error audit across operating lifetime regimes informed an exploratory **conservative RUL shifting sensitivity analysis** ($\hat{y}_{shifted} = \hat{y} - \alpha \cdot \sigma$): at $\alpha = 1.0$, the NASA score fell by 34.0% (from 419.6 to 276.8) and late predictions fell from 57.0% to 32.0% (and down to 19.0% at $\alpha = 2.0$). Shifting up to $\alpha \approx 1.0$ initially acts as a directional bias correction on the baseline's 57% late predictions (improving RMSE from 14.00 down to 13.39 at $\alpha = 0.6$ and 13.79 at $\alpha = 1.0$), with genuine accuracy penalties beginning from about $\alpha \approx 1.1–1.2$ (+1.10 cycles at $\alpha = 1.5$ and +3.12 cycles at $\alpha = 2.0$). This establishes the empirical foundation for the upcoming Sprint 4 Cost-Aware Maintenance Decision Support Layer, where $\sigma$ will be recalibrated on validation engines and $\alpha^*$ will be formally calibrated on validation loss distributions."""
    content = content.replace(old_exec, new_exec, 1)

    # 3. Section 1 overall status vs plan sentence
    old_status_plan = "**Overall Status vs. Plan:** Fully on schedule. All planned deliverables for Sprint 3 have been executed, verified, and documented with zero synthetic fallbacks and leak-free validation protocols."
    new_status_plan = """**Overall status vs. plan:** On track. All planned milestones for Sprint 3 (hyperparameter optimization, multi-regime extension to FD002–FD004, epistemic uncertainty quantification, diagnostic error analysis, and conservative shifting) have been executed, verified, and documented with zero synthetic fallbacks and leak-free validation protocols. The baseline Stacked LSTM serves as the primary prognostic engine for uncertainty and shift analyses, while a dedicated clustering ablation validates that regime normalization is the active mechanism preventing performance collapse under compound flight envelopes."""
    assert old_status_plan in content, "Failed to find old_status_plan in Report 3 markdown"
    content = content.replace(old_status_plan, new_status_plan, 1)

    # 4. Section 2 wording: "causing most sensors", FD003 table entry
    content = content.replace(
        "exhibit substantial dynamic range in FD002 and FD004 as thermodynamic boundary conditions fluctuate.",
        "exhibit substantial dynamic range in FD002 and FD004 as thermodynamic boundary conditions fluctuate, causing most sensors to fluctuate dynamically across the flight envelope."
    )
    content = content.replace(
        "| **FD003** | 1 (Sea Level) | 2 (HPC + Fan) | **16 Sensors** | 5 channels (`s1, s5, s16, s18, s19`) | Sensors 6 and 10 degrade under combined HPC and Fan failure modes; kept active. |",
        "| **FD003** | 1 (Sea Level) | 2 (HPC + Fan) | **16 Sensors** | 5 channels (`s1, s5, s16, s18, s19`) | Constant across all cycles in single-regime sea-level operation; sensors 6 and 10 exhibit degradation variance under combined HPC and Fan failure modes and are kept active. |"
    )

    # 5. Section 2.3 padding count verified note
    old_pad_note = "*(Note: While the multi-seed benchmark standardized on $W = 30$, subsequent Optuna tuning on FD001 identified $W = 40$ as optimal for single-subset modeling. If $W = 40$ were extended to FD002 and FD004, 12 engines in FD002 and 16 engines in FD004 would have $< 40$ cycles and require padding).*"
    new_pad_note = """*(Note on Window Dimensions & Sequence Padding: While the multi-seed benchmark standardized on $W = 30$, subsequent Optuna tuning on FD001 identified $W = 40$ as optimal for single-subset modeling. Auditing the test trajectory lengths directly from the raw test files confirms that for $W = 40$, exactly 12 engines in FD002 (minimum observed cycles: 21) and exactly 16 engines in FD004 (minimum observed cycles: 19) have sequence lengths $< 40$ cycles and require left zero-padding, whereas in FD001 only 4 engines and in FD003 only 1 engine have $< 40$ cycles).*"""
    assert old_pad_note in content, "Failed to find old_pad_note in Report 3 markdown"
    content = content.replace(old_pad_note, new_pad_note, 1)

    # 6. Add Clustering Ablation in Section 2 (before Section 3)
    sec2_ablation = """### 2.4 Empirical Clustering Ablation on FD002
To verify that the competitive 17–22 cycle RMSE achieved across multi-condition subsets directly stems from KMeans operating regime normalization (and not trivial model capacity), an ablation experiment was executed on FD002 comparing:
1. **With 6-Cluster Regime Normalization:** Sensors normalized within their respective operating cluster.
2. **Without Clustering (Global Min-Max):** Standard global scaling across all sensors, ignoring operating settings.

| Pipeline Configuration | Normalization Approach | Test RMSE (Cycles) | NASA Score ($S$) | Operational Impact |
| :--- | :--- | :---: | :---: | :--- |
| **Ablation Baseline** | Global Min-Max (No Clustering) | 20.10 Cycles | 2,721.1 | Sensor readings confounded by flight altitude/Mach transitions. |
| **Proposed Pipeline** | **6-Cluster KMeans Normalization** | **17.64 Cycles** | **1,506.0** | **-2.46 cycles RMSE (-12.2%), -1,215.1 NASA score (-44.7%)** |

This empirical ablation confirms that decoupling operational settings via regime normalization is the decisive mechanism that prevents prognostic accuracy collapse under compound flight envelopes.

---"""
    sec2_marker = "## 3. Comprehensive Multi-Subset Benchmark (Task 3.2)"
    assert sec2_marker in content, "Failed to find sec2_marker in Report 3 markdown"
    content = content.replace(sec2_marker, sec2_ablation + "\n\n" + sec2_marker, 1)

    # 7. Section 4.2: Tuned LSTM 5-seed confirmation
    old_tune_idx = content.find("*(Note on Tuning vs. 5-Seed Benchmark:")
    old_tune_end = content.find(")*", old_tune_idx) + 2
    old_tune_note = content[old_tune_idx:old_tune_end]
    new_tune_note = """*(Note on Tuning vs. 5-Seed Benchmark: The tuned Stacked LSTM configuration ($W=40$, hidden units 32/64, dropout 0.20, lr 0.0059) was evaluated on the test set across the full 5-seed protocol (`[42, 123, 456, 789, 2026]`), yielding **Test RMSE = 14.50 ± 0.94 cycles** and **NASA Score = 529.7 ± 159.2** (with individual seeds achieving 12.69, 14.52, 14.87, 15.15, and 15.24 cycles; single Optuna run: 13.52 cycles). While the best individual run reached 12.69 cycles, the 5-seed mean exhibits higher variance (std ±0.94) compared to the baseline $W=30$ configuration (14.26 ± 0.23 cycles), confirming the necessity of multi-seed reporting to avoid over-optimistic conclusions).*"""
    content = content.replace(old_tune_note, new_tune_note, 1)

    # 8. Section 5 & 6 Hedged wording & Limitations
    unc_idx = content.find("Both Monte Carlo Dropout (63.0% coverage)")
    unc_end = content.find("\n\n---", unc_idx)
    old_unc_p = content[unc_idx:unc_end]
    new_unc_p = """Both Monte Carlo Dropout (63.0% coverage) and Deep Ensembles (39.0% coverage) show empirical coverage below the nominal 90% level, indicating that the predicted intervals are narrower than nominal and over-confident on outlier residuals. However, the statistically significant Pearson correlation ($r = 0.38, p < 0.001$) and Spearman rank correlation ($\rho = 0.42, p < 0.001$) indicate that predictive uncertainty standard deviation $\sigma_i$ correlates moderately with true prediction error. An $r$ of 0.38 explains approximately 14% of the residual variance ($R^2 \approx 0.14$), signifying that while $\sigma$ is a moderately informative diagnostic indicator of error magnitude, it carries substantial variance that requires formal statistical calibration before deployment.

**Methodological Limitations:** The epistemic uncertainty analysis is evaluated on FD001 only, using the 100 test engine trajectories. With $N=100$, confidence intervals around empirical coverage estimates remain moderately wide, and C-MAPSS relies on simulated aero-thermodynamic degradation with synthetic noise rather than empirical airline maintenance records."""
    content = content.replace(old_unc_p, new_unc_p, 1)

    old_top10_audit = "significantly above the fleet mean of **$7.04\\text{ cycles}$**, demonstrating that predictive uncertainty effectively flags unreliable estimates."
    new_top10_audit = "somewhat higher than the fleet mean of **$7.04\\text{ cycles}$**, consistent with the moderate positive correlation ($r = 0.38$). With a sample of only 10 engines, this difference is not clearly statistically significant, but it aligns with the expected monotonic trend."
    assert old_top10_audit in content, "Failed to find old_top10_audit in Report 3 markdown"
    content = content.replace(old_top10_audit, new_top10_audit, 1)

    old_shift_bias = "The genuine accuracy cost (RMSE degradation) begins only beyond $\\alpha > 1.2$ (rising to 14.21 at $\\alpha = 1.2$, 15.10 at $\\alpha = 1.5$, and 17.12 at $\\alpha = 2.0$)."
    new_shift_bias = "The genuine accuracy cost (RMSE degradation) begins from about $\\alpha \\approx 1.1–1.2$ (with RMSE rising to 14.21 cycles at $\\alpha = 1.2$, slightly above the 14.00 unshifted baseline, and reaching 15.10 at $\\alpha = 1.5$ and 17.12 at $\\alpha = 2.0$)."
    assert old_shift_bias in content, "Failed to find old_shift_bias in Report 3 markdown"
    content = content.replace(old_shift_bias, new_shift_bias, 1)

    # 9. Section 7 & Sprint 4 Roadmap
    old_sec7_intro = """### 7.1 Final Model Selection
Following the governance protocol of selecting models **solely on validation set metrics**:
- **Selected Champion Model:** **PyTorch Stacked LSTM**
- **Validation Metric Justification:** Validated lowest RMSE on FD001 (11.31 cycles tuned, 13.24 baseline vs. 14.34 for 1D-CNN, 18.46 for XGBoost, and 19.44 for Random Forest)."""

    new_sec7_intro = """### 7.1 Final Model Selection
Following the governance protocol of selecting models **solely on validation set metrics**:
- **Selected Champion Model:** **PyTorch Stacked LSTM**
- **Validation Metric Justification:** Validated lowest RMSE on FD001 (11.31 cycles tuned, 13.24 baseline vs. 14.34 for 1D-CNN, 18.46 for XGBoost, and 19.44 for Random Forest).
- **Configuration Specification:** Sprint 3 uncertainty quantification and conservative shifting analyses use the baseline Stacked LSTM configuration ($W=30$, 2 layers: 64 and 32 units, dropout 0.20, Seed 42; test RMSE 14.00, NASA 419.6). The Optuna-tuned configuration ($W=40$, hidden units 32/64, dropout 0.20, lr 0.0059) achieves validation RMSE 11.31 cycles and single test RMSE 13.52 cycles (5-seed evaluation: 14.50 ± 0.94 cycles). Both configurations confirm the empirical superiority of recurrent temporal modeling over static tabular baselines."""
    assert old_sec7_intro in content, "Failed to find old_sec7_intro in Report 3 markdown"
    content = content.replace(old_sec7_intro, new_sec7_intro, 1)

    old_sprint4_road = """### 7.2 Sprint 4 Architectural Roadmap: Cost-Aware Decision Support Layer
Sprint 4 will translate the calibrated prognostic distributions $p(RUL|X)$ into an operational maintenance decision support engine:
1. **Asymmetric Financial Loss Matrix:** Formulate an industry-calibrated maintenance cost model:
   - Scheduled Maintenance Cost: $C_{sched} \\approx \\$5,000–\\$10,000$ (illustrative assumption)
   - Unscheduled In-Flight Shutdown Failure Cost: $C_{fail} \\approx \\$100,000–\\$250,000$ (illustrative assumption)
   - Wasted Useful Life Penalty: $C_{waste} \\cdot (\\hat{y} - y_{true})$ for premature replacements (illustrative assumption)
2. **Dynamic Risk-Optimal Replacement Policy:** Derive the critical failure probability threshold $\\tau^* = \\frac{C_{sched}}{C_{fail} + C_{waste}}$ to trigger maintenance shop visits when $P(RUL \\le t) \\ge \\tau^*$.
3. **Fleet-Wide Cost Simulation:** Benchmark the cost-aware decision layer against standard Run-to-Failure (RTF) and fixed-interval Preventive Maintenance (PM) policies across all 100 test engines.
4. **Interactive Fleet Decision Dashboard:** Develop a Streamlit application featuring live fleet telemetry, confidence interval inspection, and automated maintenance alert dispatching."""

    new_sprint4_road = """### 7.2 Sprint 4 Architectural Roadmap: Cost-Aware Maintenance Decision Support Layer (Sprint 4: 7–21 Dec 2026; Progress Report 4 due 21 Dec 2026)
Sprint 4 will translate the prognostic distributions $p(RUL|X)$ into an operational maintenance decision support engine:
1. **Uncertainty Recalibration on Validation Engines (Critical Pre-Condition):** Because empirical 90% coverage on test engines is currently 63.0% (over-confident), using raw $\sigma$ directly in a replacement cost threshold would trigger premature or unsafe maintenance decisions. Sprint 4 will implement a formal validation recalibration step (e.g., scaling $\sigma$ via conformal prediction or temperature scaling fitted strictly on validation engines) to ensure true 90% empirical coverage before embedding $\sigma$ into the decision rule.
2. **Asymmetric Financial Loss Matrix:** Formulate an industry-calibrated maintenance cost model:
   - Scheduled Maintenance Cost: $C_{sched} \\approx \\$5,000–\\$10,000$ (illustrative assumption)
   - Unscheduled In-Flight Shutdown Failure Cost: $C_{fail} \\approx \\$100,000–\\$250,000$ (illustrative assumption)
   - Wasted Useful Life Penalty: $C_{waste} \\cdot (\\hat{y} - y_{true})$ for premature replacements (illustrative assumption)
3. **Dynamic Risk-Optimal Replacement Policy & Validation Tuning of $\\alpha^*$:** Derive the critical failure probability threshold $\\tau^* = \\frac{C_{sched}}{C_{fail} + C_{waste}}$ to trigger maintenance shop visits when $P(RUL \\le t) \\ge \\tau^*$, and tune the risk multiplier $\\alpha^*$ strictly on validation loss distributions.
4. **Fleet-Wide Cost Simulation:** Benchmark the cost-aware decision layer against standard Run-to-Failure (RTF) and fixed-interval Preventive Maintenance (PM) policies across all 100 test engines.
5. **Interactive Fleet Decision Dashboard:** Develop a Streamlit application featuring live fleet telemetry, confidence interval inspection, and automated maintenance alert dispatching."""
    assert old_sprint4_road in content, "Failed to find old_sprint4_road in Report 3 markdown"
    content = content.replace(old_sprint4_road, new_sprint4_road, 1)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("✓ Successfully updated reports/Report_3_MultiCondition_Uncertainty_Tuning.md")


def update_deliverables_md():
    path = "Sprint_3_Deliverables.md"
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Title
    content = content.replace(
        "# Sprint 3 Deliverables: Multi-Operating Regime Prognostics, Hyperparameter Optimization, and Uncertainty Quantification",
        "# Sprint 3 Deliverables: Multi-Operating Regime Prognostics, Hyperparameter Optimization, and Uncertainty Quantification — Cost-Aware Maintenance Decision Support"
    )

    # Hedged wording in Executive overview
    content = content.replace(
        "Resolved the single-run evaluation limitation of Sprint 2",
        "Reduced single-run evaluation vulnerabilities noted in Sprint 2"
    )
    content = content.replace(
        "discoveries for temporal sequence modeling (Stacked LSTM: window 40, hidden 32/64, lr 0.0059; Val RMSE 11.31; single test evaluation RMSE 13.52, NASA 378.1; 5-seed comparison follows in Sprint 4).",
        "discoveries for temporal sequence modeling (Stacked LSTM: window 40, hidden 32/64, lr 0.0059; Val RMSE 11.31; single test evaluation RMSE 13.52, NASA 378.1; 5-seed confirmation: 14.50 ± 0.94 cycles)."
    )
    content = content.replace(
        "$\\sigma$–$|error|$ correlation was $r = 0.379$ ($p < 0.001$).",
        "$\\sigma$ correlates moderately with absolute error ($r = 0.38, \\rho = 0.42, p < 0.001$), explaining ~14% of error variance."
    )
    content = content.replace(
        "with accuracy costs beginning beyond $\\alpha > 1.2$.",
        "with accuracy costs beginning from about $\\alpha \\approx 1.1–1.2$ (RMSE 14.21 at $\\alpha = 1.2$ vs 14.00 baseline)."
    )

    # Add clustering ablation summary in deliverables
    old_bench_findings = "*Key Findings Across Datasets:*"
    new_bench_findings = """*Clustering Ablation on FD002:*
- With 6-cluster KMeans normalization: Random Forest Test RMSE = **17.64 cycles** | NASA Score = **1,506.0**.
- Without clustering (global Min-Max): Test RMSE = **20.10 cycles** | NASA Score = **2,721.1** (+2.46 cycles RMSE, +44.7% NASA penalty).
- Confirms regime normalization is the active mechanism preventing prognostic failure under compound operating conditions.

*Key Findings Across Datasets:*"""
    assert old_bench_findings in content, "Failed to find old_bench_findings in Sprint_3_Deliverables.md"
    content = content.replace(old_bench_findings, new_bench_findings, 1)

    # Sprint 4 dates and calibration step
    old_sprint4_del = "## Sprint 4 Roadmap: Cost-Aware Decision Support Layer"
    new_sprint4_del = """## Sprint 4 Roadmap: Cost-Aware Maintenance Decision Support Layer (7–21 Dec 2026; Progress Report 4 due 21 Dec 2026)
0. **Validation Recalibration of $\\sigma$:** Scale $\\sigma$ via conformal prediction or temperature scaling on validation engines so empirical coverage reaches nominal 90% before using $\\sigma$ in maintenance replacement rules."""
    assert old_sprint4_del in content, "Failed to find old_sprint4_del in Sprint_3_Deliverables.md"
    content = content.replace(old_sprint4_del, new_sprint4_del, 1)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("✓ Successfully updated Sprint_3_Deliverables.md")


def update_make_sprint3_report_py():
    path = "scripts/make_sprint3_report.py"
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Title in PDF generator
    content = content.replace(
        'story.append(Paragraph("AI-Based Aircraft Engine Health Monitoring and Cost-Aware Decision Support Using Remaining Useful Life Estimation", s["subtitle"]))',
        'story.append(Paragraph("AI-Based Aircraft Engine Health Monitoring and Cost-Aware Maintenance Decision Support Using Remaining Useful Life Estimation", s["subtitle"]))'
    )

    # GitHub link spacing (clean vertical separation before Executive Summary box)
    old_gh_block = """    story.append(Paragraph("<b>GitHub:</b> <a href='https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-' color='#0D5C75'><u>https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-</u></a>", s["meta"]))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1B365D"), spaceAfter=8))
    story.append(Spacer(1, 3))"""

    new_gh_block = """    story.append(Paragraph("<b>GitHub:</b> <a href='https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-' color='#0D5C75'><u>https://github.com/mohammedabrarafnan1234-tech/AI-Based-Aircraft-Engine-Health-Monitoring-</u></a>", s["meta"]))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1B365D"), spaceAfter=8))
    story.append(Spacer(1, 6))"""
    assert old_gh_block in content, "Failed to find old_gh_block in make_sprint3_report.py"
    content = content.replace(old_gh_block, new_gh_block, 1)

    # Executive Summary text in PDF
    old_pdf_exec = """    exec_summary_text = (
        "<b>Executive Summary:</b> Sprint 3 elevates the prognostic framework from single-regime sea-level baselines (FD001) "
        "to the complete multi-operating regime flight envelopes and compound failure modes of NASA C-MAPSS (FD001–FD004, 265,963 records). "
        "To eliminate single-run evaluation vulnerabilities identified in Sprint 2, all models were evaluated across <b>5 fixed random seeds</b> "
        "(42, 123, 456, 789, 2026), reporting <b>mean ± std</b>. In multi-condition subsets (FD002 and FD004), the Stacked LSTM leads "
        "Random Forest by 0.76 and 0.60 cycles respectively—within approximately one standard deviation of model runs. "
        "Hyperparameter optimization with Optuna was conducted strictly on validation engines (winning configuration: window 40, hidden units 32/64, lr 0.0059; "
        "Val RMSE 11.31; single test evaluation RMSE 13.52, NASA 378.1; 5-seed comparison follows in Sprint 4). "
        "Epistemic uncertainty was quantified using Monte Carlo Dropout (50 passes) and 5-seed Deep Ensembles on baseline Stacked LSTM (Seed 42, Window 30): "
        "MC-dropout 90% intervals covered 63% of test engines (ensemble 39%); predictive uncertainty standard deviation (σ) correlated positively "
        "with absolute error (r = 0.379, p &lt; 0.001). Finally, an exploratory conservative RUL shifting sensitivity analysis was conducted: "
        "at α = 1.0, the NASA score fell by 34.0% (from 419.6 to 276.8) and late predictions fell from 57.0% to 32.0% (and down to 19.0% at α = 2.0). "
        "Shifting up to α ≈ 1.0 acts initially as a directional bias correction on 57% late predictions (improving RMSE from 14.00 down to 13.39 at α = 0.6 and 13.79 at α = 1.0), "
        "with real accuracy costs beginning beyond α &gt; 1.2 (+1.10 cycles at α = 1.5 and +3.12 cycles at α = 2.0). Operational α* will be calibrated on validation in Sprint 4."
    )"""

    new_pdf_exec = """    exec_summary_text = (
        "<b>Executive Summary:</b> Sprint 3 elevates the prognostic framework from single-regime sea-level baselines (FD001) "
        "to the complete multi-operating regime flight envelopes and compound failure modes of NASA C-MAPSS (FD001–FD004, 265,963 records). "
        "To reduce single-run evaluation vulnerabilities identified in Sprint 2, all models were evaluated across <b>5 fixed random seeds</b> "
        "(42, 123, 456, 789, 2026), reporting <b>mean ± std</b>. In multi-condition subsets (FD002 and FD004), the baseline Stacked LSTM leads "
        "Random Forest by 0.76 and 0.60 cycles respectively—within approximately one standard deviation of model runs. "
        "A dedicated clustering ablation on FD002 confirms that 6-cluster KMeans regime normalization improves RMSE by 2.46 cycles (12.2%) and NASA score by 44.7% over global scaling. "
        "Hyperparameter optimization with Optuna strictly on validation engines identified an optimal configuration (window 40, hidden 32/64, lr 0.0059; "
        "Val RMSE 11.31; single test evaluation 13.52 cycles; confirmed across 5 seeds at 14.50 ± 0.94 cycles). "
        "Epistemic uncertainty was quantified via Monte Carlo Dropout (50 passes) and Deep Ensembles on baseline Stacked LSTM (Seed 42, Window 30): "
        "MC-dropout 90% intervals covered 63% of test engines (ensemble 39%); uncertainty standard deviation (σ) correlates moderately with absolute error "
        "(r = 0.38, ρ = 0.42, p &lt; 0.001), explaining ~14% of error variance. Finally, an exploratory conservative RUL shifting sensitivity analysis was conducted: "
        "at α = 1.0, the NASA score fell by 34.0% (from 419.6 to 276.8) and late predictions fell from 57.0% to 32.0% (and down to 19.0% at α = 2.0). "
        "Shifting up to α ≈ 1.0 acts initially as a directional bias correction on 57% late predictions (improving RMSE from 14.00 down to 13.39 at α = 0.6 and 13.79 at α = 1.0), "
        "with genuine accuracy costs beginning from about α ≈ 1.1–1.2 (+1.10 cycles at α = 1.5 and +3.12 cycles at α = 2.0). Operational α* and σ recalibration follow in Sprint 4."
    )"""
    assert old_pdf_exec in content, "Failed to find old_pdf_exec in make_sprint3_report.py"
    content = content.replace(old_pdf_exec, new_pdf_exec, 1)

    # Overall status sentence in PDF
    old_task_intro = 'story.append(Paragraph("1. Status Update: Sprint 3 Tasks Against Project Plan", s["h1"]))'
    new_task_intro = """story.append(Paragraph("1. Status Update: Sprint 3 Tasks Against Project Plan", s["h1"]))
    story.append(Paragraph("<b>Overall status vs. plan:</b> On track. All planned Sprint 3 tasks (3.1–3.5) have been executed, verified, and documented with zero synthetic fallbacks and leak-free validation protocols.", s["body"]))"""
    assert old_task_intro in content, "Failed to find old_task_intro in make_sprint3_report.py"
    content = content.replace(old_task_intro, new_task_intro, 1)

    # Section 2 wording
    content = content.replace(
        "causing all sensors to fluctuate dynamically across the flight envelope.",
        "causing most sensors to fluctuate dynamically across the flight envelope."
    )
    content = content.replace(
        'Paragraph("5 channels (s1, s5, s16, s18, s19; constant within each operating cluster)", s["table_cell"])',
        'Paragraph("5 channels (s1, s5, s16, s18, s19; constant in single sea-level regime)", s["table_cell"])'
    )

    # Padding count note verified
    content = content.replace(
        "12 engines in FD002 and 16 in FD004 would require padding",
        "verified by test sequence counts: exactly 12 engines in FD002 (min length 21) and 16 in FD004 (min length 19) have < 40 cycles and require left zero-padding"
    )

    # Section 5 & 6 Hedged wording
    old_unc_p2 = "confirm that uncertainty standard deviation σ reliably scales with actual prediction error magnitude."
    new_unc_p2 = "confirm that predictive uncertainty standard deviation σ correlates moderately with actual prediction error magnitude (r = 0.38, ρ = 0.42, p &lt; 0.001, explaining ~14% of error variance). Limitations: evaluated on FD001 test fleet (N=100) using simulated C-MAPSS data."
    assert old_unc_p2 in content, "Failed to find old_unc_p2 in make_sprint3_report.py"
    content = content.replace(old_unc_p2, new_unc_p2, 1)

    old_top10_p2 = "substantially higher than the fleet mean σ of <b>7.04 cycles</b>."
    new_top10_p2 = "somewhat higher than the fleet mean σ of <b>7.04 cycles</b>, consistent with moderate positive correlation (r = 0.38)."
    assert old_top10_p2 in content, "Failed to find old_top10_p2 in make_sprint3_report.py"
    content = content.replace(old_top10_p2, new_top10_p2, 1)

    old_shift_bias2 = "The real accuracy cost begins beyond α &gt; 1.2, rising to 15.10 at α = 1.5 and 17.12 at α = 2.0 (+3.12 cycles)"
    new_shift_bias2 = "The real accuracy cost begins from about α ≈ 1.1–1.2 (RMSE rising to 14.21 at α = 1.2 vs 14.00 baseline), reaching 15.10 at α = 1.5 and 17.12 at α = 2.0 (+3.12 cycles)"
    assert old_shift_bias2 in content, "Failed to find old_shift_bias2 in make_sprint3_report.py"
    content = content.replace(old_shift_bias2, new_shift_bias2, 1)

    # Sprint 4 dates and calibration step in PDF
    old_s4_heading = 'story.append(Paragraph("<b>Sprint 4 Architectural Roadmap (Cost-Aware Decision Support Layer):</b>", s["h2"]))'
    new_s4_heading = """story.append(Paragraph("<b>Sprint 4 Architectural Roadmap: Cost-Aware Maintenance Decision Support Layer (Sprint 4: 7–21 Dec 2026; Progress Report 4 due 21 Dec 2026):</b>", s["h2"]))
    story.append(Paragraph("• <b>Validation Recalibration of Sigma (Critical Pre-Condition):</b> Because empirical coverage is currently 63.0% (over-confident), recalibrate σ on validation engines (e.g., via conformal prediction or temperature scaling to achieve 90% coverage) before using it in the operational replacement threshold rule.", s["bullet"]))"""
    assert old_s4_heading in content, "Failed to find old_s4_heading in make_sprint3_report.py"
    content = content.replace(old_s4_heading, new_s4_heading, 1)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("✓ Successfully updated scripts/make_sprint3_report.py")

if __name__ == "__main__":
    update_report_md()
    update_deliverables_md()
    update_make_sprint3_report_py()
