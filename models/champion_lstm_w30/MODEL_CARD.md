# Model Card: Champion Stacked LSTM (`champion_lstm_w30_v1`)

## Model Details
- **Architecture:** 2-layer PyTorch Stacked LSTM (`hidden_dim1=64`, `hidden_dim2=32`, `BatchNorm1d(32)`, `dropout=0.20`, Adam `lr=0.001`, `weight_decay=1e-4`).
- **Input:** Sliding window of `W = 30` consecutive flight cycles across the 14 informative NASA C-MAPSS FD001 sensors (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`), Min-Max scaled to `[0, 1]` using parameters fitted strictly on training engines (`preprocessor.json`).
- **Output:** Capped Remaining Useful Life (RUL, piecewise linear ceiling `125` cycles), 50-pass Monte Carlo Dropout epistemic standard deviation (`sigma`), split conformal 90% prediction interval (`calibration.json`), and renewal-cost failure risk `P(RUL <= h)`.

## Training & Calibration Splits (Zero Data Leakage)
- **Training engines:** FD001 units 1–64 (64 run-to-failure engines).
- **Early-stopping validation engines:** FD001 units 65–80 (16 engines).
- **Separate calibration engines:** FD001 units 81–100 (20 engines, never exposed to training or early stopping), used to fit standardized-residual split conformal quantiles `|y - mu| / sigma` and the Gaussian `sigma` scaling factor `c_90`.
- **Test set:** FD001 test fleet (100 independent truncated trajectories, evaluated once).

## Intended Use & Limitations
- **Intended Use:** Academic capstone demonstration of calibrated prognostic uncertainty and renewal-cost maintenance decision support on simulated turbofan telemetry.
- **Limitations:**
  1. Trained solely on NASA C-MAPSS FD001 (simulated sea-level HPC degradation; single operating regime and single fault mode).
  2. Real airline fleets exhibit sensor drift, missing channels, irregular sampling, and multiple concurrent fault modes requiring domain-specific re-training and continuous drift monitoring.
  3. Maintenance cost ratios (`C_sched`, `C_fail`, `C_waste`) are illustrative assumptions and must be replaced with airline/MRO-specific economic inputs before operational use.
