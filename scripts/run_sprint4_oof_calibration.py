#!/usr/bin/env python3
"""
Sprint 4 Task 4.1: 5-Fold Out-of-Fold LSTM (5 Seeds) & Split Conformal Calibration.

Executes:
1. 5-fold cross-validation split strictly by engine across all 100 FD001 training
   engines over 5 fixed random seeds [42, 123, 456, 789, 2026] using the Sprint 3
   champion architecture (default W=30 Stacked LSTM: 64/32 hidden units, dropout 0.20,
   lr=0.001, epochs=16, batch_size=128).
   - Within each fold: 20 held-out OOF engines, 64 training engines, 16 early-stopping
     validation engines (zero engine overlap verified by assert).
   - Runs 50-pass MC Dropout on every monitored cycle (t=30..L_e) of every OOF engine,
     saving full trajectories to results/sprint4_oof_predictions.npz.
2. Separate-Calibration Split Conformal Experiment (64 train / 16 early-stop / 20 separate
   calibration engines) evaluated on the 100 FD001 test engines at 50%, 60%, 70%, 80%,
   90%, and 95% nominal levels with 2,000-sample bootstrap 95% CIs.
3. 5-Fold OOF Conformal Calibration applied to Sprint 3's lstm_fd001_mc.csv (showing
   exact before/after calibration from 63.0% raw 90% coverage on the 100 test engines).
4. Saves versioned champion artifact (model.pt, preprocessor.json, calibration.json)
   to models/champion_lstm_w30/ for the FastAPI inference service.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.multicondition_preprocess import COLUMN_NAMES, MultiConditionPreprocessor
from src.models.unified_trainer import train_and_evaluate_model, set_seed
from src.uncertainty.conformal import (
    fit_split_conformal,
    evaluate_coverage_levels,
    compute_standardized_residuals,
)

SEEDS = [42, 123, 456, 789, 2026]
N_FOLDS = 5
WINDOW_SIZE = 30
RUL_MAX = 125.0
MC_PASSES = 50
EPOCHS = 16
BATCH_SIZE = 128


def evaluate_mc_dropout_fast(model, X: np.ndarray, n_passes: int = 50, rul_max: float = 125.0, batch_size: int = 2048):
    """Runs M stochastic forward passes with dropout active, using large mini-batches."""
    model.train()
    device = next(model.parameters()).device
    n = len(X)
    all_preds = np.empty((n_passes, n), dtype=np.float32)
    x_tensor = torch.tensor(X, dtype=torch.float32, device=device)

    with torch.no_grad():
        for p_idx in range(n_passes):
            if n <= batch_size:
                pred = model(x_tensor).cpu().numpy()
            else:
                out_chunks = [
                    model(x_tensor[start:start + batch_size]).cpu().numpy()
                    for start in range(0, n, batch_size)
                ]
                pred = np.concatenate(out_chunks)
            all_preds[p_idx] = np.clip(pred, 0.0, rul_max)

    mu = np.mean(all_preds, axis=0)
    sigma = np.std(all_preds, axis=0)  # ddof=0 consistent with Sprint 3
    return mu, sigma


def build_unit_windows_with_cycles(pre: MultiConditionPreprocessor, df_norm: pd.DataFrame, unit_list):
    """Generates sliding windows plus metadata arrays (unit_id, cycle, lifetime, true_rul_raw, true_rul_capped)."""
    X_list, unit_ids, cycles_list, lifetimes_list, y_raw_list, y_cap_list = [], [], [], [], [], []
    for u in unit_list:
        u_df = df_norm[df_norm["unit_number"] == u].sort_values("time_cycle")
        max_c = int(u_df["time_cycle"].max())
        feats = u_df[pre.retained_sensors].values.astype(np.float32)
        cyc = u_df["time_cycle"].values.astype(np.int32)
        n_c = len(cyc)
        for start in range(n_c - pre.window_size + 1):
            end = start + pre.window_size
            cur_c = int(cyc[end - 1])
            rul_raw = float(max_c - cur_c)
            X_list.append(feats[start:end])
            unit_ids.append(int(u))
            cycles_list.append(cur_c)
            lifetimes_list.append(max_c)
            y_raw_list.append(rul_raw)
            y_cap_list.append(min(pre.rul_max, rul_raw))
    return (
        np.array(X_list, dtype=np.float32),
        np.array(unit_ids, dtype=np.int32),
        np.array(cycles_list, dtype=np.int32),
        np.array(lifetimes_list, dtype=np.int32),
        np.array(y_raw_list, dtype=np.float32),
        np.array(y_cap_list, dtype=np.float32),
    )


def make_engine_folds(all_units, n_folds: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    shuffled = np.array(sorted(all_units), dtype=int)
    rng.shuffle(shuffled)
    folds = [sorted(f.tolist()) for f in np.array_split(shuffled, n_folds)]
    # Verify strict disjointness and complete coverage
    seen = set()
    for f in folds:
        assert len(seen.intersection(f)) == 0, "Engine leak detected across folds!"
        seen.update(f)
    assert seen == set(all_units), "Folds do not cover all engines!"
    return folds


def main():
    t_start = time.time()
    torch.set_num_threads(4)
    os.makedirs("results", exist_ok=True)
    os.makedirs("models/champion_lstm_w30", exist_ok=True)

    df_train = pd.read_csv("data/raw/train_FD001.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    df_test = pd.read_csv("data/raw/test_FD001.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    y_test_raw = np.loadtxt("data/raw/RUL_FD001.txt", dtype=np.float32)
    y_test_cap = np.clip(y_test_raw, 0.0, RUL_MAX).astype(np.float32)

    all_units = sorted(df_train["unit_number"].unique().tolist())
    folds = make_engine_folds(all_units, n_folds=N_FOLDS, seed=42)

    print("=" * 90)
    print("SPRINT 4 TASK 4.1: 5-FOLD CV (x 5 SEEDS) OOF TRAJECTORIES & CONFORMAL CALIBRATION")
    print(f"Engines: {len(all_units)} | Folds: {N_FOLDS} (20 engines/fold) | Seeds: {SEEDS} | MC Passes: {MC_PASSES} | Threads: {torch.get_num_threads()}")
    print("=" * 90)

    # --------------------------------------------------------------------------
    # PART 1: 5-Fold x 5-Seed Out-of-Fold Full-Trajectory Predictions
    # --------------------------------------------------------------------------
    ckpt_path = "results/sprint4_oof_predictions.npz"
    oof_store = {}
    if os.path.exists(ckpt_path):
        loaded = np.load(ckpt_path)
        for k_arr in loaded.files:
            oof_store[k_arr] = loaded[k_arr]
        print(f"Resumed checkpoint from {ckpt_path} ({len(oof_store)} arrays).", flush=True)

    fold_summary_rows = []

    for seed in SEEDS:
        if f"seed_{seed}_mu" in oof_store and f"seed_{seed}_test_mu" in oof_store:
            y_s = oof_store[f"seed_{seed}_y_cap"]
            mu_s = oof_store[f"seed_{seed}_mu"]
            sig_s = oof_store[f"seed_{seed}_sigma"]
            fids_s = oof_store[f"seed_{seed}_fold_ids"]
            for k in range(N_FOLDS):
                mk = fids_s == k
                fold_summary_rows.append({
                    "seed": seed,
                    "fold": k,
                    "es_val_rmse": None,
                    "oof_rmse": round(float(np.sqrt(np.mean((mu_s[mk] - y_s[mk]) ** 2))), 3),
                    "oof_mean_sigma": round(float(sig_s[mk].mean()), 3),
                    "n_oof_windows": int(mk.sum()),
                })
            print(f"\n--- Seed {seed}: loaded from checkpoint (OOF RMSE: {np.sqrt(np.mean((mu_s - y_s)**2)):.2f}) ---", flush=True)
            continue

        seed_t0 = time.time()
        s_unit_ids, s_fold_ids, s_cycles, s_lifetimes = [], [], [], []
        s_y_raw, s_y_cap, s_mu, s_sigma = [], [], [], []
        s_test_mus, s_test_sigs = [], []

        print(f"\n--- Seed {seed} (5-fold CV) ---")
        for k in range(N_FOLDS):
            oof_units = folds[k]
            rem_units = [u for fk in range(N_FOLDS) if fk != k for u in folds[fk]]
            # Deterministic 64 train / 16 early-stopping validation split
            train_units = rem_units[:64]
            es_val_units = rem_units[64:]

            # Strict zero-overlap assertion
            assert set(train_units).isdisjoint(es_val_units)
            assert set(train_units).isdisjoint(oof_units)
            assert set(es_val_units).isdisjoint(oof_units)

            pre = MultiConditionPreprocessor(subset="FD001", window_size=WINDOW_SIZE, rul_max=RUL_MAX)
            pre.fit(df_train, train_units=train_units)
            df_tr_norm = pre.normalize(df_train)
            df_te_norm = pre.normalize(df_test)

            X_tr, y_tr = pre.generate_windows(df_tr_norm, train_units)
            X_es, y_es = pre.generate_windows(df_tr_norm, es_val_units)
            X_oof, u_oof, cyc_oof, life_oof, yraw_oof, ycap_oof = build_unit_windows_with_cycles(
                pre, df_tr_norm, oof_units
            )
            X_test = pre.generate_test_windows(df_te_norm)

            data_fold = {
                "X_train_3d": X_tr,
                "y_train_3d": y_tr,
                "X_val_3d": X_es,
                "y_val_3d": y_es,
                "X_test_3d": X_oof,
                "y_test": ycap_oof,
            }
            res = train_and_evaluate_model(
                "lstm", data_fold, seed=seed, epochs=EPOCHS, batch_size=BATCH_SIZE, rul_max=RUL_MAX, verbose=False
            )
            set_seed(seed * 100 + k)
            mu_oof, sig_oof = evaluate_mc_dropout_fast(res["model"], X_oof, n_passes=MC_PASSES, rul_max=RUL_MAX)
            mu_te, sig_te = evaluate_mc_dropout_fast(res["model"], X_test, n_passes=MC_PASSES, rul_max=RUL_MAX)

            oof_rmse = float(np.sqrt(np.mean((mu_oof - ycap_oof) ** 2)))
            print(
                f"  [Seed {seed} | Fold {k}] ES Val RMSE: {res['val_metrics']['rmse']:.2f} | "
                f"OOF RMSE ({len(X_oof)} wins): {oof_rmse:.2f} | Mean σ: {sig_oof.mean():.2f} ({res['train_time']:.1f}s)",
                flush=True,
            )

            fold_summary_rows.append({
                "seed": seed,
                "fold": k,
                "es_val_rmse": res["val_metrics"]["rmse"],
                "oof_rmse": round(oof_rmse, 3),
                "oof_mean_sigma": round(float(sig_oof.mean()), 3),
                "n_oof_windows": int(len(X_oof)),
            })

            s_unit_ids.append(u_oof)
            s_fold_ids.append(np.full_like(u_oof, k))
            s_cycles.append(cyc_oof)
            s_lifetimes.append(life_oof)
            s_y_raw.append(yraw_oof)
            s_y_cap.append(ycap_oof)
            s_mu.append(mu_oof)
            s_sigma.append(sig_oof)
            s_test_mus.append(mu_te)
            s_test_sigs.append(sig_te)

        oof_store[f"seed_{seed}_unit_ids"] = np.concatenate(s_unit_ids)
        oof_store[f"seed_{seed}_fold_ids"] = np.concatenate(s_fold_ids)
        oof_store[f"seed_{seed}_cycles"] = np.concatenate(s_cycles)
        oof_store[f"seed_{seed}_lifetimes"] = np.concatenate(s_lifetimes)
        oof_store[f"seed_{seed}_y_raw"] = np.concatenate(s_y_raw)
        oof_store[f"seed_{seed}_y_cap"] = np.concatenate(s_y_cap)
        oof_store[f"seed_{seed}_mu"] = np.concatenate(s_mu)
        oof_store[f"seed_{seed}_sigma"] = np.concatenate(s_sigma)
        # Mean across 5 fold models on the 100 test engines
        oof_store[f"seed_{seed}_test_mu"] = np.mean(s_test_mus, axis=0)
        oof_store[f"seed_{seed}_test_sigma"] = np.mean(s_test_sigs, axis=0)

        # Save incremental checkpoint after each seed
        np.savez_compressed("results/sprint4_oof_predictions.npz", **oof_store)
        print(f"  => Seed {seed} completed in {time.time() - seed_t0:.1f}s (checkpoint saved).", flush=True)

    # --------------------------------------------------------------------------
    # PART 2: Pure 3-Way Split (64 Train / 16 Early-Stop / 20 Separate Calibration)
    #         + Save Versioned Champion Artifact for FastAPI Serving
    # --------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("PART 2: SEPARATE CALIBRATION SPLIT (64 Train / 16 Early-Stop / 20 Calibration) -> TEST")
    print("=" * 90)
    train_u = all_units[:64]
    es_u = all_units[64:80]
    cal_u = all_units[80:100]
    assert set(train_u).isdisjoint(es_u) and set(train_u).isdisjoint(cal_u) and set(es_u).isdisjoint(cal_u)

    pre_champ = MultiConditionPreprocessor(subset="FD001", window_size=WINDOW_SIZE, rul_max=RUL_MAX)
    pre_champ.fit(df_train, train_units=train_u)
    df_tr_norm_c = pre_champ.normalize(df_train)
    df_te_norm_c = pre_champ.normalize(df_test)

    X_tr_c, y_tr_c = pre_champ.generate_windows(df_tr_norm_c, train_u)
    X_es_c, y_es_c = pre_champ.generate_windows(df_tr_norm_c, es_u)
    X_cal_c, u_cal_c, cyc_cal_c, _, _, ycap_cal_c = build_unit_windows_with_cycles(pre_champ, df_tr_norm_c, cal_u)
    X_test_c = pre_champ.generate_test_windows(df_te_norm_c)

    champ_res = train_and_evaluate_model(
        "lstm",
        {
            "X_train_3d": X_tr_c, "y_train_3d": y_tr_c,
            "X_val_3d": X_es_c, "y_val_3d": y_es_c,
            "X_test_3d": X_test_c, "y_test": y_test_cap,
        },
        seed=42, epochs=20, batch_size=BATCH_SIZE, rul_max=RUL_MAX, verbose=True,
    )

    set_seed(42)
    mu_cal_c, sig_cal_c = evaluate_mc_dropout_fast(champ_res["model"], X_cal_c, n_passes=MC_PASSES, rul_max=RUL_MAX)
    mu_test_c, sig_test_c = evaluate_mc_dropout_fast(champ_res["model"], X_test_c, n_passes=MC_PASSES, rul_max=RUL_MAX)

    # Fit conformal on interior non-clipped cycles of the 20 separate calibration engines
    int_c = (sig_cal_c >= 1.0) & (mu_cal_c > 1.0) & (mu_cal_c < 124.0)
    cal_fit_3way = fit_split_conformal(ycap_cal_c[int_c], mu_cal_c[int_c], sig_cal_c[int_c])
    test_cov_3way = evaluate_coverage_levels(y_test_cap, mu_test_c, sig_test_c, cal_fit_3way)

    # --------------------------------------------------------------------------
    # PART 3: 5-Fold OOF Conformal Calibration -> Applied to Sprint 3 Champion
    #         (lstm_fd001_mc.csv: 63.0% raw 90% coverage -> Calibrated!)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("PART 3: 5-FOLD OOF CONFORMAL CALIBRATION APPLIED TO FD001 TEST FLEET")
    print("=" * 90)

    # Fit conformal on Seed 42 interior non-clipped OOF predictions (all 100 training engines)
    oof_y_42 = oof_store["seed_42_y_cap"]
    oof_mu_42 = oof_store["seed_42_mu"]
    oof_sig_42 = oof_store["seed_42_sigma"]
    int_42 = (oof_sig_42 >= 1.0) & (oof_mu_42 > 1.0) & (oof_mu_42 < 124.0)
    cal_fit_oof_42 = fit_split_conformal(oof_y_42[int_42], oof_mu_42[int_42], oof_sig_42[int_42])

    # Also fit across all 5 seeds pooled interior OOF (100 engines x 5 seeds)
    oof_y_all = np.concatenate([oof_store[f"seed_{s}_y_cap"] for s in SEEDS])
    oof_mu_all = np.concatenate([oof_store[f"seed_{s}_mu"] for s in SEEDS])
    oof_sig_all = np.concatenate([oof_store[f"seed_{s}_sigma"] for s in SEEDS])
    int_all = (oof_sig_all >= 1.0) & (oof_mu_all > 1.0) & (oof_mu_all < 124.0)
    cal_fit_oof_all = fit_split_conformal(oof_y_all[int_all], oof_mu_all[int_all], oof_sig_all[int_all])

    # Evaluate on Sprint 3's exact lstm_fd001_mc.csv (100 FD001 test engines)
    df_s3_mc = pd.read_csv("lstm_fd001_mc.csv")
    test_cov_s3_mc = evaluate_coverage_levels(
        df_s3_mc["true_rul"].values,
        df_s3_mc["mean"].values,
        df_s3_mc["sigma"].values,
        cal_fit_oof_42,
    )

    # Evaluate 5-fold OOF conformal calibration across each seed's 5-fold-averaged test predictions
    seed_test_cov90_before, seed_test_cov90_after = [], []
    for s in SEEDS:
        ys, mus, sigs = oof_store[f"seed_{s}_y_cap"], oof_store[f"seed_{s}_mu"], oof_store[f"seed_{s}_sigma"]
        ints = (sigs >= 1.0) & (mus > 1.0) & (mus < 124.0)
        c_fit_s = fit_split_conformal(ys[ints], mus[ints], sigs[ints])
        rows_s = evaluate_coverage_levels(
            y_test_cap, oof_store[f"seed_{s}_test_mu"], oof_store[f"seed_{s}_test_sigma"], c_fit_s, levels=(0.50, 0.80, 0.90)
        )
        r90 = [r for r in rows_s if r["nominal_pct"] == 90][0]
        seed_test_cov90_before.append(r90["raw_coverage_pct"])
        seed_test_cov90_after.append(r90["conformal_coverage_pct"])

    # Also compute OOF nested coverage (each fold k calibrated on the other 4 folds, evaluated on fold k)
    oof_nested_rows_by_seed = []
    for s in SEEDS:
        fids = oof_store[f"seed_{s}_fold_ids"]
        y_s = oof_store[f"seed_{s}_y_cap"]
        mu_s = oof_store[f"seed_{s}_mu"]
        sig_s = oof_store[f"seed_{s}_sigma"]
        int_s = (sig_s >= 1.0) & (mu_s > 1.0) & (mu_s < 124.0)
        raw_hits = {50: [], 80: [], 90: []}
        cal_hits = {50: [], 80: [], 90: []}
        for k in range(N_FOLDS):
            tr_m = (fids != k) & int_s
            te_m = (fids == k) & int_s
            c_fit_k = fit_split_conformal(y_s[tr_m], mu_s[tr_m], sig_s[tr_m], levels=(0.50, 0.80, 0.90))
            res_k = evaluate_coverage_levels(y_s[te_m], mu_s[te_m], sig_s[te_m], c_fit_k, levels=(0.50, 0.80, 0.90), n_boot=100)
            for r in res_k:
                lvl = r["nominal_pct"]
                raw_hits[lvl].append(r["raw_coverage_pct"])
                cal_hits[lvl].append(r["conformal_coverage_pct"])
        oof_nested_rows_by_seed.append({
            "seed": s,
            "raw_50": round(float(np.mean(raw_hits[50])), 1),
            "cal_50": round(float(np.mean(cal_hits[50])), 1),
            "raw_80": round(float(np.mean(raw_hits[80])), 1),
            "cal_80": round(float(np.mean(cal_hits[80])), 1),
            "raw_90": round(float(np.mean(raw_hits[90])), 1),
            "cal_90": round(float(np.mean(cal_hits[90])), 1),
        })

    # Print clear summary tables
    print("\n[A] Sprint 3 Champion (lstm_fd001_mc.csv) — FD001 Test Fleet (N=100) Before vs. After OOF Conformal:")
    print(f"    OOF Calibration Fit (Seed 42, n={cal_fit_oof_42['n_calibration']} windows): q_90={cal_fit_oof_42['quantiles']['90']:.3f}, sigma_scale={cal_fit_oof_42['sigma_scale_90']:.3f}")
    for r in test_cov_s3_mc:
        print(
            f"    Nominal {r['nominal_pct']:2d}% | Raw: {r['raw_coverage_pct']:5.1f}% (CI {r['raw_ci95']}, w={r['raw_width']:4.1f}) "
            f"-> Conformal: {r['conformal_coverage_pct']:5.1f}% (CI {r['conformal_ci95']}, w={r['conformal_width']:4.1f}) "
            f"| Scaled-σ: {r['scaled_coverage_pct']:5.1f}% (w={r['scaled_width']:4.1f})"
        )

    print("\n[B] Separate 3-Way Split (64 Train / 16 ES-Val / 20 Calibration) -> FD001 Test Fleet (N=100):")
    print(f"    3-Way Calibration Fit (20 cal engines, n={cal_fit_3way['n_calibration']} windows): q_90={cal_fit_3way['quantiles']['90']:.3f}, sigma_scale={cal_fit_3way['sigma_scale_90']:.3f}")
    for r in test_cov_3way:
        print(
            f"    Nominal {r['nominal_pct']:2d}% | Raw: {r['raw_coverage_pct']:5.1f}% (CI {r['raw_ci95']}, w={r['raw_width']:4.1f}) "
            f"-> Conformal: {r['conformal_coverage_pct']:5.1f}% (CI {r['conformal_ci95']}, w={r['conformal_width']:4.1f})"
        )

    # Save Calibration JSON
    cal_results = {
        "subset": "FD001",
        "model": "Default Stacked LSTM (W=30, 64/32 hidden, dropout=0.20, lr=0.001)",
        "seeds": SEEDS,
        "n_folds": N_FOLDS,
        "mc_passes": MC_PASSES,
        "std_convention": "population standard deviation (np.std, ddof=0)",
        "fold_summary": fold_summary_rows,
        "oof_nested_coverage_by_seed": oof_nested_rows_by_seed,
        "oof_nested_coverage_summary": {
            lvl: {
                "raw_mean": round(float(np.mean([r[f"raw_{lvl}"] for r in oof_nested_rows_by_seed])), 1),
                "raw_std": round(float(np.std([r[f"raw_{lvl}"] for r in oof_nested_rows_by_seed], ddof=0)), 1),
                "cal_mean": round(float(np.mean([r[f"cal_{lvl}"] for r in oof_nested_rows_by_seed])), 1),
                "cal_std": round(float(np.std([r[f"cal_{lvl}"] for r in oof_nested_rows_by_seed], ddof=0)), 1),
            }
            for lvl in [50, 80, 90]
        },
        "sprint3_champion_oof_calibration": {
            "calibration_fit": cal_fit_oof_42,
            "calibration_fit_5seed_pooled": cal_fit_oof_all,
            "test_coverage_table": test_cov_s3_mc,
        },
        "three_way_split_64_16_20": {
            "train_engines": "1-64 (64 engines)",
            "early_stop_engines": "65-80 (16 engines)",
            "calibration_engines": "81-100 (20 engines)",
            "test_rmse_point": champ_res["test_metrics"]["rmse"],
            "test_nasa_point": champ_res["test_metrics"]["nasa_score"],
            "calibration_fit": cal_fit_3way,
            "test_coverage_table": test_cov_3way,
        },
        "five_seed_cv_test_cov90": {
            "raw_mean": round(float(np.mean(seed_test_cov90_before)), 1),
            "raw_std": round(float(np.std(seed_test_cov90_before, ddof=0)), 1),
            "cal_mean": round(float(np.mean(seed_test_cov90_after)), 1),
            "cal_std": round(float(np.std(seed_test_cov90_after, ddof=0)), 1),
        },
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    with open("results/sprint4_calibration_results.json", "w") as f:
        json.dump(cal_results, f, indent=2)
    print("\n✓ Saved calibration results to results/sprint4_calibration_results.json")

    # --------------------------------------------------------------------------
    # PART 4: Save Versioned Champion Model Artifact for FastAPI Service
    # --------------------------------------------------------------------------
    torch.save(champ_res["model"].state_dict(), "models/champion_lstm_w30/model.pt")
    with open("models/champion_lstm_w30/preprocessor.json", "w") as f:
        json.dump(
            {
                "subset": "FD001",
                "window_size": WINDOW_SIZE,
                "rul_max": RUL_MAX,
                "retained_sensors": pre_champ.retained_sensors,
                "global_scalers": {k: list(v) for k, v in pre_champ.global_scalers.items()},
                "architecture": {"input_dim": len(pre_champ.retained_sensors), "hidden_dim1": 64, "hidden_dim2": 32, "dropout": 0.20},
            },
            f,
            indent=2,
        )
    with open("models/champion_lstm_w30/calibration.json", "w") as f:
        json.dump(
            {
                "method": "Split conformal on standardized residuals |y - mu| / sigma (20 separate calibration engines 81-100)",
                "mc_passes": MC_PASSES,
                "quantiles": cal_fit_3way["quantiles"],
                "sigma_scale_90": cal_fit_3way["sigma_scale_90"],
                "default_cost_config": {"c_sched": 10000.0, "c_fail": 100000.0, "c_waste": 0.0},
            },
            f,
            indent=2,
        )
    print("✓ Saved versioned champion artifact to models/champion_lstm_w30/")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
