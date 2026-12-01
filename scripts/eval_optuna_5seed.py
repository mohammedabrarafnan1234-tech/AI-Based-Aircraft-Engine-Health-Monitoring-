#!/usr/bin/env python3
"""
Reproducible 5-Seed Evaluation of Optuna-Tuned Stacked LSTM (Trial 17) on FD001.

Uses the exact winning parameters from results/optuna_tuning_results.json
(study.best_trial.number = 17; W=40, hidden_dim1=32, hidden_dim2=64,
dropout=0.20, learning_rate=0.0058720422721734505) and the exact unified
trainer (src/models/unified_trainer.py, epochs=35, batch_size=128) across
the 5 fixed benchmark seeds [42, 123, 456, 789, 2026].

Saves results to results/optuna_tuned_5seed.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.multicondition_preprocess import load_and_preprocess_subset
from src.models.unified_trainer import train_and_evaluate_model

SEEDS = [42, 123, 456, 789, 2026]


def main():
    with open("results/optuna_tuning_results.json") as f:
        opt = json.load(f)

    lstm_opt = opt["lstm"]
    bp = lstm_opt["best_params"]
    best_trial = min(lstm_opt["trials"], key=lambda t: t["value"])
    best_trial_num = best_trial["number"]

    print("=" * 85)
    print(f"5-SEED EVALUATION OF OPTUNA-TUNED STACKED LSTM (FD001, Best Trial #{best_trial_num})")
    print(f"Best Params: {bp}")
    print("=" * 85)

    data = load_and_preprocess_subset(
        data_dir="data/raw", subset="FD001", window_size=bp["window_size"], rul_max=125.0
    )
    params = {k: v for k, v in bp.items() if k != "window_size"}

    runs = []
    for seed in SEEDS:
        res = train_and_evaluate_model(
            model_name="lstm",
            data=data,
            seed=seed,
            params=params,
            epochs=35,
            batch_size=128,
            rul_max=125.0,
            verbose=True,
        )
        runs.append(
            {
                "seed": seed,
                "val_rmse": res["val_metrics"]["rmse"],
                "val_nasa": res["val_metrics"]["nasa_score"],
                "test_rmse": res["test_metrics"]["rmse"],
                "test_nasa": res["test_metrics"]["nasa_score"],
                "test_mae": res["test_metrics"]["mae"],
                "late_pct": res["test_metrics"]["late_pct"],
                "train_time": float(np.round(res["train_time"], 2)),
            }
        )

    test_rmses = [r["test_rmse"] for r in runs]
    test_nasas = [r["test_nasa"] for r in runs]
    val_rmses = [r["val_rmse"] for r in runs]
    test_maes = [r["test_mae"] for r in runs]
    late_pcts = [r["late_pct"] for r in runs]

    summary = {
        "model": "Optuna-Tuned Stacked LSTM",
        "subset": "FD001",
        "best_trial_number": best_trial_num,
        "best_params": bp,
        "epochs": 35,
        "batch_size": 128,
        "seeds": SEEDS,
        "val_rmse_mean": float(np.round(np.mean(val_rmses), 2)),
        "val_rmse_std_ddof0": float(np.round(np.std(val_rmses, ddof=0), 2)),
        "val_rmse_std_ddof1": float(np.round(np.std(val_rmses, ddof=1), 2)),
        "test_rmse_mean": float(np.round(np.mean(test_rmses), 2)),
        "test_rmse_std_ddof0": float(np.round(np.std(test_rmses, ddof=0), 2)),
        "test_rmse_std_ddof1": float(np.round(np.std(test_rmses, ddof=1), 2)),
        "test_nasa_mean": float(np.round(np.mean(test_nasas), 1)),
        "test_nasa_std_ddof0": float(np.round(np.std(test_nasas, ddof=0), 1)),
        "test_nasa_std_ddof1": float(np.round(np.std(test_nasas, ddof=1), 1)),
        "test_mae_mean": float(np.round(np.mean(test_maes), 2)),
        "test_mae_std_ddof0": float(np.round(np.std(test_maes, ddof=0), 2)),
        "late_pct_mean": float(np.round(np.mean(late_pcts), 1)),
        "late_pct_std_ddof0": float(np.round(np.std(late_pcts, ddof=0), 1)),
        "runs": runs,
    }

    out_path = "results/optuna_tuned_5seed.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 85)
    print(f"TUNED LSTM (Trial #{best_trial_num}, 5 Seeds):")
    print(f"  Val  RMSE: {summary['val_rmse_mean']:.2f} ± {summary['val_rmse_std_ddof0']:.2f} (ddof=0) | ± {summary['val_rmse_std_ddof1']:.2f} (ddof=1)")
    print(f"  Test RMSE: {summary['test_rmse_mean']:.2f} ± {summary['test_rmse_std_ddof0']:.2f} (ddof=0) | ± {summary['test_rmse_std_ddof1']:.2f} (ddof=1)")
    print(f"  Test NASA: {summary['test_nasa_mean']:.1f} ± {summary['test_nasa_std_ddof0']:.1f} (ddof=0) | ± {summary['test_nasa_std_ddof1']:.1f} (ddof=1)")
    print(f"✓ Saved to {out_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
