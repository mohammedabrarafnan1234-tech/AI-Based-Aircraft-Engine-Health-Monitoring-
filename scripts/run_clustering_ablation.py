#!/usr/bin/env python3
"""
Sprint 3 Task 3.2: Controlled FD002 Operating-Regime Clustering Ablation.

Compares identical Random Forest configurations from src/models/unified_trainer.py
(n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2,
max_features="sqrt") across the same 5 fixed random seeds [42, 123, 456, 789, 2026],
using the EXACT same 17 retained sensors, window size W=30, 80/20 engine split,
left zero-padding, and 102 tabular summary features:

  1. With 6-Cluster KMeans Normalization (identical to Sprint 3 benchmark RF on FD002)
  2. Without Clustering (Global Min-Max scaling fitted strictly on training engines)

Saves reproducible metrics to results/clustering_ablation_fd002.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.multicondition_preprocess import (
    COLUMN_NAMES,
    MultiConditionPreprocessor,
    load_and_preprocess_subset,
)
from src.models.unified_trainer import train_and_evaluate_model

SEEDS = [42, 123, 456, 789, 2026]


def build_unclustered_fd002(clustered_data: dict, data_dir: str = "data/raw") -> dict:
    """
    Constructs an identical FD002 dataset using the exact same train/val engine split,
    exact same 17 retained sensors, and exact same W=30 windowing & tabular features,
    replacing only 6-cluster KMeans normalization with global Min-Max normalization
    fitted strictly on training engines.
    """
    pre = clustered_data["preprocessor"]
    retained_sensors = list(pre.retained_sensors)
    train_units = list(pre.train_units)
    val_units = list(pre.val_units)

    df_train = pd.read_csv(
        os.path.join(data_dir, "train_FD002.txt"), sep=r"\s+", header=None, names=COLUMN_NAMES
    )
    df_test = pd.read_csv(
        os.path.join(data_dir, "test_FD002.txt"), sep=r"\s+", header=None, names=COLUMN_NAMES
    )

    df_train_fit = df_train[df_train["unit_number"].isin(train_units)]

    # Fit global Min-Max scalers strictly on training engines for the exact same 17 sensors
    global_scalers = {}
    for s in retained_sensors:
        min_v = float(df_train_fit[s].min())
        max_v = float(df_train_fit[s].max())
        if max_v - min_v < 1e-6:
            max_v = min_v + 1.0
        global_scalers[s] = (min_v, max_v)

    def apply_global_norm(df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()
        for s in retained_sensors:
            min_v, max_v = global_scalers[s]
            scaled = (df[s].to_numpy(dtype=np.float32) - min_v) / (max_v - min_v)
            df[s] = np.clip(scaled, 0.0, 1.0)
        return df

    df_train_norm = apply_global_norm(df_train)
    df_test_norm = apply_global_norm(df_test)

    # Reuse the exact same windowing and tabular feature extraction methods
    X_train_3d, y_train_3d = pre.generate_windows(df_train_norm, train_units)
    X_val_3d, y_val_3d = pre.generate_windows(df_train_norm, val_units)
    X_test_3d = pre.generate_test_windows(df_test_norm)

    X_train_tab = pre.extract_tabular_features(X_train_3d)
    X_val_tab = pre.extract_tabular_features(X_val_3d)
    X_test_tab = pre.extract_tabular_features(X_test_3d)

    return {
        "subset": "FD002",
        "retained_sensors": retained_sensors,
        "train_units": train_units,
        "val_units": val_units,
        "X_train_3d": X_train_3d,
        "y_train_3d": y_train_3d,
        "X_val_3d": X_val_3d,
        "y_val_3d": y_val_3d,
        "X_test_3d": X_test_3d,
        "y_test": clustered_data["y_test"],
        "X_train_tab": X_train_tab,
        "X_val_tab": X_val_tab,
        "X_test_tab": X_test_tab,
    }


def summarize_runs(runs: list) -> dict:
    rmses = [r["test_rmse"] for r in runs]
    nasas = [r["test_nasa"] for r in runs]
    maes = [r["test_mae"] for r in runs]
    lates = [r["late_pct"] for r in runs]
    return {
        "n_seeds": len(runs),
        "test_rmse_mean": float(np.round(np.mean(rmses), 2)),
        "test_rmse_std_ddof0": float(np.round(np.std(rmses, ddof=0), 2)),
        "test_rmse_std_ddof1": float(np.round(np.std(rmses, ddof=1), 2)),
        "test_nasa_mean": float(np.round(np.mean(nasas), 1)),
        "test_nasa_std_ddof0": float(np.round(np.std(nasas, ddof=0), 1)),
        "test_nasa_std_ddof1": float(np.round(np.std(nasas, ddof=1), 1)),
        "test_mae_mean": float(np.round(np.mean(maes), 2)),
        "test_mae_std_ddof0": float(np.round(np.std(maes, ddof=0), 2)),
        "late_pct_mean": float(np.round(np.mean(lates), 1)),
        "late_pct_std_ddof0": float(np.round(np.std(lates, ddof=0), 1)),
        "runs": runs,
    }


def main():
    print("=" * 85)
    print("FD002 CONTROLLED CLUSTERING ABLATION (BENCHMARK RANDOM FOREST, 5 SEEDS)")
    print("=" * 85)

    clustered_data = load_and_preprocess_subset(
        data_dir="data/raw", subset="FD002", window_size=30, rul_max=125.0
    )
    unclustered_data = build_unclustered_fd002(clustered_data, data_dir="data/raw")

    assert clustered_data["retained_sensors"] == unclustered_data["retained_sensors"]
    assert clustered_data["X_train_tab"].shape == unclustered_data["X_train_tab"].shape
    assert clustered_data["X_test_tab"].shape == unclustered_data["X_test_tab"].shape

    print(
        f"Verified identical controls: {len(clustered_data['retained_sensors'])} sensors "
        f"({clustered_data['retained_sensors']}), W=30, "
        f"X_train_tab={clustered_data['X_train_tab'].shape}, "
        f"X_test_tab={clustered_data['X_test_tab'].shape}"
    )

    results = {
        "subset": "FD002",
        "model": "Random Forest (benchmark config: n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, max_features='sqrt')",
        "window_size": 30,
        "n_sensors": len(clustered_data["retained_sensors"]),
        "retained_sensors": clustered_data["retained_sensors"],
        "n_train_engines": len(clustered_data["train_units"]),
        "n_val_engines": len(clustered_data["val_units"]),
        "n_test_engines": int(clustered_data["X_test_tab"].shape[0]),
        "seeds": SEEDS,
    }

    for label, dataset in [
        ("with_clustering", clustered_data),
        ("without_clustering", unclustered_data),
    ]:
        print(f"\n--- Running: {label} ---")
        runs = []
        for seed in SEEDS:
            res = train_and_evaluate_model(
                model_name="rf",
                data=dataset,
                seed=seed,
                rul_max=125.0,
                verbose=True,
            )
            runs.append(
                {
                    "seed": seed,
                    "val_rmse": res["val_metrics"]["rmse"],
                    "test_rmse": res["test_metrics"]["rmse"],
                    "test_nasa": res["test_metrics"]["nasa_score"],
                    "test_mae": res["test_metrics"]["mae"],
                    "late_pct": res["test_metrics"]["late_pct"],
                }
            )
        results[label] = summarize_runs(runs)

    c = results["with_clustering"]
    u = results["without_clustering"]

    rmse_diff = u["test_rmse_mean"] - c["test_rmse_mean"]
    nasa_diff = u["test_nasa_mean"] - c["test_nasa_mean"]

    results["comparison"] = {
        "rmse_reduction_cycles": float(np.round(rmse_diff, 2)),
        "rmse_reduction_pct_vs_unclustered": float(np.round(100.0 * rmse_diff / u["test_rmse_mean"], 1)),
        "rmse_increase_pct_when_removed": float(np.round(100.0 * rmse_diff / c["test_rmse_mean"], 1)),
        "nasa_reduction_points": float(np.round(nasa_diff, 1)),
        "nasa_reduction_pct_vs_unclustered": float(np.round(100.0 * nasa_diff / u["test_nasa_mean"], 1)),
        "nasa_increase_pct_when_removed": float(np.round(100.0 * nasa_diff / c["test_nasa_mean"], 1)),
    }

    os.makedirs("results", exist_ok=True)
    out_path = "results/clustering_ablation_fd002.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 85)
    print(f"WITH 6-CLUSTER KMEANS:   RMSE = {c['test_rmse_mean']:.2f} ± {c['test_rmse_std_ddof0']:.2f} (ddof=0) | NASA = {c['test_nasa_mean']:.1f} ± {c['test_nasa_std_ddof0']:.1f}")
    print(f"WITHOUT CLUSTERING:      RMSE = {u['test_rmse_mean']:.2f} ± {u['test_rmse_std_ddof0']:.2f} (ddof=0) | NASA = {u['test_nasa_mean']:.1f} ± {u['test_nasa_std_ddof0']:.1f}")
    cmp = results["comparison"]
    print(f"CLUSTERING REDUCTION:    RMSE -{cmp['rmse_reduction_cycles']:.2f} cycles (-{cmp['rmse_reduction_pct_vs_unclustered']:.1f}%) | NASA -{cmp['nasa_reduction_points']:.1f} (-{cmp['nasa_reduction_pct_vs_unclustered']:.1f}%)")
    print(f"REMOVAL PENALTY:         RMSE +{cmp['rmse_increase_pct_when_removed']:.1f}% | NASA +{cmp['nasa_increase_pct_when_removed']:.1f}%")
    print(f"✓ Saved to {out_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
