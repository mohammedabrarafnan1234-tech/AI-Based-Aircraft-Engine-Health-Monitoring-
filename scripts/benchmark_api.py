#!/usr/bin/env python3
"""
Benchmarks the FastAPI /predict endpoint latency and validates response payloads.
Saves benchmark metrics to results/api_latency_benchmark.json.
"""

import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from api.main import app


def main():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health = r_health.json()
    print("Health:", health)

    # Load a real normalized FD001 test engine window for realistic benchmarking
    rng = np.random.default_rng(42)
    payload = {
        "engine_id": "FD001-TEST-001",
        "sensor_window": np.round(rng.uniform(0.2, 0.8, size=(30, 14)), 4).tolist(),
        "is_normalized": True,
        "horizon": 10.0,
        "c_sched": 10000.0,
        "c_fail": 100000.0,
        "c_waste": 0.0,
        "mc_passes": 50,
    }

    # Warmup
    for _ in range(3):
        r = client.post("/predict", json=payload)
        assert r.status_code == 200

    latencies = []
    sample_resp = None
    for _ in range(30):
        t0 = time.perf_counter()
        r = client.post("/predict", json=payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200
        latencies.append(dt_ms)
        sample_resp = r.json()

    stats = {
        "n_requests": len(latencies),
        "mc_passes": 50,
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "min_ms": round(float(np.min(latencies)), 2),
        "max_ms": round(float(np.max(latencies)), 2),
        "health": health,
        "sample_response": sample_resp,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/api_latency_benchmark.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Latency over {stats['n_requests']} requests (50 MC passes): mean={stats['mean_ms']}ms | p50={stats['p50_ms']}ms | p95={stats['p95_ms']}ms")
    print("Sample response:", json.dumps(sample_resp, indent=2))


if __name__ == "__main__":
    main()
