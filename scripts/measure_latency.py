"""Measure sequential /predict latency on the local API with persisted models."""
from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("reports/latency.json"))
    args = parser.parse_args()
    if args.requests < 1 or args.warmup < 0:
        parser.error("--requests must be positive and --warmup must be nonnegative")
    feature_spec = json.loads(Path("artifacts/feature_spec.json").read_text(encoding="utf-8"))
    transaction = {
        "type": "TRANSFER", "amount": 2500, "oldbalanceOrg": 5500, "oldbalanceDest": 1700,
        "prior_tx_count_24h": 2, "time_since_last_tx_hours": 6,
        "dev_hist_tx_count": 3, "dev_hist_amount_mean": 1200, "dev_tx_prev_step": 1,
    }
    saved_db = os.environ.get("FRAUD_DB_PATH")
    with TemporaryDirectory() as tmp:
        os.environ["FRAUD_DB_PATH"] = str(Path(tmp) / "fraud_ops.db")
        try:
            with TestClient(app) as client:
                health = client.get("/health")
                health.raise_for_status()
                model = health.json()["champion_model"]
                payload = {"transaction": transaction, "model_name": model, "log_to_queue": False}
                for _ in range(args.warmup):
                    client.post("/predict", json=payload).raise_for_status()
                elapsed = []
                for _ in range(args.requests):
                    start = perf_counter()
                    result = client.post("/predict", json=payload)
                    result.raise_for_status()
                    elapsed.append(1000 * (perf_counter() - start))
        finally:
            if saved_db is None:
                os.environ.pop("FRAUD_DB_PATH", None)
            else:
                os.environ["FRAUD_DB_PATH"] = saved_db
    percentiles = np.percentile(elapsed, [50, 95, 99])
    summary = {
        "data_version": feature_spec["data_version"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "Sequential in-process HTTP requests via FastAPI TestClient, no queue writes",
        "requests": args.requests, "warmup_requests": args.warmup,
        "model": model, "platform": platform.platform(), "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
        **dict(zip(("p50_ms", "p95_ms", "p99_ms"), (round(v, 3) for v in percentiles))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
