"""Save payments of the test period for the demo: some of each decision, with more risky ones than real traffic."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.api.schemas import TransactionRequest
from src.models.serving_replay import SPLITS, decisions, request_frame


def generate(root, processed):
    policy = json.loads((root / "artifacts/champion.json").read_text(encoding="utf-8"))
    with np.load(root / "artifacts/preds/serving_calibrated_v3.npz", allow_pickle=False) as archive:
        p = archive["test"]
    sample = request_frame(pd.read_parquet(processed / SPLITS["test"]))
    rng = np.random.default_rng(42)
    records = []
    for code, decision, count in ((0, "AUTO_APPROVE", 120), (1, "MANUAL_REVIEW", 90), (2, "AUTO_BLOCK", 30)):
        indices = np.flatnonzero(decisions(p, policy) == code)
        for index in rng.choice(indices, count, replace=False):
            source = sample.iloc[index]
            values = {}
            for field in TransactionRequest.model_fields:
                if field not in source:
                    continue
                value = source[field]
                values[field] = None if pd.isna(value) else value
            # The predictor uses only whether the recipient has a merchant prefix.
            values["nameDest"] = "M_demo" if str(values.get("nameDest", "")).startswith("M") else "C_demo"
            values.pop("device_id", None)
            payload = TransactionRequest.model_validate(values).model_dump(mode="json")
            records.append({"transaction": payload, "decision": decision, "offline_probability": float(p[index])})
    target = root / "artifacts/demo_transactions.json"
    target.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    generate(args.root, args.processed_dir or args.root / "data/processed/v3")
