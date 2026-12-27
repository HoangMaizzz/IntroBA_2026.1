"""Score the holdout periods through the API code, compare with training, and set the deployed thresholds."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from app.api.predictor import FraudPredictor
from src.config import COST_CONFIG
from src.models.cost_sensitivity import choose_block_threshold
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds

SPLITS = {
    "val": "val_features.parquet",
    "test": "test_in_regime_features.parquet",
    "oot": "oot_drift_stream_features.parquet",
    "train": "train_features.parquet",
}
REVISION = "v3-serving-replay"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_digest(source):
    """Hash array values in row order, independently of Parquet compression."""
    state = hashlib.sha256()
    for name, dtype in (("step", "<i8"), ("amount", "<f8"), ("isFraud", "i1")):
        state.update(source[name].to_numpy(dtype=dtype).tobytes())
    return state.hexdigest()


def request_frame(frame):
    """Recover API inputs from cleaned rows and keep causal history inputs."""
    frame = frame.copy()
    frame.loc[frame["is_missing_age_sentinel"] == 1, "account_age_days"] = np.nan
    frame.loc[frame["is_missing_geoip"] == 1, "ip_to_billing_distance_km"] = np.nan
    return frame


def decisions(scores, thresholds):
    return (scores >= thresholds["tau_review"]).astype(np.int8) + (
        scores >= thresholds["tau_block"]
    )


def evaluate(root, processed):
    artifacts = root / "artifacts"
    reports = root / "reports"
    predictions = artifacts / "preds"
    predictions.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    predictor = FraudPredictor(artifacts)
    training = np.load(predictions / "champion_calibrated.npz", allow_pickle=False)
    scores, rows, audits = {}, {}, {}
    model_files = (
        "xgb.ubj", "tabular_resnet.onnx", "calibrators.joblib", "dl_scaler.joblib",
        "feature_spec.json", "cleaning_imputers.json", "model_selection_metadata.json",
    )
    model = predictor.selection_meta["champion_model_key"]
    thresholds = predictor.thresholds[model].copy()
    for split in ("val", "test", "oot"):
        path = processed / SPLITS[split]
        rows[split] = pd.read_parquet(path, columns=["step", "amount", "isFraud"])
        chunks = []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32768):
            _, calibrated, _ = predictor.predict_batch_arrays(request_frame(batch.to_pandas()))
            chunks.append(calibrated[model])
        scores[split] = np.concatenate(chunks)
        if not np.isfinite(scores[split]).all():
            raise ValueError(f"Non-finite serving scores for {split}")
        y = rows[split]["isFraud"].to_numpy()
        score = scores[split]
        offline = training[split]
        if offline.shape != score.shape:
            raise ValueError(f"{split}: the training run scored other rows")
        audit = {
            "rows": len(y), "row_sha256": source_digest(rows[split]), "parquet_sha256": digest(path),
            "average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "training_run_average_precision": float(average_precision_score(y, offline)),
            "training_vs_api_largest_score_gap": float(np.abs(offline - score).max()),
            "training_vs_api_decision_changes": int((decisions(offline, thresholds) != decisions(score, thresholds)).sum()),
        }
        audits[split] = audit
        print(split, audit, flush=True)
    training.close()

    val = rows["val"]
    validation = (val["isFraud"].to_numpy(), scores["val"], val["amount"].to_numpy(dtype="float64"))
    # Lowest cost if analysts never miss. Every model gets thresholds this way, so it is the fair comparison.
    policy = optimize_dual_thresholds(
        *validation, extra_thresholds=(*thresholds.values(), 1.0),
    )
    comparison = {key: min(1.0, policy[key]) for key in ("tau_review", "tau_block")}
    tau_block, block_choice = choose_block_threshold(validation, comparison["tau_review"])
    deployed = {"tau_review": comparison["tau_review"], "tau_block": tau_block}
    for split, frame in rows.items():
        result = evaluate_policy(
            frame["isFraud"].to_numpy(), scores[split], frame["amount"].to_numpy(dtype="float64"),
            **deployed,
        )
        audits[split]["policy"] = result
        audits[split]["guardrails_pass"] = (
            result["review_rate"] <= COST_CONFIG.max_review_rate
            and result["auto_block_fpr"] <= COST_CONFIG.target_max_fpr
        )
    if not audits["val"]["guardrails_pass"]:
        raise ValueError("Selected thresholds break validation guardrails")

    score_path = predictions / "serving_calibrated_v3.npz"
    np.savez_compressed(score_path, **scores)
    audit = {
        "revision": REVISION, "data_version": "v3", "model_name": model,
        "score_archive_sha256": digest(score_path), "artifact_sha256": {
            name: digest(artifacts / name) for name in model_files
        },
        "training_thresholds": thresholds, "comparison_thresholds": comparison,
        "thresholds": deployed, "block_threshold_choice": block_choice, "splits": audits,
    }
    (reports / "score_source_check.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    champion = {
        "revision": REVISION, "data_version": "v3", "model_name": model,
        "model_label": predictor.selection_meta["champion_label"],
        "tau_review": deployed["tau_review"], "tau_block": deployed["tau_block"],
        "comparison_thresholds": comparison,
        "test_auc_pr": audits["test"]["average_precision"],
        "threshold_selection": (
            "Validation only. Review: lowest estimated cost within the limits. Block: smallest worst-case regret "
            "when analysts catch 80% to 100% of reviewed fraud and a wrong block costs USD 15 to 500."
        ),
    }
    (artifacts / "champion.json").write_text(json.dumps(champion, indent=2) + "\n", encoding="utf-8")
    (reports / "cost_champion_v3.json").write_text(
        json.dumps({"champion": champion, "splits": audits}, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.processed_dir or args.root / "data/processed/v3")


if __name__ == "__main__":
    main()
