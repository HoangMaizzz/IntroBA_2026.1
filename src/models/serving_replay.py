"""Re-evaluate the deployed model on the chronological v2 holdout splits."""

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
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds

SPLITS = {
    "val": "val_features.parquet",
    "test": "test_in_regime_features.parquet",
    "oot": "oot_drift_stream_features.parquet",
    "train": "train_features.parquet",
}
MODEL = "gbdt_dl_blend"
REVISION = "v2-serving-replay"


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
    historical = np.load(predictions / "champion_calibrated.npz", allow_pickle=False)
    scores, rows, audits = {}, {}, {}
    model_files = (
        "xgb.ubj", "tabular_resnet.onnx", "calibrators.joblib", "dl_scaler.joblib",
        "feature_spec.json", "cleaning_imputers.json", "model_selection_metadata.json",
    )
    thresholds = predictor.thresholds[MODEL].copy()
    for split in ("val", "test", "oot"):
        path = processed / SPLITS[split]
        rows[split] = pd.read_parquet(path, columns=["step", "amount", "isFraud"])
        chunks = []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32768):
            _, calibrated, _ = predictor.predict_batch_arrays(request_frame(batch.to_pandas()))
            chunks.append(calibrated[MODEL])
        scores[split] = np.concatenate(chunks)
        if not np.isfinite(scores[split]).all():
            raise ValueError(f"Non-finite serving scores for {split}")
        y = rows[split]["isFraud"].to_numpy()
        old = historical[split]
        score = scores[split]
        audit = {
            "rows": len(y), "row_sha256": source_digest(rows[split]), "parquet_sha256": digest(path),
            "average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
        }
        if old.shape == score.shape:
            audit.update(
                previous_archive_ap_on_replay_rows=float(average_precision_score(y, old)),
                score_changes_gt_1e_6=int((np.abs(old - score) > 1e-6).sum()),
                previous_threshold_action_change_rate=float(
                    (decisions(old, thresholds) != decisions(score, thresholds)).mean()
                ),
                largest_score_delta=float(np.abs(old - score).max()),
            )
        audits[split] = audit
        print(split, audit, flush=True)
    historical.close()

    val = rows["val"]
    policy = optimize_dual_thresholds(
        val["isFraud"].to_numpy(), scores["val"], val["amount"].to_numpy(dtype="float64"),
        extra_thresholds=(*thresholds.values(), 1.0),
    )
    deployed = {key: min(1.0, policy[key]) for key in ("tau_review", "tau_block")}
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

    score_path = predictions / "serving_calibrated_v2.npz"
    np.savez_compressed(score_path, **scores)
    audit = {
        "revision": REVISION, "data_version": "v2", "model_name": MODEL,
        "score_archive_sha256": digest(score_path), "artifact_sha256": {
            name: digest(artifacts / name) for name in model_files
        },
        "historical_thresholds": thresholds, "thresholds": deployed, "splits": audits,
    }
    (reports / "score_source_check.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    champion = {
        "revision": REVISION, "data_version": "v2", "model_name": MODEL,
        "model_label": "20% XGBoost + 80% TabularResNet",
        "model_path": "artifacts/tabular_resnet.onnx",
        "xgb_model_path": "artifacts/xgb.ubj",
        "blend_weights": predictor.selection_meta["blend_weights"],
        "calibrator_path": "artifacts/calibrators.joblib",
        "calibrator_key": MODEL,
        "feature_list": predictor.all_feature_cols,
        "tau_review": deployed["tau_review"], "tau_block": deployed["tau_block"],
        "test_auc_pr": audits["test"]["average_precision"],
        "threshold_selection": "Lowest estimated cost on validation under review and false-block constraints.",
    }
    (artifacts / "champion.json").write_text(json.dumps(champion, indent=2) + "\n", encoding="utf-8")
    (reports / "cost_champion_v2.json").write_text(
        json.dumps({"champion": champion, "splits": audits}, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.processed_dir or args.root / "data/processed/v2")


if __name__ == "__main__":
    main()
