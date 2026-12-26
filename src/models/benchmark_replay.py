"""Score every saved model on the same v2 holdout rows and compare them on one table.

`reports/modeling_summary.json` keeps the scores of the original training run. The v2 context was
rebuilt afterwards, so those numbers cannot be compared with the served model. Here each saved model
scores the current v2 Parquet files, keeps its saved calibrator, and gets thresholds chosen on
validation under the same guardrails. Test and OOT are only measured.

Run with the serving requirements (scikit-learn 1.6) plus LightGBM: the saved Random Forest and
decision tree cannot be read by newer scikit-learn releases.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from app.api.predictor import FraudPredictor
from src.config import RANDOM_SEED
from src.models.champion_selection import meets_guardrails
from src.models.metrics_and_cost import apply_calibrator, evaluate_policy, optimize_dual_thresholds
from src.models.serving_replay import SPLITS, digest, request_frame

HOLDOUTS = ("val", "test", "oot")
LABELS = {
    "logreg": "Logistic Regression", "dt_shallow": "Decision Tree (depth 4)", "rf": "Random Forest",
    "xgb": "XGBoost", "lgbm": "LightGBM", "dl_tabular_resnet_focal": "TabularResNet",
    "gbdt_dl_blend": "Blend (20% XGBoost + 80% TabularResNet)",
}


def weighted_ap(y_sorted: np.ndarray, last_of_tie: np.ndarray, weight: np.ndarray) -> float:
    """Average precision for rows already sorted by descending score."""
    tp = np.cumsum(weight * y_sorted)[last_of_tie]
    total = np.cumsum(weight)[last_of_tie]
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    return float(np.sum(np.diff(tp, prepend=0.0) * precision) / tp[-1])


def bootstrap_ap(y: np.ndarray, scores: dict, draws: int = 100, seed: int = RANDOM_SEED) -> dict:
    """AP with a 95% Poisson-bootstrap interval. All models share the same resampled rows."""
    order = {name: np.argsort(-s, kind="stable") for name, s in scores.items()}
    prepared = {}
    for name, s in scores.items():
        ranked = s[order[name]]
        prepared[name] = (y[order[name]].astype(np.float64), np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True]))
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in scores}
    for _ in range(draws):
        weight = rng.poisson(1.0, len(y)).astype(np.float64)
        for name, (labels, ties) in prepared.items():
            samples[name].append(weighted_ap(labels, ties, weight[order[name]]))
    ones = np.ones(len(y))
    return {name: {"ap": weighted_ap(*prepared[name], ones),
                   "ci95": np.percentile(samples[name], [2.5, 97.5]).tolist()} for name in scores}


def score_split(path: Path, predictor: FraudPredictor, saved: dict) -> tuple[dict, dict]:
    ohe, spec = saved["ohe"], predictor.feature_spec
    parts: dict[str, list] = {name: [] for name in LABELS}
    target: dict[str, list] = {"y": [], "amount": []}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32_768):  # same batches as serving_replay
        frame = batch.to_pandas()
        x_tree, x_cont, _ = predictor.prepare_feature_matrices(request_frame(frame))
        _, calibrated, _ = predictor.predict_batch_arrays(request_frame(frame))
        x_int = x_tree.copy()
        for col in spec["categorical_cols"]:
            x_int[col] = x_int[col].astype(np.int32)
        x_linear = np.hstack([x_cont, ohe.transform(frame[spec["categorical_cols"]].astype(str)).astype(np.float32)])
        for name, matrix in (("logreg", x_linear), ("dt_shallow", x_int), ("rf", x_int), ("lgbm", x_tree)):
            raw = saved[name].predict_proba(matrix)[:, 1]
            parts[name].append(apply_calibrator(predictor.calibrators[name], raw))
        for name in ("xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"):
            parts[name].append(calibrated[name])
        target["y"].append(frame["isFraud"].to_numpy(np.int8))
        target["amount"].append(frame["amount"].to_numpy(np.float64))
    return ({k: np.concatenate(v) for k, v in parts.items()}, {k: np.concatenate(v) for k, v in target.items()})


def measure(y, score, amount, tau_review, tau_block) -> dict:
    fpr, tpr, _ = roc_curve(y, score)
    policy = evaluate_policy(y, score, amount, tau_review, tau_block)
    result = {
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_fpr_1pct": float(tpr[np.searchsorted(fpr, 0.01, side="right") - 1]),
        "total_cost_usd": policy["total_cost_usd"], "missed_frauds": policy["fn_count"],
        "review_rate": policy["review_rate"], "auto_block_fpr": policy["auto_block_fpr"],
        "guardrails_pass": bool(meets_guardrails(policy)),
    }
    for name, threshold in (("flagged", tau_review), ("auto_block", tau_block)):
        hit = score >= threshold
        result[name] = {"precision": float(precision_score(y, hit, zero_division=0)),
                        "recall": float(recall_score(y, hit, zero_division=0)),
                        "f1": float(f1_score(y, hit, zero_division=0))}
    return result


def run(root: Path, processed: Path) -> dict:
    artifacts = root / "artifacts"
    predictor = FraudPredictor(artifacts)
    saved = {name: joblib.load(artifacts / f"{name}.joblib") for name in ("logreg", "dt_shallow", "rf", "lgbm")}
    saved["ohe"] = joblib.load(artifacts / "linear_ohe.joblib")
    cache = root / "data/benchmark_replay"
    cache.mkdir(parents=True, exist_ok=True)
    scores, targets = {}, {}
    for split in HOLDOUTS:
        path = cache / f"{split}_{digest(processed / SPLITS[split])[:12]}.npz"
        if not path.is_file():
            split_scores, split_targets = score_split(processed / SPLITS[split], predictor, saved)
            np.savez(path, **split_scores, **split_targets)
        with np.load(path) as stored:
            scores[split] = {name: stored[name] for name in LABELS}
            targets[split] = {name: stored[name] for name in ("y", "amount")}
        print(f"scored {split}: {len(targets[split]['y']):,} rows", flush=True)

    champion = json.loads((artifacts / "champion.json").read_text(encoding="utf-8"))
    served = np.load(artifacts / "preds/serving_calibrated_v2.npz")
    for split in HOLDOUTS:
        # Library versions move a few rows across an isotonic step. Decisions must still agree.
        moved = sum(((served[split] >= champion[t]) != (scores[split]["gbdt_dl_blend"] >= champion[t])).sum()
                    for t in ("tau_review", "tau_block"))
        if moved > 1e-4 * len(served[split]):
            raise ValueError(f"{split}: {moved} decisions differ from the served archive")
        scores[split]["gbdt_dl_blend"] = served[split]
    ap = {split: bootstrap_ap(targets[split]["y"], scores[split]) for split in HOLDOUTS}
    models = {}
    for name, label in LABELS.items():
        if name == champion["model_name"]:
            tau = {k: champion[k] for k in ("tau_review", "tau_block")}
        else:
            best = optimize_dual_thresholds(targets["val"]["y"], scores["val"][name], targets["val"]["amount"])
            tau = {k: best[k] for k in ("tau_review", "tau_block")}
        models[name] = {"label": label, **tau, **{
            split: {**ap[split][name], **measure(targets[split]["y"], scores[split][name], targets[split]["amount"], **tau)}
            for split in HOLDOUTS}}
    eligible = [m for m in models if models[m]["val"]["guardrails_pass"]]
    return {
        "data_version": "v2",
        "note": "Saved models and calibrators scored on the current v2 files. Thresholds chosen on validation.",
        "parquet_sha256": {s: digest(processed / SPLITS[s]) for s in HOLDOUTS},
        "prevalence": {s: float(targets[s]["y"].mean()) for s in HOLDOUTS},
        "lowest_validation_cost": min(eligible, key=lambda m: models[m]["val"]["total_cost_usd"]),
        "deployed": champion["model_name"], "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    report = run(args.root, args.processed_dir or args.root / "data/processed/v2")
    (args.root / "reports/benchmark_replay_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, m in report["models"].items():
        print(f"{name:25} AP val/test/oot " + " ".join(f"{m[s]['ap']:.4f}" for s in HOLDOUTS)
              + " | cost " + " ".join(f"{m[s]['total_cost_usd']:>12,.0f}" for s in HOLDOUTS)
              + f" | val review {m['val']['review_rate']:.2%}")
    print("lowest validation cost:", report["lowest_validation_cost"])


if __name__ == "__main__":
    main()
