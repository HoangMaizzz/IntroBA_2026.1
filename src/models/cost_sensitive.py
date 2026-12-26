"""Example-dependent cost-sensitive learning on the v3 chronological splits.

The deployed XGBoost gives every payment the same weight. The brief's cost metric does not:
missing a fraud costs `amount + chargeback fee`. This experiment brings the amount in at two points.

1. Training: weight each fraud by the money it would lose. Every variant keeps the same settings,
   rows, histogram bins and early stopping, so only the weights differ. The `amount_*` variants keep
   the average fraud weight at 1, which isolates the effect of the amount from the effect of simply
   weighting fraud more.
2. Decision: replace the two fixed probability cut-offs with the cheapest expected action per
   transaction (approve, review or block).

Both points are measured under two assumptions: analysts catch every reviewed fraud (Module 5) or
90% of them (the capacity analysis). Policies are tuned again for each one.

The number of trees comes from the tuning window (the last days of train), then each model is refitted
on all of train. The variant, calibration and policies are chosen on validation. Test and OOT are only
measured. Nothing here changes the deployed model.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.config import COST_CONFIG, OUT_ROOT, RANDOM_SEED, TUNE_MIN_STEP, OpsConfig
from src.models.metrics_and_cost import apply_calibrator, fit_oof_calibrator, optimize_dual_thresholds

SPLITS = {"train": "train_features.parquet", "val": "val_features.parquet",
          "test": "test_in_regime_features.parquet", "oot": "oot_drift_stream_features.parquet"}
HOLDOUTS = ("val", "test", "oot")
APPROVE, REVIEW, BLOCK = 0, 1, 2
CATCH_RATES = {"catch_100pct": 1.0, "catch_90pct": OpsConfig().analyst_catch_rate}
CLASS_WEIGHT = 5.0
BASELINE = "unweighted"  # the strategy chosen for the deployed XGBoost
# Same settings as src/models/train_classical.py
PARAMS = dict(objective="binary:logistic", tree_method="hist", learning_rate=0.05, max_depth=6,
              max_delta_step=1.0, subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
              seed=RANDOM_SEED)
# Multipliers on the USD 4 review cost and USD 15 false-block cost inside the decision rule. Higher
# values keep the rule within the 5% review and 1% false-block limits. Reported costs never use them.
REVIEW_PRICES = (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0)
BLOCK_PRICES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1_000.0, 3_000.0, 10_000.0)


def miss_cost(amount: np.ndarray, cfg=COST_CONFIG) -> np.ndarray:
    return np.asarray(amount, dtype=np.float64) + cfg.chargeback_fee_usd


def training_weights(variant: str, y: np.ndarray, amount: np.ndarray, cfg=COST_CONFIG) -> np.ndarray:
    """Sample weights: legitimate rows stay at 1, fraud rows follow the variant."""
    weights = np.ones(len(y), dtype=np.float64)
    fraud = np.asarray(y) == 1
    loss = miss_cost(np.asarray(amount)[fraud], cfg)
    if variant == "unweighted":
        return weights
    if variant == "class_weight":
        weights[fraud] = CLASS_WEIGHT
    elif variant == "full_cost_ratio":  # misclassification cost ratio, no damping
        weights[fraud] = loss / cfg.manual_review_cost_usd
    elif variant in ("amount_log", "amount_sqrt", "amount_linear"):
        shape = {"amount_log": np.log1p, "amount_sqrt": np.sqrt, "amount_linear": np.asarray}[variant](loss)
        weights[fraud] = shape / shape.mean()
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return weights


VARIANTS = ("unweighted", "class_weight", "amount_log", "amount_sqrt", "amount_linear", "full_cost_ratio")


def threshold_actions(prob: np.ndarray, tau_review: float, tau_block: float) -> np.ndarray:
    return np.where(prob >= tau_block, BLOCK, np.where(prob >= tau_review, REVIEW, APPROVE)).astype(np.int8)


def expected_cost_actions(prob, amount, review_price: float = 1.0, block_price: float = 1.0,
                          catch_rate: float = 1.0, cfg=COST_CONFIG) -> np.ndarray:
    """Cheapest expected action for each transaction, given a calibrated fraud probability."""
    prob = np.asarray(prob, dtype=np.float64)
    expected_loss = prob * miss_cost(amount, cfg)
    costs = np.stack([
        expected_loss,
        cfg.manual_review_cost_usd * review_price + (1.0 - catch_rate) * expected_loss,
        (1.0 - prob) * cfg.false_decline_friction_cost_usd * block_price,
    ])
    return costs.argmin(axis=0).astype(np.int8)


def action_costs(y, amount, actions, catch_rate: float = 1.0, cfg=COST_CONFIG) -> np.ndarray:
    """Realised cost of each transaction, under the same cost model as evaluate_policy."""
    fraud = np.asarray(y) == 1
    loss = np.where(fraud, miss_cost(amount, cfg), 0.0)
    return np.select(
        [actions == APPROVE, actions == REVIEW],
        [loss, cfg.manual_review_cost_usd + (1.0 - catch_rate) * loss],
        default=np.where(fraud, 0.0, cfg.false_decline_friction_cost_usd),
    )


def summarize(y, amount, actions, catch_rate: float = 1.0, cfg=COST_CONFIG) -> Dict[str, Any]:
    fraud = np.asarray(y) == 1
    missed = fraud & (actions == APPROVE)
    review_rate = float((actions == REVIEW).mean())
    block_fpr = float(((actions == BLOCK) & ~fraud).sum() / (~fraud).sum())
    return {
        "total_cost_usd": round(float(action_costs(y, amount, actions, catch_rate).sum()), 2),
        "missed_fraud_count": int(missed.sum()),
        "missed_fraud_usd": round(float(np.asarray(amount, dtype=np.float64)[missed].sum()), 2),
        "review_rate": review_rate, "auto_block_fpr": block_fpr,
        "false_block_count": int(((actions == BLOCK) & ~fraud).sum()),
        "fraud_auto_blocked_count": int(((actions == BLOCK) & fraud).sum()),
        "guardrails_pass": bool(review_rate <= cfg.max_review_rate and block_fpr <= cfg.target_max_fpr),
    }


def choose_prices(y, prob, amount, catch_rate: float = 1.0) -> tuple[float, float]:
    """Validation-only search for the (review, block) prices with the lowest cost inside both guardrails."""
    options = []
    for review in REVIEW_PRICES:
        for block in BLOCK_PRICES:
            result = summarize(y, amount, expected_cost_actions(prob, amount, review, block, catch_rate), catch_rate)
            if result["guardrails_pass"]:
                options.append((result["total_cost_usd"], review, block))
    if not options:
        raise ValueError("No price pair meets both validation guardrails")
    return min(options)[1:]


def paired_bootstrap(cost_a, cost_b, draws: int = 2000, seed: int = RANDOM_SEED) -> Dict[str, float]:
    """95% interval of total cost A minus total cost B on resampled transactions (Poisson bootstrap)."""
    delta = np.asarray(cost_a) - np.asarray(cost_b)
    delta = delta[delta != 0]
    if not len(delta):
        return {"difference_usd": 0.0, "low": 0.0, "high": 0.0}
    rng = np.random.default_rng(seed)
    totals = np.array([rng.poisson(1.0, len(delta)) @ delta for _ in range(draws)])
    low, high = np.percentile(totals, [2.5, 97.5])
    return {"difference_usd": round(float(delta.sum()), 2), "low": round(float(low), 2),
            "high": round(float(high), 2)}


def value_recall(y, amount, score, share: float = 0.01) -> float:
    """Share of fraudulent USD found in the top `share` of transactions by score."""
    top = np.argsort(-score, kind="stable")[:int(np.ceil(len(score) * share))]
    lost = np.asarray(y) * np.asarray(amount, dtype=np.float64)
    return float(lost[top].sum() / lost.sum())


def evaluate_scores(raw: Dict[str, np.ndarray], targets: Dict[str, Dict[str, np.ndarray]], deployed=None):
    """Calibrate on validation, set both decision policies there, then measure every holdout.

    `deployed` holds the live thresholds. Its scores are already calibrated and are used unchanged.
    Thresholds are the live ones for the first catch rate and are tuned again for the second.
    """
    y, amount = targets["val"]["y"], targets["val"]["amount"]
    if deployed:
        prob, method = dict(raw), "deployed calibrator"
    else:
        out_of_fold, calibrator, calibration = fit_oof_calibrator(y, raw["val"])
        prob = {"val": out_of_fold, **{s: apply_calibrator(calibrator, raw[s]) for s in ("test", "oot")}}
        method = calibration["chosen_method"]
    report: Dict[str, Any] = {"calibration": method}
    for split in HOLDOUTS:
        y_s, amount_s = targets[split]["y"], targets[split]["amount"]
        report[split] = {"average_precision": float(average_precision_score(y_s, raw[split])),
                         "usd_recall_top_1pct": value_recall(y_s, amount_s, raw[split])}
    actions: Dict[str, Any] = {}
    for scenario, catch_rate in CATCH_RATES.items():
        if deployed and catch_rate == 1.0:
            policy = deployed
        else:
            policy = optimize_dual_thresholds(y, prob["val"], amount, analyst_catch_rate=catch_rate)
        prices = choose_prices(y, prob["val"], amount, catch_rate)
        report[scenario] = {"tau_review": policy["tau_review"], "tau_block": policy["tau_block"],
                            "review_price": prices[0], "block_price": prices[1]}
        actions[scenario] = {}
        for split in HOLDOUTS:
            y_s, amount_s = targets[split]["y"], targets[split]["amount"]
            chosen = {
                "thresholds": threshold_actions(prob[split], policy["tau_review"], policy["tau_block"]),
                "expected_cost": expected_cost_actions(prob[split], amount_s, *prices, catch_rate),
            }
            actions[scenario][split] = chosen
            report[scenario][split] = {k: summarize(y_s, amount_s, v, catch_rate) for k, v in chosen.items()}
    return report, prob, actions


def load_matrix(path: Path, spec: dict):
    """Read one split as float32 with the training category codes, plus label and amount."""
    numeric, vocabs = spec["numeric_cols"], spec["categorical_vocabs"]
    columns = [*numeric, *spec["categorical_cols"]]
    parquet = pq.ParquetFile(path)
    matrix = np.empty((parquet.metadata.num_rows, len(columns)), dtype=np.float32)
    labels, amounts, start = [], [], 0
    for batch in parquet.iter_batches(batch_size=500_000, columns=[*columns, "isFraud"]):
        frame = batch.to_pandas()
        block = matrix[start:start + len(frame)]
        for j, col in enumerate(columns):
            if col in vocabs:
                block[:, j] = frame[col].astype(str).map(vocabs[col]).fillna(len(vocabs[col])).to_numpy(np.float32)
            else:
                block[:, j] = frame[col].to_numpy(np.float32)
        labels.append(frame["isFraud"].to_numpy(np.int8))
        amounts.append(frame["amount"].to_numpy(np.float64))
        start += len(frame)
    return matrix, np.concatenate(labels), np.concatenate(amounts)


def train_variants(processed: Path, spec: dict, cache: Path, jobs: int, variants=VARIANTS):
    """Fit one XGBoost per weighting scheme and cache its holdout scores."""
    cache.mkdir(parents=True, exist_ok=True)
    columns = [*spec["numeric_cols"], *spec["categorical_cols"]]
    kinds = ["q"] * len(spec["numeric_cols"]) + ["c"] * len(spec["categorical_cols"])
    options = dict(feature_names=columns, feature_types=kinds, enable_categorical=True, nthread=jobs)
    x, y, amount = load_matrix(processed / SPLITS["train"], spec)
    train = xgb.QuantileDMatrix(x, label=y, **options)
    tune = pq.read_table(processed / SPLITS["train"], columns=["step"])["step"].to_numpy() >= TUNE_MIN_STEP
    early = xgb.QuantileDMatrix(x[~tune], label=y[~tune], **options)
    late = xgb.QuantileDMatrix(x[tune], label=y[tune], ref=early, **options)
    del x
    holdout, targets = {}, {}
    for split in HOLDOUTS:
        x, y_s, amount_s = load_matrix(processed / SPLITS[split], spec)
        holdout[split] = xgb.QuantileDMatrix(x, label=y_s, ref=train, **options)
        targets[split] = {"y": y_s, "amount": amount_s}
        del x
    np.savez_compressed(cache / "targets.npz", **{f"{k}_{s}": v for s, t in targets.items() for k, v in t.items()})

    for name in variants:
        path = cache / f"{name}.npz"
        if path.is_file():
            continue
        started = time.time()
        weights = training_weights(name, y, amount)
        early.set_weight(weights[~tune])
        train.set_weight(weights)
        search = xgb.train({**PARAMS, "nthread": jobs}, early, num_boost_round=1000,
                           evals=[(late, "tune")], early_stopping_rounds=50, verbose_eval=False)
        trees = search.best_iteration + 1
        model = xgb.train({**PARAMS, "nthread": jobs}, train, num_boost_round=trees)
        scores = {s: model.predict(holdout[s]) for s in HOLDOUTS}
        np.savez_compressed(path, trees=trees, **scores)
        print(f"{name:16} trees={trees:4} val AP={average_precision_score(targets['val']['y'], scores['val']):.5f} "
              f"{time.time() - started:.0f}s", flush=True)


def served_network_scores(processed: Path, artifacts: Path, cache: Path) -> Dict[str, np.ndarray]:
    """Calibrated deep-learning branch exactly as the API computes it."""
    path = cache / "served.npz"
    if not path.is_file():
        from app.api.predictor import FraudPredictor
        from src.models.serving_replay import request_frame

        predictor, scores = FraudPredictor(artifacts), {}
        for split in HOLDOUTS:
            parts = []
            for batch in pq.ParquetFile(processed / SPLITS[split]).iter_batches(batch_size=65536):
                _, calibrated, _ = predictor.predict_batch_arrays(request_frame(batch.to_pandas()))
                parts.append(calibrated["dl_tabular_resnet_focal"])
            scores[f"dl_{split}"] = np.concatenate(parts)
        np.savez_compressed(path, **scores)
    return dict(np.load(path))


def plot_differences(comparisons: Dict[str, Any], output: Path) -> None:
    """Cost change of each cost-sensitive step on data that played no part in choosing it."""
    names = {"training, XGBoost alone": "Amount-weighted training\n(XGBoost alone)",
             "training, inside the blend": "Amount-weighted training\n(inside the blend)",
             "decision rule, deployed blend": "Expected-cost decision rule\n(deployed blend)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (scenario, title) in zip(axes, (("catch_100pct", "Analysts catch every reviewed fraud"),
                                           ("catch_90pct", "Analysts catch 90%"))):
        for offset, split, color, label in ((-0.12, "test", "#0f766e", "Test"), (0.12, "oot", "#c2410c", "Out-of-time")):
            for row, key in enumerate(names):
                d = comparisons[scenario][key][split]
                ax.plot([d["low"] / 1e6, d["high"] / 1e6], [row + offset] * 2, color=color, lw=2)
                ax.plot(d["difference_usd"] / 1e6, row + offset, "o", color=color, label=label if row == 0 else None)
        ax.axvline(0, color="#334155", lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Cost change vs. current approach (million USD, 95% interval)\nleft of zero = cheaper", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(names)), names.values(), fontsize=9)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(root: Path, processed: Path, cache: Path, jobs: int) -> Dict[str, Any]:
    artifacts = root / "artifacts"
    spec = json.loads((artifacts / "feature_spec.json").read_text(encoding="utf-8"))
    weight = json.loads((artifacts / "model_selection_metadata.json").read_text(encoding="utf-8"))["blend_weights"]
    train_variants(processed, spec, cache, jobs)
    stored = np.load(cache / "targets.npz")
    targets = {s: {k: stored[f"{k}_{s}"] for k in ("y", "amount")} for s in HOLDOUTS}
    champion = json.loads((artifacts / "champion.json").read_text(encoding="utf-8"))
    served = served_network_scores(processed, artifacts, cache)

    models, probs, actions = {}, {}, {}
    for name in VARIANTS:
        scores = np.load(cache / f"{name}.npz")
        models[name], probs[name], actions[name] = evaluate_scores({s: scores[s] for s in HOLDOUTS}, targets)
        models[name]["trees"] = int(scores["trees"])

    def val_cost(name):
        result = models[name]["catch_100pct"]["val"]["thresholds"]
        return result["total_cost_usd"] if result["guardrails_pass"] else np.inf

    winner = min((n for n in VARIANTS if n not in ("unweighted", "class_weight")), key=val_cost)
    live = dict(np.load(artifacts / "preds/serving_calibrated_v3.npz"))
    models["deployed_blend"], probs["deployed_blend"], actions["deployed_blend"] = evaluate_scores(
        live, targets, deployed={k: champion[k] for k in ("tau_review", "tau_block")})
    for label, branch in (("blend_baseline", BASELINE), ("blend_cost_sensitive", winner)):
        blend = {s: weight["xgb"] * probs[branch][s] + weight["dl_tabular_resnet_focal"] * served[f"dl_{s}"]
                 for s in HOLDOUTS}
        models[label], probs[label], actions[label] = evaluate_scores(blend, targets)

    pairs = {
        "training, XGBoost alone": ((winner, "thresholds"), (BASELINE, "thresholds")),
        "training, inside the blend": (("blend_cost_sensitive", "thresholds"), ("blend_baseline", "thresholds")),
        "decision rule, deployed blend": (("deployed_blend", "expected_cost"), ("deployed_blend", "thresholds")),
    }
    comparisons = {
        scenario: {label: {s: paired_bootstrap(*(
            action_costs(targets[s]["y"], targets[s]["amount"], actions[m][scenario][s][p], catch_rate)
            for m, p in pair)) for s in HOLDOUTS} for label, pair in pairs.items()}
        for scenario, catch_rate in CATCH_RATES.items()
    }
    report = {
        "data_version": "v3", "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_cost_sensitive_variant": winner, "xgboost_parameters": PARAMS,
        "selection_note": "Trees are set on the tuning window. Variant, calibration, thresholds and rule prices use validation only.",
        "cost_note": "PaySim simulation estimates. Differences are cost-sensitive minus baseline, with a 95% bootstrap interval.",
        "models": models, "paired_cost_differences": comparisons,
    }
    plot_differences(comparisons, root / "reports/figures/m5_12_cost_sensitive_differences.png")
    (root / "reports/cost_sensitive_v3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(OUT_ROOT))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    processed = args.processed_dir or args.root / "data/processed/v3"
    report = run(args.root, processed, args.root / "data/cost_sensitive", args.jobs)
    for scenario in CATCH_RATES:
        rows = [{"model": name, "test AP": round(m["test"]["average_precision"], 4),
                 **{f"{s} {p}": round(m[scenario][s][p]["total_cost_usd"]) for s in HOLDOUTS
                    for p in ("thresholds", "expected_cost")}} for name, m in report["models"].items()]
        print(scenario, pd.DataFrame(rows).to_string(index=False), sep="\n")
    print(json.dumps(report["paired_cost_differences"], indent=1))


if __name__ == "__main__":
    main()
