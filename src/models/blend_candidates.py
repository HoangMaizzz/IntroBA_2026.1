"""Would another pair of models make a better blend than XGBoost and the network?

Every candidate follows the steps of the deployed blend (evaluate_and_explain and serving_replay): each
model is calibrated out of fold on validation, weights are the grid point with the highest validation AP,
the mix is calibrated again, and thresholds are set on validation. Test and OOT are only measured.
The steps are repeated with several calibration folds, because a few large frauds decide the cost.

Needs the per-model scores that stages 6 and 7 write to artifacts/preds.
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from src.config import COST_CONFIG, RANDOM_SEED
from src.models.benchmark_replay import weighted_ap
from src.models.champion_selection import meets_guardrails
from src.models.cost_sensitivity import choose_block_threshold
from src.models.metrics_and_cost import apply_calibrator, evaluate_policy, fit_oof_calibrator, optimize_dual_thresholds
from src.ops.optimal_routing import paired_difference

HOLDOUTS = ("val", "test", "oot")
XGB, LGBM, NET = "xgb", "lgbm", "dl_tabular_resnet_focal"
CURRENT = "xgb+net"
CANDIDATES = {
    "xgb": (XGB,), "lgbm": (LGBM,), "xgb+net": (XGB, NET), "lgbm+net": (LGBM, NET),
    "xgb+lgbm": (XGB, LGBM), "xgb+lgbm+net": (XGB, LGBM, NET),
}
FOLD_SEEDS = tuple(RANDOM_SEED + i for i in range(5))
# Perfect analysts, as in the model comparison, and the rate used for staffing.
CATCH_RATES = {"catch_100pct": 1.0, "catch_90pct": 0.9}


def weight_grid(n: int) -> list[tuple[float, ...]]:
    """Weights in steps of 0.1 that add up to 1. Every model gets at least 0.1."""
    if n == 1:
        return [(1.0,)]
    return [tuple(k / 10 for k in parts) for parts in product(range(1, 10), repeat=n) if sum(parts) == 10]


def mix(parts: list[np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
    return sum(w * p for w, p in zip(weights, parts))


def row_costs(y, score, amount, tau_review, tau_block, catch) -> np.ndarray:
    """Cost of each payment. Sums to `evaluate_policy`."""
    block, fraud = score >= tau_block, y == 1
    review = (score >= tau_review) & ~block
    loss = fraud * (amount + COST_CONFIG.chargeback_fee_usd)
    return (np.where(block, ~fraud * COST_CONFIG.false_decline_friction_cost_usd, 0.0)
            + review * (COST_CONFIG.manual_review_cost_usd + (1 - catch) * loss)
            + (~block & ~review) * loss)


def build(members, raw, targets, seed) -> dict:
    """One candidate from raw scores to policies, using validation only for every choice."""
    y = targets["val"]["y"]
    parts = {s: [] for s in HOLDOUTS}
    for member in members:
        out_of_fold, calibrator, _ = fit_oof_calibrator(y, raw[member]["val"], seed=seed)
        parts["val"].append(out_of_fold)
        for split in ("test", "oot"):
            parts[split].append(apply_calibrator(calibrator, raw[member][split]))
    weights = max(weight_grid(len(members)), key=lambda w: average_precision_score(y, mix(parts["val"], w)))
    scores = {s: mix(parts[s], weights) for s in HOLDOUTS}
    if len(members) > 1:
        out_of_fold, calibrator, _ = fit_oof_calibrator(y, scores["val"], seed=seed)
        scores = {"val": out_of_fold, **{s: apply_calibrator(calibrator, scores[s]) for s in ("test", "oot")}}
    validation = (y, scores["val"], targets["val"]["amount"])
    best = optimize_dual_thresholds(*validation)
    review = best["tau_review"]
    taus = {"catch_100pct": (review, best["tau_block"]),
            "catch_90pct": (review, choose_block_threshold(validation, review)[0])}
    result, costs = {"weights": dict(zip(members, weights)), "thresholds": taus}, {}
    for split in HOLDOUTS:
        y_s, amount = targets[split]["y"], targets[split]["amount"]
        result[split] = {"average_precision": float(average_precision_score(y_s, scores[split]))}
        for name, catch in CATCH_RATES.items():
            policy = evaluate_policy(y_s, scores[split], amount, *taus[name], analyst_catch_rate=catch)
            result[split][name] = {**{k: policy[k] for k in (
                "total_cost_usd", "fn_count", "review_rate", "fp_block_count", "auto_block_fpr")},
                "guardrails_pass": bool(meets_guardrails(policy))}
            costs[split, name] = row_costs(y_s, scores[split], amount, *taus[name], catch)
    return {"result": result, "costs": costs, "scores": scores}


def ap_difference(y, new, old, draws: int = 200, seed: int = RANDOM_SEED) -> dict:
    """New minus old AP with a 95% Poisson-bootstrap interval. Both see the same resampled rows."""
    prepared = []
    for score in (new, old):
        order = np.argsort(-score, kind="stable")
        ranked = score[order]
        prepared.append((order, y[order].astype(np.float64), np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])))

    def gap(weight):
        a, b = (weighted_ap(labels, ties, weight[order]) for order, labels, ties in prepared)
        return a - b

    rng = np.random.default_rng(seed)
    low, high = np.percentile([gap(rng.poisson(1.0, len(y)).astype(np.float64)) for _ in range(draws)], [2.5, 97.5])
    return {"difference": gap(np.ones(len(y))), "low": float(low), "high": float(high)}


def summarize(runs: list[dict]) -> dict:
    """Median and range over the calibration folds."""
    def spread(values):
        return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}

    return {split: {
        "average_precision": spread([r[split]["average_precision"] for r in runs]),
        **{c: {k: spread([r[split][c][k] for r in runs]) for k in ("total_cost_usd", "fn_count", "review_rate", "fp_block_count")}
           for c in CATCH_RATES}} for split in HOLDOUTS}


def run(root: Path) -> dict:
    preds = root / "artifacts/preds"
    with np.load(preds / "targets_and_amounts.npz") as stored:
        targets = {s: {"y": stored[f"y_{s}"], "amount": stored[f"amt_{s}"].astype(np.float64)} for s in HOLDOUTS}
    raw = {}
    for name in (XGB, LGBM, NET):
        with np.load(preds / f"{name}.npz") as stored:
            raw[name] = {s: stored[s] for s in HOLDOUTS}
    fraud = targets["val"]["y"] == 1
    agreement = {f"{a} / {b}": float(spearmanr(raw[a]["val"][fraud], raw[b]["val"][fraud]).statistic)
                 for a, b in ((XGB, LGBM), (XGB, NET), (LGBM, NET))}

    runs, first = {name: [] for name in CANDIDATES}, {}
    for seed in FOLD_SEEDS:
        for name, members in CANDIDATES.items():
            built = build(members, raw, targets, seed)
            runs[name].append({"fold_seed": seed, **built["result"]})
            if seed == RANDOM_SEED:
                first[name] = built
        print(f"folds {seed} done", flush=True)
    differences = {name: {f"{split}_{c}": paired_difference(built["costs"][split, c], first[CURRENT]["costs"][split, c], 0.0)
                          for split in HOLDOUTS for c in CATCH_RATES}
                   for name, built in first.items() if name != CURRENT}
    ap_gaps = {name: {s: ap_difference(targets[s]["y"], built["scores"][s], first[CURRENT]["scores"][s])
                      for s in HOLDOUTS} for name, built in first.items() if name != CURRENT}
    return {
        "data_version": "v3", "current": CURRENT, "fold_seeds": FOLD_SEEDS,
        "note": "Weights, calibration and thresholds use validation only. Differences are candidate minus current blend, "
                "first fold seed, paired 95% bootstrap over payments.",
        "rank_correlation_on_validation_frauds": agreement,
        "candidates": {n: {"summary": summarize(r), "runs": r} for n, r in runs.items()},
        "cost_difference_vs_current": differences, "ap_difference_vs_current": ap_gaps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    root = parser.parse_args().root
    report = run(root)
    (root / "reports/blend_candidates_v3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, c in report["candidates"].items():
        s = c["summary"]
        print(f"{name:13}", [tuple(r["weights"].values()) for r in c["runs"]])
        for split in HOLDOUTS:
            print(f"   {split:4} AP {s[split]['average_precision']['median']:.4f}", *(
                f"| {k} {s[split][k]['total_cost_usd']['median']:,.0f} ({s[split][k]['total_cost_usd']['min']:,.0f} to "
                f"{s[split][k]['total_cost_usd']['max']:,.0f}) missed {s[split][k]['fn_count']['median']:.0f} "
                f"review {s[split][k]['review_rate']['median']:.2%} fp {s[split][k]['fp_block_count']['median']:.0f}" for k in CATCH_RATES))
    print(json.dumps(report["rank_correlation_on_validation_frauds"]))
    for name, d in report["cost_difference_vs_current"].items():
        print(name, {k: tuple(round(v[x] / 1e3) for x in ("difference_usd", "low", "high")) for k, v in d.items()},
              {k: tuple(round(x, 4) for x in v.values()) for k, v in report["ap_difference_vs_current"][name].items()})


if __name__ == "__main__":
    main()
