"""Write business decision evidence using only the deployed replay scores."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.config import COST_CONFIG
from src.models.cost_sensitivity import run_ablation, run_catch_by_false_block, run_grid, run_one_way
from src.models.decision_evidence import operating_metrics
from src.models.metrics_and_cost import evaluate_policy
from src.ops.run_capacity import _load_inputs, _ranking_metrics, _write_json


ABLATION_LABELS = {
    "full": "Full cost", "no_chargeback_fee": "No chargeback fee",
    "no_review_cost": "No review cost", "no_false_block_cost": "No false-block cost",
    "no_review_limit": "No 5% review limit", "no_false_block_limit": "No 1% false-block limit",
    "same_loss_per_fraud": "Same loss for every fraud",
}


def _plot_cost_ablation(ablation, one_way, path):
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    costs = [r["policies"]["test"]["total_cost_usd"] / 1e3 for r in ablation]
    bars = left.barh([ABLATION_LABELS[r["removed"]] for r in ablation], costs, height=.6,
                     color=["#2a78d6" if r["removed"] == "full" else "#9aa0a6" for r in ablation])
    left.bar_label(bars, fmt="%.0f", padding=4)
    left.invert_yaxis()
    left.set(xlabel="Test cost at the full price (thousand USD)", xlim=(0, max(costs) * 1.12),
             title="Thresholds chosen without one part of the cost")
    points = [r for r in one_way if r["assumption"] == "analyst_catch_rate"]
    rates = [100 * r["value"] for r in points]
    for key, label, color, below in (("kept", "Starting thresholds (block at 70%)", "#eb6834", False),
                                     ("retuned", "Thresholds chosen again", "#2a78d6", True)):
        values = [r[key]["test"]["total_cost_usd"] / 1e6 for r in points]
        right.plot(rates, values, marker="o", lw=2, color=color)
        right.annotate(label, (rates[1], values[1]), xytext=(0, -18 if below else 10),
                       textcoords="offset points", ha="left")
    right.set(yscale="log", xticks=rates, xlabel="Frauds that analysts catch in review (%)",
              ylabel="Test cost (million USD, log scale)", title="If analysts are not perfect")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def _before_after(periods, before, after):
    """Price the first and the deployed thresholds under perfect and realistic analysts."""
    rows = []
    for catch, friction in ((1., 15.), (.95, 15.), (.9, 15.), (.9, 150.), (.9, 500.), (.8, 150.)):
        config = replace(COST_CONFIG, false_decline_friction_cost_usd=friction)
        rows.append({"analyst_catch_rate": catch, "false_decline_cost": friction, **{
            name: {k: evaluate_policy(*d, *pair, config, catch) for k, d in periods.items()}
            for name, pair in (("before", before), ("after", after))}})
    return rows


def run(root, processed):
    arrays, contract, _, _ = _load_inputs(root, "v3", processed)
    report = root / "reports"
    figures = report / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    review, block = contract["tau_review"], contract["tau_block"]
    _, amount, y, score = arrays["test"]
    matrices = {
        "flagged": operating_metrics(y, score, review),
        "auto_block_only": operating_metrics(y, score, block),
    }
    ranking = _ranking_metrics(arrays["test"])
    fig = Figure(figsize=(9, 4), layout="constrained")
    for ax, (name, m) in zip(fig.subplots(1, 2), matrices.items()):
        counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        shares = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex((2, 2)):
            ax.text(j, i, f"{counts[i, j]:,}", ha="center", va="center",
                    color="white" if shares[i, j] > .5 else "black")
        ax.set(xticks=[0, 1], xticklabels=["Negative", "Positive"], yticks=[0, 1],
               yticklabels=["Legitimate", "Fraud"], title="Reviewed or blocked" if name == "flagged" else "Blocked only",
               xlabel="Decision", ylabel="Observed")
    fig.savefig(figures / "m5_08_serving_confusion.png", dpi=150)
    fig = Figure(figsize=(9, 4), layout="constrained")
    for ax, (key, label) in zip(fig.subplots(1, 2), [
        ("recall_at_k", "Share of fraud cases"), ("value_recall_at_k", "Share of fraud amount"),
    ]):
        for rule, points in ranking["rankings"].items():
            ax.plot([0, *[100 * r["depth"] for r in points]], [0, *[r[key] for r in points]],
                    marker="o", label="Probability" if rule == "p" else "Probability × amount")
        ax.set(xlabel="Top transactions (%)", ylabel=label, ylim=(0, 1.02))
        ax.legend(loc="lower right")
    fig.savefig(figures / "m5_09_serving_gain.png", dpi=150)
    _write_json(report / "decision_evidence_v3.json", {
        "revision": contract["revision"], "split": "test", "thresholds": {
            "tau_review": review, "tau_block": block,
        }, "confusion_matrices": matrices, **ranking,
    })

    _, val_amount, val_y, val_score = arrays["val"]
    rows = run_grid((val_y, val_score, val_amount), (y, score, amount), (review, block))
    _write_json(report / "cost_sensitivity_serving_v3.json", {
        "revision": contract["revision"], "scenarios": rows,
        "scope": "Static cost sensitivity. Thresholds are selected on validation for each scenario.",
    })
    holdouts = {name: (arrays[name][2], arrays[name][3], arrays[name][1]) for name in ("test", "oot")}
    validation = (val_y, val_score, val_amount)
    start = tuple(contract["comparison_thresholds"][k] for k in ("tau_review", "tau_block"))
    ablation = run_ablation(validation, holdouts, start)
    one_way = run_one_way(validation, holdouts, start)
    _plot_cost_ablation(ablation, one_way, figures / "m5_07_cost_ablation.png")
    _write_json(report / "cost_one_way_v3.json", {
        "revision": contract["revision"],
        "scope": "One assumption changes at a time. Thresholds are chosen on validation. Analysts catch every reviewed fraud unless analyst_catch_rate says otherwise.",
        "starting_thresholds": contract["comparison_thresholds"],
        "deployed_thresholds": {"tau_review": review, "tau_block": block},
        "ablation_scope": "Thresholds are chosen without one part of the cost, then priced with the full cost.",
        "ablation": ablation,
        "scenarios": one_way,
        "catch_by_false_block": run_catch_by_false_block(validation, holdouts, start),
        "before_after": _before_after({"val": validation, **holdouts}, start, (review, block)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    run(args.root, args.processed_dir or args.root / "data/processed/v3")
