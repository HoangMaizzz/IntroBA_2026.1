"""Write business decision evidence using only the deployed replay scores."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.models.cost_sensitivity import run_grid, run_one_way
from src.models.decision_evidence import operating_metrics
from src.ops.run_capacity import _load_inputs, _ranking_metrics, _write_json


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
    _write_json(report / "cost_one_way_v3.json", {
        "revision": contract["revision"],
        "scope": "One assumption changes at a time. Thresholds are chosen on validation. Analysts catch every reviewed fraud.",
        "deployed_thresholds": {"tau_review": review, "tau_block": block},
        "scenarios": run_one_way((val_y, val_score, val_amount), holdouts, (review, block)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    run(args.root, args.processed_dir or args.root / "data/processed/v3")
