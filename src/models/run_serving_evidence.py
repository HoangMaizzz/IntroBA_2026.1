"""Write business decision evidence using only the deployed replay scores."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.models.cost_sensitivity import run_grid
from src.models.decision_evidence import GAIN_MODELS, operating_metrics
from src.ops.run_capacity import _load_inputs, _ranking_metrics, _write_json


def plot_comparisons(report):
    """Rebuild the two comparison figures directly from saved benchmark tables."""
    figures = report / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    data = json.loads((report / "cost_sensitivity_serving_v2.json").read_text(encoding="utf-8"))
    costs = {(r["review_cost"], r["false_decline_cost"], r["analyst_catch_rate"], r["fn_multiplier"]):
             r["test_policy"]["total_cost_usd"] / 1000 for r in data["scenarios"]}
    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle("Serving v2  |  Simulated test cost (USD thousands)", fontsize=16)
    for ax, (review, decline) in zip(fig.subplots(2, 2).flat, [(4, 15), (4, 50), (10, 15), (10, 50)]):
        grid = np.array([[costs[review, decline, rate, factor] for factor in (.6, 1., 1.4)]
                         for rate in (.8, .9, 1.)])
        image = ax.imshow(grid, cmap="Blues", vmin=min(costs.values()), vmax=max(costs.values()), aspect="auto")
        ax.set(title=f"Review USD {review}  /  False decline USD {decline}",
               xticks=range(3), xticklabels=["0.6×", "1.0×", "1.4×"], xlabel="Missed fraud cost multiplier",
               yticks=range(3), yticklabels=["80%", "90%", "100%"], ylabel="Analyst catch rate")
        for i, j in np.ndindex(grid.shape):
            value = grid[i, j]
            ax.text(j, i, f"{value:,.1f}", ha="center", va="center",
                    color="white" if image.norm(value) > .58 else "#142e45")
    fig.savefig(figures / "m5_07_cost_sensitivity.png", dpi=160)

    tables = json.loads((report / "modeling_summary.json").read_text(encoding="utf-8"))["gain_tables"]
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    for (key, label), marker in zip(GAIN_MODELS.items(), "os^D"):
        points = tables[key]
        ax.plot([p["depth_pct"] for p in points], [p["captured_pct"] for p in points],
                marker=marker, label=label)
    ax.axvline(5, color="gray", linestyle="--", label="5% depth")
    ax.set(title="Historical v2 benchmark  |  Cumulative gain on test",
           xlabel="Highest-scored transactions selected (%)", ylabel="Fraud cases captured (%)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(figures / "m5_06_gain_chart.png", dpi=160)


def run(root, processed):
    arrays, contract, _, _ = _load_inputs(root, "v2", processed)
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
               yticklabels=["Legitimate", "Fraud"], title=name.replace("_", " ").title(),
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
        ax.legend()
    fig.savefig(figures / "m5_09_serving_gain.png", dpi=150)
    _write_json(report / "decision_evidence_v2.json", {
        "revision": contract["revision"], "split": "test", "thresholds": {
            "tau_review": review, "tau_block": block,
        }, "confusion_matrices": matrices, **ranking,
    })

    _, val_amount, val_y, val_score = arrays["val"]
    rows = run_grid((val_y, val_score, val_amount), (y, score, amount), (review, block))
    _write_json(report / "cost_sensitivity_serving_v2.json", {
        "revision": contract["revision"], "scenarios": rows,
        "scope": "Static cost sensitivity. Thresholds are selected on validation for each scenario.",
    })
    plot_comparisons(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--comparisons-only", action="store_true", help="Plot from saved JSON tables")
    args = parser.parse_args()
    if args.comparisons_only:
        plot_comparisons(args.root / "reports")
    else:
        run(args.root, args.processed_dir or args.root / "data/processed/v2")
