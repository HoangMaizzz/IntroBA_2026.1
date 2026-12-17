"""Test-set evidence for the risk-policy memo, using frozen validation thresholds."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix


GAIN_DEPTHS = (0.005, 0.01, 0.02, 0.033, 0.05, 0.10)
GAIN_MODELS = {"logreg": "Logistic regression", "rf": "Random forest",
               "xgb": "XGBoost", "lgbm": "LightGBM"}


def operating_metrics(labels, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel())
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "specificity": tn / max(1, tn + fp), "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def gain_table(labels, scores, depths=GAIN_DEPTHS):
    """Rank by descending score, preserving source row order within score ties."""
    if len(labels) == 0 or len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Gain requires finite scores and equally many non-empty labels")
    ranked = labels[np.argsort(-scores, kind="stable")]
    cumulative = np.cumsum(ranked, dtype=np.int64)
    positives = int(cumulative[-1])
    rows = []
    for depth in depths:
        count = int(np.ceil(depth * len(labels)))
        caught = int(cumulative[count - 1])
        captured = caught / positives if positives else None
        rows.append({"depth": depth, "transactions": count, "frauds": caught,
                     "precision": caught / count, "captured": captured,
                     "lift": captured / (count / len(labels)) if positives else None})
    return rows


def write_decision_evidence(labels, test_scores, champion, thresholds, figures_dir: Path):
    """Return JSON-ready metrics and render the two figures used in Module 5."""
    scores = test_scores[champion]
    matrices = {name: operating_metrics(labels, scores, thresholds[key])
                for name, key in (("flagged", "tau_review"), ("auto_block", "tau_block"))}
    gains = {key: gain_table(labels, test_scores[key]) for key in GAIN_MODELS}
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(9, 4), layout="constrained")
    for ax, (name, m) in zip(fig.subplots(1, 2), matrices.items()):
        counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex((2, 2)):
            ax.text(j, i, f"{counts[i, j]:,}", ha="center", va="center",
                    color="white" if row_share[i, j] > .5 else "black")
        ax.set(xticks=[0, 1], xticklabels=["Negative", "Positive"], yticks=[0, 1],
               yticklabels=["Legitimate", "Fraud"], xlabel="Policy decision", ylabel="Actual",
               title="Review or block" if name == "flagged" else "Auto-block only")
    fig.suptitle(f"{champion} on test at validation thresholds")
    fig.savefig(figures_dir / "m5_06_confusion_matrix.png", dpi=150)

    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    for key, rows in gains.items():
        ax.plot([0, *[100 * r["depth"] for r in rows]],
                [0, *[100 * r["captured"] if r["captured"] is not None else np.nan for r in rows]],
                marker="o", label=GAIN_MODELS[key])
    ax.plot([0, 10], [0, 10], linestyle=":", color="gray", label="Random ranking")
    ax.axvline(5, linestyle="--", color="black", label="Review capacity (5%)")
    ax.set(xlabel="Highest-scored transactions selected (%)", ylabel="All frauds captured (%)",
           title="Cumulative gain on test", xlim=(0, 10), ylim=(0, 102))
    ax.legend(fontsize=8)
    fig.savefig(figures_dir / "m5_06_gain_chart.png", dpi=150)
    return {"split": "test_in_regime", "champion": champion, "operating_metrics": matrices,
            "cumulative_gain": gains}
