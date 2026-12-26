"""Shapley report for the deployed blend: reference sample, global ranking and worked cases.

Run `--reference-only` once to create artifacts/shap_reference.npz, which the API also needs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUT_ROOT, RANDOM_SEED
from src.models.serving_replay import request_frame

LABELS = {
    "type": "Transaction type", "balance": "Sender balance", "amount": "Amount", "device": "Device history",
    "customer": "Customer history",
    "device_ship": "New device + address mismatch", "age": "Account age", "ip_young": "Foreign IP, young account",
    "geo_ip": "IP location", "geo_ship": "Shipping / billing country", "failed": "Failed payment attempts",
    "velocity": "Transaction pace", "hour": "Time of day", "channel": "Channel / browser",
    "dest": "Recipient profile",
}
UP, DOWN = "#c2410c", "#0f766e"


def build_reference(processed: Path, artifacts: Path, rows: int) -> None:
    """Random legitimate validation transactions, stored as model inputs without identifiers."""
    from app.api import predictor as serving

    path = artifacts / serving.SHAP_REFERENCE
    if not path.is_file():  # FraudPredictor needs the file to start
        np.savez_compressed(path, rows=np.zeros((1, 1), dtype=np.float32))
    frame = pd.read_parquet(processed / "val_features.parquet")
    sample = request_frame(frame[frame["isFraud"] == 0].sample(rows, random_state=RANDOM_SEED))
    model = serving.FraudPredictor(artifacts)
    np.savez_compressed(path, rows=model.flatten(*model.prepare_feature_matrices(sample)))


def bar_chart(ax, names, values, errors, title, xlabel):
    order = np.argsort(np.abs(values))
    ax.barh([LABELS[names[i]] for i in order], values[order], xerr=1.96 * errors[order],
            color=[UP if values[i] >= 0 else DOWN for i in order], error_kw={"lw": 0.8, "ecolor": "#475569"})
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)


def report(processed: Path, root: Path, per_class: int) -> dict:
    from app.api.predictor import FraudPredictor

    model = FraudPredictor(root / "artifacts")
    champion = json.loads((root / "artifacts/champion.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(processed / "test_in_regime_features.parquet")
    scores = np.load(root / "artifacts/preds/serving_calibrated_v3.npz")["test"]
    frame["score"] = scores
    review = (scores >= champion["tau_review"]) & (scores < champion["tau_block"])
    fraud = frame["isFraud"] == 1
    pools = {
        "fraud": frame[fraud],
        "legitimate sent to review": frame[~fraud & review],
        "legitimate, random": frame[~fraud],
    }
    names = list(model.flat_groups)
    summary, explained = {}, {}
    for label, pool in pools.items():
        sample = pool.sample(min(per_class, len(pool)), random_state=RANDOM_SEED)
        rows = model.flatten(*model.prepare_feature_matrices(request_frame(sample)))
        results = [model.explain_score(row) for row in rows]
        values = np.stack([r.values for r in results])
        gap = max(abs(r.base + r.values.sum() - r.score) for r in results)
        spread = values.std(axis=0, ddof=1) / np.sqrt(len(values))
        absolute = np.abs(values)
        explained[label] = (sample, results)
        summary[label] = {
            "transactions": len(sample), "largest_additivity_gap": float(gap),
            "mean_abs": dict(zip(names, absolute.mean(axis=0).round(4).tolist())),
            "mean": dict(zip(names, values.mean(axis=0).round(4).tolist())),
            "mean_std_error": dict(zip(names, spread.round(4).tolist())),
        }
        print(label, sorted(summary[label]["mean_abs"].items(), key=lambda kv: -kv[1])[:6], flush=True)

    figures = root / "reports/figures"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=False)
    for ax, label in zip(axes, ("fraud", "legitimate sent to review")):
        stats = summary[label]
        bar_chart(ax, names, np.array([stats["mean"][n] for n in names]),
                  np.array([stats["mean_std_error"][n] for n in names]),
                  f"{label.capitalize()} (n = {stats['transactions']})",
                  "Mean contribution vs. ordinary legitimate transactions (log-odds)")
    fig.tight_layout()
    fig.savefig(figures / "m5_10_blend_shap_global.png", dpi=160)
    plt.close(fig)

    cases = {}
    sample, results = explained["fraud"]
    position = {"Fraud caught by auto-block": sample["score"].ge(champion["tau_block"]).to_numpy(),
                "Fraud sent to review": sample["score"].between(champion["tau_review"], champion["tau_block"],
                                                               inclusive="left").to_numpy()}
    picks = [(title, sample, results, int(np.flatnonzero(mask)[0])) for title, mask in position.items() if mask.any()]
    sample, results = explained["legitimate sent to review"]
    picks.append(("Legitimate order sent to review", sample, results, 0))
    fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 4.8))
    for ax, (title, sample, results, i) in zip(np.atleast_1d(axes), picks):
        row, result = sample.iloc[i], results[i]
        bar_chart(ax, names, result.values, result.std_error,
                  f"{title}\n{row['type']}, ${row['amount']:,.0f}, score {row['score']:.2%}",
                  "Contribution to score (log-odds)")
        cases[title] = {
            "type": row["type"], "amount": float(row["amount"]), "calibrated_score": float(row["score"]),
            "base_log_odds": result.base, "score_log_odds": result.score,
            "contributions": dict(zip(names, result.values.round(4).tolist())),
        }
    fig.tight_layout()
    fig.savefig(figures / "m5_11_blend_shap_cases.png", dpi=160)
    plt.close(fig)

    output = {
        "data_version": "v3", "created_at": datetime.now(timezone.utc).isoformat(),
        "model": champion["model_label"], "split": "test_in_regime",
        "scale": "log-odds of the blend before its final monotone calibrator",
        "method": "Permutation-sampling Shapley values on signal groups, antithetic pairs",
        "reference": f"{len(model.shap_reference)} random legitimate validation transactions",
        "samples": summary, "cases": cases,
    }
    (root / "reports/blend_shap_v3.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(OUT_ROOT))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--reference-rows", type=int, default=32)
    parser.add_argument("--per-class", type=int, default=400)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    processed = args.processed_dir or args.root / "data/processed/v3"
    build_reference(processed, args.root / "artifacts", args.reference_rows)
    if not args.reference_only:
        report(processed, args.root, args.per_class)


if __name__ == "__main__":
    main()
