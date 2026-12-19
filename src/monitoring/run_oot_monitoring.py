"""Replay chronological OOT monitoring for the deployed v2 fraud policy."""

import argparse
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score

from app.api.predictor import FraudPredictor
from src.config import COST_CONFIG, OpsConfig
from src.models.decision_evidence import operating_metrics
from src.models.serving_replay import SPLITS, request_frame
from src.monitoring.triggers import MONITORED_FEATURES, compute_psi
from src.ops.queue_sim import QueuePolicy, simulate_queue
from src.ops.run_capacity import _load_inputs, _select, _write_json


def _label_metrics(y, p, review, block):
    flagged = operating_metrics(y, p, review)
    blocked = operating_metrics(y, p, block)
    return {
        "fraud_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
        "flagged_precision": flagged["precision"], "flagged_recall": flagged["recall"],
        "flagged_f1": flagged["f1"],
        "auto_block_fpr": blocked["fp"] / max(1, blocked["tn"] + blocked["fp"]),
    }


def _queue_window(timeline):
    waits = [wait for hour in timeline for wait in hour["resolved_wait_hours"]]
    breached = sum(hour["n_sla_breached"] for hour in timeline)
    return {
        "reviewed": sum(h["n_reviewed"] for h in timeline),
        "breached": breached, "resolved": len(waits),
        "breach_rate": breached / len(waits) if waits else None,
        "p95_wait_hours": float(np.percentile(waits, 95)) if waits else None,
        "backlog": timeline[-1]["queue_backlog"] if timeline else 0,
        "arrivals": sum(h["n_candidates"] for h in timeline),
    }


def _window_flags(row, prior, baseline_ap, sla_hours):
    flags = {}
    if row["high_drift"] and prior and prior[-1]["high_drift"]:
        flags["persistent_feature_drift"] = "Investigate upstream changes and prepare a retraining candidate."
    if row["score_psi"] > 0.20:
        flags["score_drift"] = "Check the score distribution, calibration and upstream inputs."
    if row["review_rate"] > COST_CONFIG.max_review_rate:
        flags["review_guardrail"] = "Review the admission threshold and analyst capacity."
    delayed = row.get("label_metrics")
    if delayed:
        if delayed["average_precision"] is not None and delayed["average_precision"] < baseline_ap * 0.95:
            flags["average_precision_drop"] = "Evaluate retraining with confirmed labels before promotion."
        if delayed["auto_block_fpr"] > COST_CONFIG.target_max_fpr:
            flags["block_guardrail"] = "Investigate false blocks and tighten the block policy."
    for option, queue in row["queue"].items():
        if (queue["breach_rate"] or 0) > 0.10 or (queue["p95_wait_hours"] or 0) > sla_hours:
            flags[f"sla_{option}"] = "Escalate staffing or send eligible overflow to OTP."
        history = [old["queue"][option]["backlog"] for old in prior[-3:]] + [queue["backlog"]]
        if len(history) == 4 and all(a < b for a, b in zip(history, history[1:])):
            flags[f"growing_backlog_{option}"] = "Adjust staffing and admission before the next window."
    return flags


def evaluate(root, processed):
    arrays, champion, _, _ = _load_inputs(root, "v2", processed)
    audit = json.loads((root / "reports/score_source_check.json").read_text(encoding="utf-8"))
    staffing = json.loads((root / "artifacts/ops_policy.json").read_text(encoding="utf-8"))
    review, block = champion["tau_review"], champion["tau_block"]
    params = OpsConfig()
    model = FraudPredictor(root / "artifacts")
    reference = pd.read_parquet(processed / SPLITS["train"]).sample(50000, random_state=42)
    _, ref_cal, _ = model.predict_batch_arrays(request_frame(reference))
    reference_scores = ref_cal[champion["model_name"]]
    features = pd.read_parquet(processed / SPLITS["oot"], columns=MONITORED_FEATURES)
    steps, _, y, p = arrays["oot"]
    options = {}
    for name, value in staffing["staffing_options"].items():
        policy = QueuePolicy(**{k: value[k] for k in ("tau_review", "tau_block", "priority_rule", "n_analysts", "fallback")})
        result = simulate_queue(*arrays["oot"], policy, params)
        options[name] = result["timeline"]
    prior_labels = None
    previous_window = None
    rows = []
    for start in range(int(steps.min()), int(steps.max()) + 1, 24):
        stop = min(start + 23, int(steps.max()))
        mask = (steps >= start) & (steps <= stop)
        if not mask.any():
            continue
        drift = {
            feature: compute_psi(reference[feature].to_numpy(), features.loc[mask, feature].to_numpy())
            for feature in MONITORED_FEATURES
        }
        queue = {name: _queue_window([h for h in hours if start <= h["step"] <= stop])
                 for name, hours in options.items()}
        row = {
            "start_step": start, "end_step": stop, "rows": int(mask.sum()),
            "feature_psi": drift, "score_psi": compute_psi(reference_scores, p[mask]),
            "high_drift": sum(v > 0.20 for v in drift.values()) >= 2,
            "review_rate": float(((p[mask] >= review) & (p[mask] < block)).mean()),
            "label_metrics_from": previous_window, "label_metrics": prior_labels, "queue": queue,
        }
        row["triggers"] = _window_flags(row, rows, audit["splits"]["val"]["average_precision"], params.sla_hours)
        rows.append(row)
        prior_labels = _label_metrics(y[mask], p[mask], review, block)
        previous_window = [start, stop]

    last_start = rows[max(0, len(rows) - 3)]["start_step"]
    last_three = steps >= last_start
    scenario_a, scenario_b, _ = _select(
        tuple(a[last_three] for a in arrays["oot"]),
        QueuePolicy(review, block, "expected_loss", 0), params, seed=42,
    )
    return {
        "revision": champion["revision"], "model_name": champion["model_name"],
        "reference": {"split": "train", "rows": len(reference), "seed": 42},
        "validation_baseline_ap": audit["splits"]["val"]["average_precision"],
        "label_delay_windows": 1, "windows": rows,
        "last_three_windows_staffing_scenario": {
            "start_step": last_start, "selection": "Retrospective only. Deployment staffing is fixed on validation.",
            "A": scenario_a["n_analysts"], "B": scenario_b["n_analysts"] if scenario_b else None,
        },
    }


def write_dashboard(result, reports):
    rows = result["windows"]
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    x = [r["start_step"] for r in rows]
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for key, label in (("average_precision", "Average precision"), ("flagged_precision", "Flagged precision"),
                       ("flagged_recall", "Flagged recall")):
        ax.plot(x, [r["label_metrics"][key] if r["label_metrics"] else np.nan for r in rows],
                marker="o", label=label)
    ax.set(xlabel="Window start step when labels become available", ylabel="Metric", ylim=(0, 1.05))
    ax.legend()
    fig.savefig(figures / "m7_03_oot_performance.png", dpi=150)
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for option in rows[0]["queue"]:
        ax.plot(x, [r["queue"][option]["breach_rate"] or 0 for r in rows], marker="o", label=f"Option {option}")
    ax.axhline(.10, color="gray", linestyle=":", label="10% of resolved cases")
    ax.set(xlabel="Window start step", ylabel="SLA breach rate")
    ax.legend()
    fig.savefig(figures / "m7_04_oot_sla.png", dpi=150)
    table = []
    for r in rows:
        m = r["label_metrics"] or {}
        flags = "; ".join(r["triggers"].values()) or "None"
        metrics = [f'{m[k]:.3f}' if m.get(k) is not None else "Pending"
                   for k in ("average_precision", "flagged_precision", "flagged_recall")]
        table.append(
            f'<tr><td>{r["start_step"]}–{r["end_step"]}</td><td>{r["rows"]:,}</td>'
            f'<td>{r["score_psi"]:.3f}</td><td>{r["review_rate"]:.2%}</td>'
            + "".join(f"<td>{v}</td>" for v in metrics) + f"<td>{html.escape(flags)}</td></tr>"
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Out-of-time fraud monitoring</title><style>
    body {font: 16px system-ui; max-width: 1100px; margin: 2rem auto; padding: 0 1rem;}
    table {border-collapse: collapse; width:100%;} th,td {border:1px solid #ccd4df;padding:.5rem;text-align:left}
    img {width: 100%; height: auto;}</style><h1>Out-of-time fraud monitoring</h1>
    <p>Drift reference: 50,000 training rows. Label metrics appear one window after the transactions.
    Queue occupancy carries over across windows. The final window has seven hours and its labels are pending.</p>
    <img src="../figures/m7_03_oot_performance.png" alt="Delayed performance metrics by window">
    <img src="../figures/m7_04_oot_sla.png" alt="SLA breaches by staffing option and window">
    <table><thead><tr><th>Steps</th><th>Rows</th><th>Score PSI</th><th>Review</th>
    <th>AP</th><th>Precision</th><th>Recall</th><th>Actions</th></tr></thead><tbody>"""
    (reports / "monitoring/oot_dashboard.html").write_text(
        page + "\n".join(table) + "</tbody></table></html>\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    report = evaluate(args.root, args.processed_dir or args.root / "data/processed/v2")
    reports = args.root / "reports"
    _write_json(reports / "monitoring/oot_windows.json", report)
    write_dashboard(report, reports)
    print(f"Saved {len(report['windows'])} OOT windows and dashboard.")


if __name__ == "__main__":
    main()
