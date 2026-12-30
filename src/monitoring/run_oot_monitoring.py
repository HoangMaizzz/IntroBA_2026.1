"""Replay chronological OOT monitoring for the deployed v3 fraud policy."""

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
from src.models.benchmark_replay import weighted_ap
from src.models.serving_replay import SPLITS, request_frame
from src.monitoring.evidently_report import write_drift_report
from src.monitoring.triggers import MONITORED_FEATURES, compute_psi
from src.ops.queue_sim import QueuePolicy, simulate_queue
from src.ops.run_capacity import _load_inputs, _select, _write_json

# These two features count a customer's recent payments, so they move with total traffic.
VOLUME_FEATURES = ("prior_tx_count_24h", "velocity_burst_score")
VOLUME_TOLERANCE = 0.25
MIN_ROWS = 1000
MIN_FRAUDS = 20
AP_FLOOR = 0.95
ROLLING_WINDOWS = 3
BOOTSTRAP_DRAWS = 200
LEVELS = {
    "average_precision_drop": "retrain",
    "average_precision_watch": "investigate",
    "persistent_feature_drift": "investigate",
    "score_drift": "investigate",
    "block_guardrail": "investigate",
    "review_guardrail": "operate",
    "volume_shift": "info",
}
LEVEL_ORDER = ("healthy", "info", "operate", "investigate", "retrain")
# The drill copies a known evasion: split one large theft into smaller payments.
DRILL_START_STEP = 569
DRILL_SHARES = (0.5, 0.25, 0.1)


def _ranked(y, p, prevalence):
    """Labels, tie ends and weights by falling score, cut after the last fraud."""
    y = np.asarray(y)
    n_fraud = int(y.sum())
    if not n_fraud or n_fraud == len(y):
        return None
    order = np.argsort(-p, kind="stable")
    labels, scores = y[order], p[order]
    last = np.append(np.flatnonzero(np.diff(scores)), len(p) - 1)
    # Rows ranked after the last fraud never enter average precision.
    last = last[:np.searchsorted(last, np.flatnonzero(labels)[-1]) + 1]
    labels = labels[:last[-1] + 1]
    legit = n_fraud * (1 - prevalence) / prevalence / (len(y) - n_fraud)
    return labels, last, np.where(labels == 1, 1.0, legit)


def adjusted_ap(y, p, prevalence):
    """Average precision after reweighting legitimate rows to a fixed fraud rate.

    Raw AP rises with the fraud rate, so it cannot be compared between windows
    whose fraud rates differ tenfold.
    """
    ranked = _ranked(y, p, prevalence)
    return None if ranked is None else weighted_ap(*ranked)


def adjusted_ap_upper(y, p, prevalence, draws=BOOTSTRAP_DRAWS, seed=42):
    """One-sided 95% upper bound of adjusted AP from a Poisson bootstrap."""
    ranked = _ranked(y, p, prevalence)
    if ranked is None:
        return None
    labels, last, weight = ranked
    rng = np.random.default_rng(seed)
    samples = [weighted_ap(labels, last, weight * rng.poisson(1.0, len(labels))) for _ in range(draws)]
    return float(np.quantile(samples, 0.95))


def trailing_volume(steps, history=24):
    """Transactions in the 24 steps before each step."""
    count = np.bincount(np.asarray(steps, dtype=np.int64))
    total = np.concatenate([[0], np.cumsum(count)])
    index = np.arange(len(count))
    return total[index] - total[np.maximum(0, index - history)]


def fit_traffic_line(steps, prior_counts, volume):
    """Straight line from platform traffic to a customer's mean payment count in 24 hours.

    The intercept is needed: payments made together in one session are counted even when the
    platform is quiet. The first day is left out because it has no full 24-hour history."""
    hourly = pd.DataFrame({"step": steps, "count": prior_counts}).query("step > 24").groupby("step")["count"]
    mean, size = hourly.mean(), hourly.size()
    slope, intercept = np.polyfit(volume[mean.index.to_numpy()], mean, 1, w=np.sqrt(size))
    return float(intercept), float(slope)


def _label_metrics(y, p, review, block, prevalence):
    flagged = operating_metrics(y, p, review)
    blocked = operating_metrics(y, p, block)
    return {
        "fraud_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
        "adjusted_average_precision": adjusted_ap(y, p, prevalence),
        "frauds": int(y.sum()), "rows": len(y),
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


def _rolling_performance(y, p, prevalence, baseline_ap):
    """Compare the pooled recent windows with the validation baseline.

    One window holds about 250 frauds, too few to judge a 5% drop. The status is
    "confirmed" only when the upper confidence bound is also below the floor.
    """
    floor = baseline_ap * AP_FLOOR
    if y.sum() < MIN_FRAUDS:
        return {"frauds": int(y.sum()), "adjusted_average_precision": None, "upper_95": None, "status": "too_few_labels"}
    value = adjusted_ap(y, p, prevalence)
    upper = adjusted_ap_upper(y, p, prevalence)
    status = "confirmed_drop" if upper < floor else "watch" if value < floor else "ok"
    return {"frauds": int(y.sum()), "adjusted_average_precision": value, "upper_95": upper, "status": status}


def _window_flags(row, prior, sla_hours):
    flags = {}
    if row["high_drift"] and prior and prior[-1]["high_drift"]:
        flags["persistent_feature_drift"] = "Investigate upstream changes and prepare a retraining candidate."
    if row["volume_explained"]:
        flags["volume_shift"] = "No model action. Counter features moved as total traffic predicts."
    if row["rows"] >= MIN_ROWS and row["score_psi"] > 0.20:
        flags["score_drift"] = "Check the score distribution, calibration and upstream inputs."
    if row["review_rate"] > COST_CONFIG.max_review_rate:
        flags["review_guardrail"] = "Review the admission threshold and analyst capacity."
    delayed = row.get("label_metrics")
    if delayed:
        status = row["rolling_performance"]["status"]
        if status == "confirmed_drop":
            flags["average_precision_drop"] = "Retrain on confirmed labels, then compare before promotion."
        elif status == "watch":
            flags["average_precision_watch"] = "Review missed fraud. The drop is not yet statistically confirmed."
        if delayed["auto_block_fpr"] > COST_CONFIG.target_max_fpr:
            flags["block_guardrail"] = "Investigate false blocks and tighten the block policy."
    for option, queue in row["queue"].items():
        if (queue["breach_rate"] or 0) > 0.10 or (queue["p95_wait_hours"] or 0) > sla_hours:
            flags[f"sla_{option}"] = "Add analysts. Cases past the limit are released without a check."
        history = [old["queue"][option]["backlog"] for old in prior[-3:]] + [queue["backlog"]]
        if len(history) == 4 and all(a < b for a, b in zip(history, history[1:])):
            flags[f"growing_backlog_{option}"] = "Adjust staffing and admission before the next window."
    return flags


def _level(flags):
    levels = [LEVELS.get(name, "operate") for name in flags]
    return max(levels, key=LEVEL_ORDER.index, default="healthy")


def _performance_replay(windows, y, p, review, block, prevalence, baseline_ap):
    """Replay only the delayed performance rule and report when it asks to retrain."""
    timeline = []
    for i, (start, mask) in enumerate(windows):
        metrics = _label_metrics(y[mask], p[mask], review, block, prevalence)
        recent = np.any([m for _, m in windows[max(0, i + 1 - ROLLING_WINDOWS):i + 1]], axis=0)
        timeline.append({
            "start_step": start, "frauds": metrics["frauds"],
            "adjusted_average_precision": metrics["adjusted_average_precision"],
            "flagged_recall": metrics["flagged_recall"], "flagged_precision": metrics["flagged_precision"],
            "auto_block_recall": operating_metrics(y[mask], p[mask], block)["recall"],
            "rolling": _rolling_performance(y[recent], p[recent], prevalence, baseline_ap),
        })
    # Labels for a window are known at the start of the next one.
    return {
        "windows": timeline,
        "retrain_decision_steps": [
            later["start_step"] for row, later in zip(timeline, timeline[1:])
            if row["rolling"]["status"] == "confirmed_drop"
        ],
    }


def adaptive_fraud_drill(model, model_name, frame, windows, y, p, review, block, prevalence, baseline_ap):
    """Rescore real OOT frauds after fraudsters shrink each payment, and replay the rule."""
    changed = (y == 1) & (frame["step"].to_numpy() >= DRILL_START_STEP)
    base = _performance_replay(windows, y, p, review, block, prevalence, baseline_ap)
    scenarios = {}
    for share in DRILL_SHARES:
        rows = frame.loc[changed].copy()
        rows["amount"] = rows["amount"] * share
        _, calibrated, _ = model.predict_batch_arrays(request_frame(rows))
        scores = p.copy()
        scores[changed] = calibrated[model_name]
        scenarios[f"{share:g}"] = _performance_replay(windows, y, scores, review, block, prevalence, baseline_ap)
    return {
        "description": "Simulated. From the start step each fraud moves this share of its original amount; "
                       "the other fields and all legitimate payments are unchanged.",
        "start_step": DRILL_START_STEP, "changed_frauds": int(changed.sum()),
        "no_change": base, "amount_share": scenarios,
    }


def evaluate(root, processed):
    arrays, champion, _, _ = _load_inputs(root, "v3", processed)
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
    baseline_ap = audit["splits"]["val"]["average_precision"]
    prevalence = float(arrays["val"][2].mean())
    train = pd.read_parquet(processed / SPLITS["train"], columns=["step", "prior_tx_count_24h"])
    all_steps = np.concatenate([train["step"], *(arrays[split][0] for split in ("val", "test", "oot"))])
    volume = trailing_volume(all_steps)
    intercept, slope = fit_traffic_line(train["step"], train["prior_tx_count_24h"], volume)
    options = {}
    for name, value in staffing["staffing_options"].items():
        policy = QueuePolicy(**{k: value[k] for k in ("tau_review", "tau_block", "priority_rule", "n_analysts")})
        result = simulate_queue(*arrays["oot"], policy, params)
        options[name] = result["timeline"]
    prior_labels = None
    previous_window = None
    rows, masks = [], []
    rolling = None
    for start in range(int(steps.min()), int(steps.max()) + 1, 24):
        stop = min(start + 23, int(steps.max()))
        mask = (steps >= start) & (steps <= stop)
        if not mask.any():
            continue
        drift = {
            feature: compute_psi(reference[feature].to_numpy(), features.loc[mask, feature].to_numpy())
            for feature in MONITORED_FEATURES
        }
        observed = float(features.loc[mask, "prior_tx_count_24h"].mean())
        expected = float(intercept + slope * volume[steps[mask]].mean())
        explained = bool(
            mask.sum() >= MIN_ROWS
            and abs(observed / expected - 1) <= VOLUME_TOLERANCE
            and max(drift[name] for name in VOLUME_FEATURES) > 0.20
        )
        drifted = [name for name, value in drift.items()
                   if value > 0.20 and not (explained and name in VOLUME_FEATURES)]
        masks.append((start, mask))
        queue = {name: _queue_window([h for h in hours if start <= h["step"] <= stop])
                 for name, hours in options.items()}
        row = {
            "start_step": start, "end_step": stop, "rows": int(mask.sum()),
            "feature_psi": drift, "score_psi": compute_psi(reference_scores, p[mask]),
            "volume_check": {"observed_prior_tx_mean": observed, "expected_from_traffic": expected},
            "volume_explained": explained, "drifted_features": drifted,
            "enough_rows": bool(mask.sum() >= MIN_ROWS),
            "high_drift": bool(mask.sum() >= MIN_ROWS and len(drifted) >= 2),
            "review_rate": float(((p[mask] >= review) & (p[mask] < block)).mean()),
            "label_metrics_from": previous_window, "label_metrics": prior_labels,
            "rolling_performance": rolling, "queue": queue,
        }
        row["triggers"] = _window_flags(row, rows, params.sla_hours)
        row["level"] = _level(row["triggers"])
        rows.append(row)
        prior_labels = _label_metrics(y[mask], p[mask], review, block, prevalence)
        recent = np.any([m for _, m in masks[-ROLLING_WINDOWS:]], axis=0)
        rolling = _rolling_performance(y[recent], p[recent], prevalence, baseline_ap)
        previous_window = [start, stop]

    frame = pd.read_parquet(processed / SPLITS["oot"])
    # The last window has only seven hours and 80 rows.
    drill = adaptive_fraud_drill(model, champion["model_name"], frame, masks[:-1], y, p, review, block, prevalence, baseline_ap)
    current = frame.sample(20000, random_state=42)
    write_drift_report(
        reference.sample(20000, random_state=42), current,
        root / "reports/monitoring/evidently_oot_report.html",
        numerical=MONITORED_FEATURES, categorical=["type", "channel", "browser_family"],
    )

    last_start = rows[max(0, len(rows) - 3)]["start_step"]
    last_three = steps >= last_start
    scenario_a, scenario_b, _ = _select(
        tuple(a[last_three] for a in arrays["oot"]),
        QueuePolicy(review, block, "expected_loss", 0), params, seed=42,
    )
    return {
        "revision": champion["revision"], "model_name": champion["model_name"],
        "reference": {"split": "train", "rows": len(reference), "seed": 42},
        "validation_baseline_ap": baseline_ap,
        "validation_fraud_rate": prevalence,
        "test_adjusted_ap": adjusted_ap(arrays["test"][2], arrays["test"][3], prevalence),
        "oot_adjusted_ap": adjusted_ap(y, p, prevalence),
        "oot_adjusted_ap_upper_95": adjusted_ap_upper(y, p, prevalence),
        "rules": {
            "min_rows": MIN_ROWS, "min_frauds": MIN_FRAUDS, "ap_floor": AP_FLOOR,
            "rolling_windows": ROLLING_WINDOWS, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "volume_tolerance": VOLUME_TOLERANCE,
            "prior_tx_from_traffic": {"intercept": intercept, "per_trailing_transaction": slope},
            "levels": LEVELS,
        },
        "level_counts": {level: sum(row["level"] == level for row in rows) for level in LEVEL_ORDER},
        "staffing": {name: value["n_analysts"] for name, value in staffing["staffing_options"].items()},
        "label_delay_windows": 1, "windows": rows, "adaptive_fraud_drill": drill,
        "last_three_windows_staffing_scenario": {
            "start_step": last_start, "selection": "Retrospective only. Deployment staffing is fixed on validation.",
            "A": scenario_a["n_analysts"], "B": scenario_b["n_analysts"] if scenario_b else None,
        },
    }


def write_drill_figure(result, figures):
    drill = result["adaptive_fraud_drill"]
    series = [("No change", drill["no_change"], "#666666")] + [
        (f"Fraud amount × {share}", drill["amount_share"][share], color)
        for share, color in zip(("0.5", "0.25", "0.1"), ("#257de0", "#00b894", "#f47230"))
    ]
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    ax = fig.subplots()
    for label, replay, color in series:
        steps = [w["start_step"] for w in replay["windows"]]
        ax.plot(steps, [w["rolling"]["adjusted_average_precision"] for w in replay["windows"]],
                marker="o", linewidth=2, color=color, label=label)
    ax.axhline(result["validation_baseline_ap"] * AP_FLOOR, color="#191919", linestyle=":", linewidth=1,
               label="Retraining floor")
    ax.axvline(drill["start_step"], color="#cccccc", linewidth=1)
    ax.annotate("behaviour changes", (drill["start_step"], 0.95), xytext=(4, 0), textcoords="offset points",
                color="#666666", fontsize=9)
    ax.set(xlabel="Window start step", ylabel="Rolling AP, last 3 windows", ylim=(0, 1.02),
           title="Drill on real out-of-time frauds with simulated smaller amounts")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(figures / "m7_05_adaptive_fraud_drill.png", dpi=150)


def write_dashboard(result, reports):
    rows = result["windows"]
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    x = [r["start_step"] for r in rows]
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    rolling = [r["rolling_performance"] or {} for r in rows]
    ax.plot(x, [v.get("adjusted_average_precision") or np.nan for v in rolling], color="#257de0", linewidth=2,
            marker="o", label="Average precision, last 3 windows at validation fraud rate")
    ax.plot(x, [v.get("upper_95") or np.nan for v in rolling], color="#257de0", linewidth=1, linestyle="--",
            label="Its 95% upper bound")
    for key, label, color in (("flagged_precision", "Flagged precision", "#f47230"),
                              ("flagged_recall", "Flagged recall", "#00b894")):
        ax.plot(x, [r["label_metrics"][key] if r["label_metrics"] else np.nan for r in rows],
                marker="o", color=color, label=label)
    ax.axhline(result["validation_baseline_ap"] * AP_FLOOR, color="gray", linestyle=":", label="Retraining floor")
    ax.set(xlabel="Window start step when labels become available", ylabel="Metric", ylim=(0, 1.05))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(figures / "m7_03_oot_performance.png", dpi=150)
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for option in rows[0]["queue"]:
        ax.plot(x, [r["queue"][option]["breach_rate"] or 0 for r in rows], marker="o",
                label=f"{result["staffing"][option]} analysts (option {option})")
    ax.axhline(.10, color="gray", linestyle=":", label="10% of resolved cases")
    ax.set(xlabel="Window start step", ylabel="Share of cases past the 4-hour limit",
           title="Review queue by staffing option")
    ax.legend()
    fig.savefig(figures / "m7_04_oot_sla.png", dpi=150)
    write_drill_figure(result, figures)
    table = []
    for r in rows:
        m = r["label_metrics"] or {}
        flags = "; ".join(r["triggers"].values()) or "None"
        m = m | {"rolling": (r["rolling_performance"] or {}).get("adjusted_average_precision")}
        metrics = [f'{m[k]:.3f}' if m.get(k) is not None else "Pending"
                   for k in ("rolling", "flagged_precision", "flagged_recall")]
        table.append(
            f'<tr><td>{r["start_step"]}–{r["end_step"]}</td><td>{r["rows"]:,}</td>'
            f'<td>{r["score_psi"]:.3f}</td><td>{r["review_rate"]:.2%}</td>'
            + "".join(f"<td>{v}</td>" for v in metrics) + f'<td>{r["level"]}</td><td>{html.escape(flags)}</td></tr>'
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
    <h2>Drill: fraudsters shrink their payments</h2>
    <p>Simulated on real out-of-time frauds. It checks that the retraining rule fires when the model stops working.</p>
    <img src="../figures/m7_05_adaptive_fraud_drill.png" alt="Average precision by window in the drill">
    <p><a href="evidently_oot_report.html">Evidently drift report, training against out-of-time data</a></p>
    <h2>Window log</h2>
    <table><thead><tr><th>Steps</th><th>Rows</th><th>Score PSI</th><th>Review</th>
    <th>Rolling adjusted AP</th><th>Precision</th><th>Recall</th><th>Level</th><th>Actions</th></tr></thead><tbody>"""
    (reports / "monitoring/oot_dashboard.html").write_text(
        page + "\n".join(table) + "</tbody></table></html>\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    report = evaluate(args.root, args.processed_dir or args.root / "data/processed/v3")
    reports = args.root / "reports"
    _write_json(reports / "monitoring/oot_windows.json", report)
    write_dashboard(report, reports)
    print(f"Saved {len(report['windows'])} OOT windows and dashboard.")


if __name__ == "__main__":
    main()
