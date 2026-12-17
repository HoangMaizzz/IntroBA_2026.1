"""Evaluate staffing and triage on the v2 PaySim champion contract."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import COST_CONFIG, RANDOM_SEED, OpsConfig
from src.ops.queue_sim import PRIORITY_RULES, QueuePolicy, simulate_queue

SPLITS = {
    "val": ("val_features.parquet", 992_823),
    "test": ("test_in_regime_features.parquet", 1_001_386),
    "oot": ("oot_drift_stream_features.parquet", 575_590),
}
VALUE_DEPTHS = (0.005, 0.01, 0.02, 0.05)
SELECTION_ORDER = ("expected_loss", "net_value", "prob", "fifo")


def _load_inputs(root, data_version):
    scores_path = root / "artifacts/preds/champion_calibrated.npz"
    targets_path = root / "artifacts/preds/targets_and_amounts.npz"
    summary_path = root / "reports/modeling_summary.json"
    processed = root / f"data/processed/{data_version}"
    paths = {split: processed / filename for split, (filename, _) in SPLITS.items()}
    required = [scores_path, summary_path, *paths.values()]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs from the champion pipeline: " + ", ".join(missing))

    import pandas as pd
    from sklearn.metrics import average_precision_score

    contract = json.loads(summary_path.read_text(encoding="utf-8"))["champion_contract"]
    if contract["data_version"] != data_version:
        raise ValueError("Requested data version does not match the champion contract.")
    arrays = {}
    with np.load(scores_path, allow_pickle=False) as scores:
        for split, path in paths.items():
            frame = pd.read_parquet(path, columns=["step", "amount", "isFraud"])
            p = scores[split]
            expected_rows = SPLITS[split][1]
            if p.shape != (expected_rows,) or len(frame) != expected_rows:
                raise ValueError(
                    f"{split}: expected {expected_rows:,} rows but got "
                    f"{len(frame):,} parquet rows and scores with shape {p.shape}."
                )
            # Use the exact feature sheets consumed by train_classical.py.
            # Preserve file order so each row retains its saved prediction.
            arrays[split] = tuple(frame[name].to_numpy() for name in ("step", "amount", "isFraud")) + (p,)

    if targets_path.is_file():
        with np.load(targets_path, allow_pickle=False) as targets:
            for split, (step, amount, y, _) in arrays.items():
                for prefix, expected in (("step", step), ("amt", amount), ("y", y)):
                    key = f"{prefix}_{split}"
                    if key in targets.files and not np.array_equal(expected, targets[key]):
                        raise ValueError(f"{split}: feature Parquet order differs from {key} in {targets_path}.")
        required.append(targets_path)

    _, _, y_test, p_test = arrays["test"]
    actual_ap = float(average_precision_score(y_test, p_test))
    published_ap = float(contract["test_auc_pr"])
    if round(actual_ap, 3) != round(published_ap, 3):
        raise ValueError(
            f"Test AP alignment failed: calculated {actual_ap:.6f} vs champion {published_ap:.6f}."
        )
    return arrays, contract, [path.relative_to(root).as_posix() for path in required], actual_ap


def _capacity_grid(step, p, policy, params):
    review = (p >= policy.tau_review) & (p < policy.tau_block)
    counts = np.unique(step[review], return_counts=True)[1]
    if not counts.size or not params.cases_per_analyst_hour:
        return [0]
    peak = int(counts.max())
    upper = (peak + params.cases_per_analyst_hour - 1) // params.cases_per_analyst_hour
    if upper <= 14:
        return list(range(upper + 1))
    return [0, *sorted(set(np.rint(np.geomspace(1, upper, 14)).astype(int).tolist()))]


def _run(arrays, policy, params, seed):
    return simulate_queue(*arrays, policy=policy, params=params, seed=seed)


def _summary(metrics):
    return {key: value for key, value in metrics.items() if key != "timeline"}


def _curve(arrays, policy, params, seed):
    step, _, _, p = arrays
    curve = []
    for n in _capacity_grid(step, p, policy, params):
        metrics = _summary(_run(arrays, replace(policy, n_analysts=n), params, seed))
        point = {"n_analysts": n, **metrics, "marginal_net_usd_per_analyst_hour": None}
        if curve:
            previous = curve[-1]
            additional_hours = point["analyst_hours"] - previous["analyst_hours"]
            point["marginal_net_usd_per_analyst_hour"] = (
                point["net_usd_saved"] - previous["net_usd_saved"]
            ) / additional_hours
        curve.append(point)
    return curve


def _select(arrays, policy, params, seed):
    curves, eligible = {}, []
    for rule in SELECTION_ORDER:
        curve = _curve(arrays, replace(policy, priority_rule=rule), params, seed)
        curves[rule] = curve
        selected = curve[0]
        for point in curve[1:]:
            if point["marginal_net_usd_per_analyst_hour"] > params.analyst_hour_cost_usd:
                selected = point
        eligible.append((rule, selected))
    rule, selected = max(eligible, key=lambda entry: entry[1]["net_usd_saved"])
    additional = _run(
        arrays, replace(policy, priority_rule=rule, n_analysts=selected["n_analysts"] + 1), params, seed
    )
    next_marginal = (
        (additional["net_usd_saved"] - selected["net_usd_saved"])
        / (additional["analyst_hours"] - selected["analyst_hours"])
    )
    return {
        "priority_rule": rule,
        "n_analysts": selected["n_analysts"],
        "chosen_on": "val",
        "marginal_net_usd_per_analyst_hour": selected["marginal_net_usd_per_analyst_hour"],
        "next_analyst_marginal_net_usd_per_hour": next_marginal,
    }, curves


def _ranking_metrics(arrays):
    from sklearn.metrics import average_precision_score

    _, amount, y, p = arrays
    fraud = y.astype(bool)
    fraud_count = int(fraud.sum())
    fraud_value = float(amount[fraud].sum())
    metrics = {
        "average_precision": float(average_precision_score(y, p)) if fraud_count else None,
        "fraud_rate": fraud_count / p.size,
        "rankings": {},
    }
    for ranking, score in (("p", p), ("p_x_amount", p * amount)):
        ranked = np.argsort(-score, kind="stable")
        metrics["rankings"][ranking] = []
        for depth in VALUE_DEPTHS:
            k = int(np.ceil(depth * p.size))
            top_fraud = ranked[:k][fraud[ranked[:k]]]
            metrics["rankings"][ranking].append({
                "depth": depth,
                "k": k,
                "recall_at_k": top_fraud.size / fraud_count if fraud_count else None,
                "value_recall_at_k": float(amount[top_fraud].sum() / fraud_value) if fraud_value else None,
            })
    return metrics


def build_results(arrays, contract, params, seed):
    """Pick staffing and priority only on val; apply them unchanged to test/OOT."""
    initial = QueuePolicy(contract["tau_review"], contract["tau_block"], "fifo", 0)
    recommendation, curves = _select(arrays["val"], initial, params, seed)
    chosen = replace(initial, priority_rule=recommendation["priority_rule"],
                     n_analysts=recommendation["n_analysts"])

    ranked = {split: _ranking_metrics(values) for split, values in arrays.items()}
    baseline, table = {}, {}
    for rule in PRIORITY_RULES:
        table[rule] = {}
        for split, values in arrays.items():
            metrics = _summary(_run(values, replace(chosen, priority_rule=rule), params, seed))
            baseline[split] = metrics["cost_baseline_usd"]
            table[rule][split] = {
                **metrics,
                "average_precision": ranked[split]["average_precision"],
                "fraud_rate": ranked[split]["fraud_rate"],
            }

    sensitivity = []
    settings = {
        "cases_per_analyst_hour": (6, 10, 15),
        "analyst_catch_rate": (0.8, 0.9, 1.0),
        "sla_hours": (2, 4, 8),
        "otp_fraud_stop_rate": (0.5, 0.7, 0.9),
    }
    for key, values in settings.items():
        for value in values:
            if value == getattr(params, key):
                rec = recommendation
            else:
                rec, _ = _select(arrays["val"], initial, replace(params, **{key: value}), seed)
            sensitivity.append({"parameter": key, "value": value, **rec})

    test = _run(arrays["test"], chosen, params, seed)
    # Tabular metrics remain available for each measured grid point.
    # Only the fixed val-selected configuration is used to produce the test timeline.
    return {
        "parameters": {
            **asdict(params), **asdict(COST_CONFIG), "seed": seed,
            "tau_review": initial.tau_review, "tau_block": initial.tau_block,
            "fallback": initial.fallback,
        },
        "baseline": {"description": "approve all transactions except auto-blocks",
                     "cost_usd_by_split": baseline},
        "rules": table,
        "capacity_curve": curves,
        "recommended": recommendation,
        "sensitivity": sensitivity,
        "value_recall_at_k": ranked,
        "test_timeline": test["timeline"],
    }


def _save_figures(report, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.text(0.50, 0.02, "Source: reports/ops_capacity_v2.json (PaySim simulation)",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(directory / name, dpi=150)
        plt.close(fig)

    rec = report["recommended"]
    points = report["capacity_curve"][rec["priority_rule"]]
    n = [p["n_analysts"] for p in points]
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = ("net_usd_saved_per_analyst_hour", "marginal_net_usd_per_analyst_hour")
    for key, label in zip(keys, ("Average net savings", "Marginal net savings")):
        ax.plot(n, [p[key] for p in points], marker="o", label=label)
    ax.axhline(report["parameters"]["analyst_hour_cost_usd"], linestyle="--", label="Staff cost")
    ax.axvline(rec["n_analysts"], linestyle=":", label="Selected staffing")
    ax.set(title=f"Validation capacity curve ({rec['priority_rule']})", xlabel="Staffing (analysts)",
           ylabel="Net savings (USD / analyst-hour)")
    ax.legend()
    save(fig, "m6_10_capacity_curve.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in zip(axes, ("n_fraud_caught", "net_usd_saved"),
                              ("Frauds stopped (cases)", "Net savings (USD)")):
        ax.barh(PRIORITY_RULES, [report["rules"][r]["test"][key] for r in PRIORITY_RULES])
        ax.set_xlabel(label)
    fig.suptitle(f"Priority rules on test at {rec['n_analysts']} analysts")
    save(fig, "m6_11_priority_rules.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    timeline = report["test_timeline"]
    for key, label in (("queue_backlog", "Open at hour end"), ("n_sla_breached", "Expired this hour")):
        ax.plot([row["step"] for row in timeline], [row[key] for row in timeline], label=label)
    ax.set(title="Analyst queue and SLA breaches on test", xlabel="PaySim step (hours)",
           ylabel="Transactions (cases)")
    ax.legend()
    save(fig, "m6_12_queue_backlog_test.png")


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-version", default="v2", choices=["v2"])
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    try:
        arrays, contract, paths, test_ap = _load_inputs(args.root, args.data_version)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Capacity analysis stopped before output: {exc}\n")

    params = OpsConfig()
    result = build_results(arrays, contract, params, args.seed)
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[2],
    ).stdout.strip()
    meta = {"data_version": args.data_version, "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit}
    report = {**meta, **result, "alignment_test_ap": test_ap, "source_files": paths}
    rec = result["recommended"]
    policy = QueuePolicy(contract["tau_review"], contract["tau_block"],
                         rec["priority_rule"], rec["n_analysts"])

    _save_figures(report, args.root / "reports/figures")
    _write_json(args.root / "reports/ops_capacity_v2.json", report)
    _write_json(args.root / "artifacts/ops_policy.json", {**meta, **asdict(policy), **asdict(params)})
    print(f"Test AP alignment passed ({test_ap:.6f}); validation selected {policy}.")


if __name__ == "__main__":
    main()
