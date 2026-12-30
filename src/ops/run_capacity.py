"""Evaluate staffing and triage on the v3 PaySim champion contract."""

from __future__ import annotations

import argparse
import json
import os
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


def _load_inputs(root, data_version, processed=None):
    scores_path = root / "artifacts/preds/champion_calibrated.npz"
    targets_path = root / "artifacts/preds/targets_and_amounts.npz"
    summary_path = root / "reports/modeling_summary.json"
    processed = processed or root / f"data/processed/{data_version}"
    audit_path = root / "reports/score_source_check.json"
    serving = audit_path.is_file()
    if serving:
        from src.models.serving_replay import digest
        summary_path = root / "artifacts/champion.json"
        scores_path = root / "artifacts/preds/serving_calibrated_v3.npz"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if digest(scores_path) != audit["score_archive_sha256"]:
            raise ValueError("Serving score archive checksum differs from the replay audit.")
    paths = {split: processed / filename for split, (filename, _) in SPLITS.items()}
    required = [scores_path, summary_path, *paths.values()]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs from the champion pipeline: " + ", ".join(missing))

    import pandas as pd
    from sklearn.metrics import average_precision_score

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    contract = summary if serving else summary["champion_contract"]
    if contract["data_version"] != data_version:
        raise ValueError("Requested data version does not match the champion contract.")
    arrays = {}
    with np.load(scores_path, allow_pickle=False) as scores:
        for split, path in paths.items():
            if serving and digest(path) != audit["splits"][split]["parquet_sha256"]:
                raise ValueError(f"{split}: Parquet checksum differs from the serving replay.")
            frame = pd.read_parquet(path, columns=["step", "amount", "isFraud"])
            p = scores[split]
            expected_rows = audit["splits"][split]["rows"] if serving else SPLITS[split][1]
            if p.shape != (expected_rows,) or len(frame) != expected_rows:
                raise ValueError(
                    f"{split}: expected {expected_rows:,} rows but got "
                    f"{len(frame):,} parquet rows and scores with shape {p.shape}."
                )
            # Use the exact feature sheets consumed by train_classical.py.
            # Preserve file order so each row retains its saved prediction.
            arrays[split] = tuple(frame[name].to_numpy() for name in ("step", "amount", "isFraud")) + (p,)

    if not serving and targets_path.is_file():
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
    return arrays, contract, [Path(os.path.relpath(path, root)).as_posix() for path in required], actual_ap


def _capacity_grid(step, p, policy, params):
    review = (p >= policy.tau_review) & (p < policy.tau_block)
    counts = np.unique(step[review], return_counts=True)[1]
    if not counts.size or not params.cases_per_analyst_hour:
        return [0]
    peak = int(counts.max())
    upper = (peak + params.cases_per_analyst_hour - 1) // params.cases_per_analyst_hour
    return range(upper + 1)


def _run(arrays, policy, params, seed, *, stochastic=False):
    return simulate_queue(*arrays, policy=policy, params=params, seed=seed, stochastic=stochastic)


def _summary(metrics):
    return {key: value for key, value in metrics.items() if key != "timeline"}


def _incremental(metrics, baseline):
    delta = metrics["net_usd_saved"] - baseline["net_usd_saved"]
    hours = metrics["analyst_hours"]
    return {
        "incremental_net_usd_saved": delta,
        "incremental_net_usd_per_analyst_hour": delta / hours if hours else None,
    }


def _curve(arrays, policy, params, seed):
    step, _, _, p = arrays
    curve = []
    for n in _capacity_grid(step, p, policy, params):
        metrics = _summary(_run(arrays, replace(policy, n_analysts=n), params, seed))
        baseline = curve[0] if curve else metrics
        marginal = None
        if curve:
            previous = curve[-1]
            extra_hours = metrics["analyst_hours"] - previous["analyst_hours"]
            marginal = (metrics["net_usd_saved"] - previous["net_usd_saved"]) / extra_hours
        curve.append({
            "n_analysts": n, **metrics, **_incremental(metrics, baseline),
            "marginal_net_usd_per_analyst_hour": marginal,
        })
    return curve


def _select(arrays, policy, params, seed):
    curves = {}
    for rule in SELECTION_ORDER:
        # With fixed catch and review costs, net value preserves expected-loss order.
        curves[rule] = curves["expected_loss"] if rule == "net_value" else _curve(
            arrays, replace(policy, priority_rule=rule), params, seed
        )
    options = [
        {"priority_rule": rule, "chosen_on": "val", **point}
        for rule in SELECTION_ORDER if rule != "net_value" for point in curves[rule]
    ]
    a = max(options, key=lambda p: (p["net_usd_saved"], -p["n_analysts"]))
    feasible = [
        p for p in options if p["sla_breach_rate"] <= 0.10 and not p["n_pending"]
        and (p["wait_p95_hours"] or 0) <= params.sla_hours
    ]
    b = max(feasible, key=lambda p: (p["net_usd_saved"], -p["n_analysts"])) if feasible else None
    return a, b, curves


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
    recommendation, sla_option, curves = _select(arrays["val"], initial, params, seed)
    chosen = replace(initial, priority_rule=recommendation["priority_rule"],
                     n_analysts=recommendation["n_analysts"])

    ranked = {split: _ranking_metrics(values) for split, values in arrays.items()}
    baseline, table = {}, {}
    for rule in PRIORITY_RULES:
        table[rule] = {}
        for split, values in arrays.items():
            metrics = _summary(_run(values, replace(chosen, priority_rule=rule), params, seed))
            no_staff = _run(values, replace(chosen, n_analysts=0), params, seed)
            baseline[split] = metrics["cost_baseline_usd"]
            table[rule][split] = {
                **metrics, **_incremental(metrics, no_staff),
                "average_precision": ranked[split]["average_precision"],
                "fraud_rate": ranked[split]["fraud_rate"],
            }

    sensitivity = []
    settings = {
        "cases_per_analyst_hour": (6, 10, 15),
        "analyst_catch_rate": (0.8, 0.9, 1.0),
        "sla_hours": (2, 4, 8),
    }
    for key, values in settings.items():
        for value in values:
            settings_params = replace(params, **{key: value})
            metrics = _summary(_run(arrays["val"], chosen, settings_params, seed))
            sensitivity.append({"parameter": key, "value": value, **metrics})

    options = {}
    # One option when the best plan also meets the time limit.
    same = sla_option is not None and all(sla_option[k] == recommendation[k] for k in ("priority_rule", "n_analysts"))
    for name, point in (("A", recommendation), ("B", None if same else sla_option)):
        if point is None:
            continue
        policy = replace(chosen, priority_rule=point["priority_rule"], n_analysts=point["n_analysts"])
        estimates = {}
        for split, values in arrays.items():
            reference = replace(policy, n_analysts=0)
            base = _run(values, reference, params, seed)
            metrics = _summary(_run(values, policy, params, seed))
            estimates[split] = {**metrics, **_incremental(metrics, base)}
        deltas = []
        for sampled_seed in range(seed, seed + 20):
            values = arrays["val"]
            pair = [_run(values, p, params, sampled_seed, stochastic=True)["net_usd_saved"]
                    for p in (policy, reference)]
            deltas.append(pair[0] - pair[1])
        options[name] = {
            **asdict(policy), "metrics": estimates,
            "validation_incremental_usd_p5_p95": np.percentile(deltas, [5, 95]).tolist(),
        }
    cost_of_sla = (recommendation["net_usd_saved"] - sla_option["net_usd_saved"]
                   if sla_option is not None else None)

    test = _run(arrays["test"], chosen, params, seed)
    for hour in test["timeline"]:
        hour.pop("resolved_wait_hours")
    # Tabular metrics remain available for each measured grid point.
    # Only the fixed val-selected configuration is used to produce the test timeline.
    return {
        "parameters": {
            **asdict(params), **asdict(COST_CONFIG), "seed": seed,
            "tau_review": initial.tau_review, "tau_block": initial.tau_block,
        },
        "baseline": {"description": "approve all transactions except auto-blocks",
                     "cost_usd_by_split": baseline},
        "rules": table,
        "capacity_curve": curves,
        "recommended": recommendation,
        "staffing_options": options,
        "cost_of_sla_usd": cost_of_sla,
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
        fig.text(0.50, 0.02, "Source: reports/ops_capacity_v3.json (PaySim simulation)",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(directory / name, dpi=150)
        plt.close(fig)

    rec = report["recommended"]
    names = {"prob": "Highest probability first", "expected_loss": "Highest expected loss first",
             "net_value": "Highest net value first", "fifo": "First in, first out"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for rule, color, style in (("prob", "#1f6feb", "-"), ("expected_loss", "#e8590c", "--"), ("fifo", "#868e96", "-")):
        points = report["capacity_curve"][rule]
        ax.plot([p["n_analysts"] for p in points], [p["net_usd_saved"] / 1e6 for p in points],
                color=color, linestyle=style, label=names[rule])
    ax.axvline(rec["n_analysts"], color="#555555", linestyle=":", linewidth=1)
    ax.annotate(f"chosen: {rec['n_analysts']}", (rec["n_analysts"], ax.get_ylim()[0]), xytext=(5, 6),
                textcoords="offset points", fontsize=9)
    ax.set(title="Net savings by number of analysts, validation", xlabel="Analysts per hour",
           ylabel="Net savings (USD million)")
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "m6_10_capacity_curve.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, label, scale, digits in zip(axes, ("n_fraud_caught", "net_usd_saved"),
                                            ("Frauds stopped", "Net savings (USD million)"), (1, 1e6), (0, 1)):
        bars = ax.barh([names[r] for r in PRIORITY_RULES],
                       [report["rules"][r]["test"][key] / scale for r in PRIORITY_RULES], height=0.55, color="#1f6feb")
        ax.bar_label(bars, fmt=f"%.{digits}f", padding=3, fontsize=9)
        ax.margins(x=0.12)
        ax.set_xlabel(label)
    fig.suptitle(f"Priority rules with {rec['n_analysts']} analysts, test")
    save(fig, "m6_11_priority_rules.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    timeline = report["test_timeline"]
    for key, label in (("queue_backlog", "Cases waiting"), ("n_sla_breached", "Cases past the 4-hour limit")):
        ax.plot([row["step"] for row in timeline], [row[key] for row in timeline], label=label)
    ax.set(title="Review queue by hour, test", xlabel="PaySim step (hours)",
           ylabel="Cases")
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
    parser.add_argument("--data-version", default="v3", choices=["v3"])
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    try:
        arrays, contract, paths, test_ap = _load_inputs(args.root, args.data_version, args.processed_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Capacity analysis stopped before output: {exc}\n")

    params = OpsConfig()
    result = build_results(arrays, contract, params, args.seed)
    meta = {"data_version": args.data_version, "created_at": datetime.now(timezone.utc).isoformat(),
            "revision": contract.get("revision", "historical")}
    report = {**meta, **result, "alignment_test_ap": test_ap, "source_files": paths}
    rec = result["recommended"]
    policy = QueuePolicy(contract["tau_review"], contract["tau_block"],
                         rec["priority_rule"], rec["n_analysts"])

    _save_figures(report, args.root / "reports/figures")
    _write_json(args.root / "reports/ops_capacity_v3.json", report)
    _write_json(args.root / "artifacts/ops_policy.json", {
        **meta, **asdict(policy), **asdict(params), "staffing_options": result["staffing_options"],
        "cost_of_sla_usd": result["cost_of_sla_usd"],
    })
    print(f"Test AP alignment passed ({test_ap:.6f}); validation selected {policy}.")


if __name__ == "__main__":
    main()
