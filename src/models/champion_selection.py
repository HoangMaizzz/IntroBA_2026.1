"""Select a cost-constrained champion, including from a saved Module 5 benchmark."""

import argparse
import json
from pathlib import Path

from src.config import COST_CONFIG


def meets_guardrails(policy, config=COST_CONFIG):
    return (policy["review_rate"] <= config.max_review_rate
            and policy["auto_block_fpr"] <= config.target_max_fpr)


def select_champion(rows, config=COST_CONFIG):
    eligible = []
    for row in rows:
        policy = row["val_policy"]
        passed = meets_guardrails(policy, config)
        print(f"{row['model_key']:24} val_cost=${policy['total_cost_usd']:,.2f} "
              f"review={policy['review_rate']:.4%} block_FPR={policy['auto_block_fpr']:.4%} "
              f"eligible={passed}")
        if passed:
            eligible.append(row)
    if not eligible:
        raise ValueError("No candidate meets both validation guardrails")
    winner = min(eligible, key=lambda r: (r["val_policy"]["total_cost_usd"],
                                          -r["val_metrics"]["auc_pr"], r["model_key"]))
    print(f"Selected champion: {winner['model_key']}")
    return winner


def replay_benchmark(benchmark_path, cleaning_path):
    """Replay stored v1 policies; recover exact rates from counts for guardrail checks."""
    rows = json.loads(benchmark_path.read_text(encoding="utf-8"))["benchmark"]
    splits = json.loads(cleaning_path.read_text(encoding="utf-8"))["splits"]
    comparison = {}
    for row in rows:
        model = comparison[row["model_key"]] = {}
        for split, dataset, metrics in (("val", "val", "val_metrics"),
                                        ("test", "test_in_regime", "test_calibrated_metrics"),
                                        ("oot", "oot_drift_stream", "oot_calibrated_metrics")):
            policy = row[f"{split}_policy"]
            n, fraud = splits[dataset]["rows"], splits[dataset]["fraud_count"]
            if sum(policy[k] for k in ("auto_approve_count", "manual_review_count", "auto_block_count")) != n:
                raise ValueError(f"Split size mismatch for {dataset}")
            policy["review_rate"] = policy["manual_review_count"] / n
            policy["auto_block_fpr"] = policy["fp_block_count"] / (n - fraud)
            ap = row[metrics]["auc_pr"]
            model[split] = {k: policy[k] for k in ("tau_review", "tau_block", "total_cost_usd",
                                                   "review_rate", "auto_block_fpr")}
            model[split].update(guardrail_ok=meets_guardrails(policy), ap=ap,
                                fraud_rate=fraud/n, ap_over_fraud_rate=ap/(fraud/n))
    winner = select_champion(rows)
    return {"benchmark_source": benchmark_path.as_posix(), "split_source": cleaning_path.as_posix(),
            "champion": winner["model_key"], "candidates": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("reports/modeling_summary.json"))
    parser.add_argument("--cleaning", type=Path, default=Path("reports/cleaning_summary.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay_benchmark(args.benchmark, args.cleaning)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
