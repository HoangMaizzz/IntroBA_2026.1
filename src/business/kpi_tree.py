"""B09 / Task 5: compute the values shown on the KPI tree (docs/business/kpi_tree.md).

Reads the deployed model's policy results from reports/score_source_check.json (or the
training benchmark in reports/modeling_summary.json when that replay is absent) and the
cost matrix from src/config.py, then writes reports/kpi_tree.json. No number in
the KPI tree page is typed by hand: every value there comes from this file.

Run:  python -m src.business.kpi_tree
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from src.config import COST_CONFIG, MODELING_SUMMARY_PATH, OUT_ROOT

KPI_TREE_PATH = f"{OUT_ROOT}/reports/kpi_tree.json"
SPLITS = {"val": "val_policy", "test": "test_policy", "oot": "oot_policy"}


def _node_values(pol: Dict[str, Any]) -> Dict[str, Any]:
    """Map one evaluate_policy() result onto the KPI tree nodes."""
    n_tx = pol["auto_approve_count"] + pol["manual_review_count"] + pol["auto_block_count"]
    catch = pol["fraud_catch_rate_combined"]
    per_1k = 1000.0 / n_tx

    return {
        "n_transactions": n_tx,
        "O_net_fraud_loss_usd": pol["total_cost_usd"],
        "O_net_fraud_loss_per_1k_tx_usd": round(pol["total_cost_usd"] * per_1k, 2),
        "D1_missed_fraud_cost_usd": pol["missed_fraud_cost_usd"],
        "D2_review_cost_usd": pol["review_cost_usd"],
        "D3_false_decline_cost_usd": pol["false_decline_cost_usd"],
        "baseline_approve_all_loss_usd": pol["do_nothing_loss_usd"],
        "baseline_approve_all_loss_per_1k_tx_usd": round(pol["do_nothing_loss_usd"] * per_1k, 2),
        "net_loss_avoided_vs_baseline_usd": pol["net_loss_avoided_usd"],
        "leading": {
            "L1_fraud_catch_rate_combined": catch,
            "L1_fraud_missed_count": pol["fn_count"],
            "L2_review_rate": pol["review_rate"],
            "L2_review_count": pol["manual_review_count"],
            "L3_auto_block_rate": pol["auto_block_rate"],
            "L3_auto_block_fpr": pol["auto_block_fpr"],
            "L3_false_block_count": pol["fp_block_count"],
            "L3_precision_auto_block": pol["precision_auto_block"],
        },
        "guardrails_ok": {
            "review_rate_le_max": pol["review_rate"] <= COST_CONFIG.max_review_rate,
            "auto_block_fpr_le_max": pol["auto_block_fpr"] <= COST_CONFIG.target_max_fpr,
        },
        "levers": {"tau_review": pol["tau_review"], "tau_block": pol["tau_block"]},
    }


def build_kpi_tree(summary_path: str = MODELING_SUMMARY_PATH) -> Dict[str, Any]:
    source = Path(summary_path)
    summary = json.loads(source.read_text(encoding="utf-8"))
    champion = summary["selection_metadata"]["champion_model_key"]
    row = next(r for r in summary["benchmark"] if r["model_key"] == champion)

    out = {
        "data_version": summary["data_version"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": summary_path,
        "champion_model_key": champion,
        "champion_model_label": row["model_label"],
        "cost_matrix": {
            "chargeback_fee_usd": COST_CONFIG.chargeback_fee_usd,
            "manual_review_cost_usd": COST_CONFIG.manual_review_cost_usd,
            "false_decline_friction_cost_usd": COST_CONFIG.false_decline_friction_cost_usd,
        },
        "guardrails": {
            "max_review_rate": COST_CONFIG.max_review_rate,
            "target_max_auto_block_fpr": COST_CONFIG.target_max_fpr,
        },
        "assumptions": [
            "Analysts catch 100% of fraud sent to review (analyst_catch_rate = 1.0).",
            "Fraud loss = amount + chargeback fee; amounts are PaySim units, not real e-commerce order values.",
            "Values are simulated on PaySim, not measured in production.",
        ],
        "splits": {name: _node_values(row[key]) for name, key in SPLITS.items()},
    }
    # The deployed model was scored again after the benchmark, so its replay is the current result.
    audit_path = source.with_name("score_source_check.json")
    if summary["data_version"] == "v2" and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["model_name"] == champion:
            out["source"] = str(audit_path)
            out["splits"] = {name: _node_values(audit["splits"][name]["policy"]) for name in SPLITS}
    # Fraud count on test comes from the champion's error analysis (by transaction type).
    err = summary.get("error_analysis", {})
    if err.get("champion_key") == champion:
        out["splits"]["test"]["leading"]["L1_fraud_count"] = sum(r["frauds"] for r in err["by_type"])
    ops_path = source.with_name("ops_capacity_v2.json")
    if summary["data_version"] == "v2" and ops_path.is_file():
        ops = json.loads(ops_path.read_text(encoding="utf-8"))
        if ops["data_version"] != summary["data_version"]:
            raise ValueError("Capacity report and modeling summary use different data versions.")
        chosen = ops["recommended"]
        ops_rows = ops["rules"][chosen["priority_rule"]]
        out["operations"] = {
            "source": str(ops_path),
            "baseline": "Zero analysts with the same block thresholds and OTP fallback",
            "revision": ops.get("revision", "historical"),
            "staffing_options": ops["staffing_options"],
            "cost_of_sla_usd": ops["cost_of_sla_usd"],
            "incremental_net_usd_per_analyst_hour": {
                split: ops_rows[split]["incremental_net_usd_per_analyst_hour"] for split in SPLITS
            },
            "value_recall_at_k": ops["value_recall_at_k"],
            "levers": {**chosen, "otp_fallback": ops["parameters"]["fallback"]},
        }
        for split in SPLITS:
            out["splits"][split]["leading"]["L2b_queue_wait_hours_p95"] = ops_rows[split]["wait_p95_hours"]
    else:
        out["operations"] = {"status": "CHƯA CHẠY", "source": str(ops_path)}
    return out


def main() -> None:
    out = build_kpi_tree()
    Path(KPI_TREE_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(KPI_TREE_PATH).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {KPI_TREE_PATH} (champion = {out['champion_model_key']})")


if __name__ == "__main__":
    main()
