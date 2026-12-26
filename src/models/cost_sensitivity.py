"""Re-optimise the thresholds under different cost assumptions (used by run_serving_evidence)."""

from dataclasses import replace
from itertools import product

from src.config import COST_CONFIG
from src.models.champion_selection import meets_guardrails
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds


def run_grid(validation, test, extra_thresholds=()):
    """Optimize each policy on calibrated validation scores, then freeze it for test."""
    rows = []
    for review, decline, catch, multiplier in product((4, 10), (15, 50), (.8, .9, 1.), (.6, 1., 1.4)):
        config = replace(COST_CONFIG, manual_review_cost_usd=review,
                         false_decline_friction_cost_usd=decline)
        val_policy = optimize_dual_thresholds(*validation, config, catch, multiplier, extra_thresholds)
        if not meets_guardrails(val_policy, config):
            raise ValueError("Optimized validation policy exceeds operational limits")
        test_policy = evaluate_policy(*test, val_policy["tau_review"], val_policy["tau_block"],
                                      config, catch, multiplier)
        rows.append({
            "review_cost": review, "false_decline_cost": decline,
            "analyst_catch_rate": catch, "fn_multiplier": multiplier,
            "val_policy": val_policy, "test_policy": test_policy,
            "test_guardrail_ok": meets_guardrails(test_policy, config),
        })
    return rows
