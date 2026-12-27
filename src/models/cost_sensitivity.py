"""Re-optimise the thresholds under different cost assumptions (used by run_serving_evidence)."""

from dataclasses import replace
from itertools import product

from src.config import COST_CONFIG
from src.models.champion_selection import meets_guardrails
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds

# One assumption moves at a time. Each range contains the value in COST_CONFIG.
ONE_WAY_VALUES = {
    "chargeback_fee_usd": (0., 15., 25., 50., 100.),
    "manual_review_cost_usd": (1., 2., 4., 8., 16.),
    "false_decline_friction_cost_usd": (5., 15., 50., 150., 500.),
    "max_review_rate": (.005, .01, .025, .05, .10),
    "target_max_fpr": (.00001, .0001, .001, .01, .02),
    # PaySim payments are far larger than shop orders, so the fees look small next to them.
    "amount_scale": (.0001, .001, .01, .1, 1.),
}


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


def run_one_way(validation, holdouts, deployed):
    """Change one assumption at a time.

    `holdouts` maps a period name to (labels, scores, amounts). For each value the result
    has the cost with thresholds chosen again on validation, and with the deployed ones kept.
    """
    rows = []
    for name, values in ONE_WAY_VALUES.items():
        for value in values:
            scale = value if name == "amount_scale" else 1.
            config = COST_CONFIG if name == "amount_scale" else replace(COST_CONFIG, **{name: value})
            y_val, p_val, amount_val = validation
            chosen = optimize_dual_thresholds(y_val, p_val, amount_val * scale, config, extra_thresholds=deployed)
            periods = {k: (y, p, amount * scale) for k, (y, p, amount) in holdouts.items()}
            rows.append({
                "assumption": name, "value": value, "is_base": value == getattr(COST_CONFIG, name, 1.),
                "tau_review": chosen["tau_review"], "tau_block": chosen["tau_block"],
                "val_policy": chosen,
                "retuned": {k: evaluate_policy(*d, chosen["tau_review"], chosen["tau_block"], config)
                            for k, d in periods.items()},
                "deployed": {k: evaluate_policy(*d, *deployed, config) for k, d in periods.items()},
            })
    return rows
