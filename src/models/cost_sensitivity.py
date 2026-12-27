"""Re-optimise the thresholds under different cost assumptions (used by serving_replay and run_serving_evidence)."""

from dataclasses import replace
from itertools import product

import numpy as np

from src.config import COST_CONFIG
from src.models.champion_selection import meets_guardrails
from src.models.metrics_and_cost import candidate_thresholds, evaluate_policy, optimize_dual_thresholds

# One assumption moves at a time. Each range contains the value in COST_CONFIG.
ONE_WAY_VALUES = {
    "chargeback_fee_usd": (0., 15., 25., 50., 100.),
    "manual_review_cost_usd": (1., 2., 4., 8., 16.),
    "false_decline_friction_cost_usd": (5., 15., 50., 150., 500.),
    "max_review_rate": (.005, .01, .025, .05, .10),
    "target_max_fpr": (.00001, .0001, .001, .01, .02),
    # PaySim payments are far larger than shop orders, so the fees look small next to them.
    "amount_scale": (.0001, .001, .01, .1, 1.),
    "analyst_catch_rate": (.7, .8, .9, .95, 1.),
}

# The two assumptions that pull the block threshold in opposite directions, over plausible ranges.
CATCH_RATES = (1., .95, .9, .8)
FALSE_BLOCK_COSTS = (15., 50., 150., 500.)

# Leave-one-out: the thresholds are chosen as if this part of the cost did not exist.
ABLATIONS = {
    "full": {},
    "no_chargeback_fee": {"chargeback_fee_usd": 0.},
    "no_review_cost": {"manual_review_cost_usd": 0.},
    "no_false_block_cost": {"false_decline_friction_cost_usd": 0.},
    "no_review_limit": {"max_review_rate": 1.},
    "no_false_block_limit": {"target_max_fpr": 1.},
    "same_loss_per_fraud": {},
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


def choose_block_threshold(validation, tau_review):
    """Pick the block threshold that is never far from the best one, whichever assumption holds.

    Every candidate is priced on validation under all pairs of CATCH_RATES and FALSE_BLOCK_COSTS.
    Its regret in a pair is the extra cost against the best candidate there. The candidate with the
    smallest worst regret wins (minimax regret), so no single unproven assumption decides.
    """
    _, score, _ = validation
    candidates = candidate_thresholds(score)
    candidates = candidates[(candidates >= tau_review) & (candidates <= 1)]
    costs = np.full((len(candidates), len(CATCH_RATES) * len(FALSE_BLOCK_COSTS)), np.inf)
    for j, (catch, friction) in enumerate(product(CATCH_RATES, FALSE_BLOCK_COSTS)):
        config = replace(COST_CONFIG, false_decline_friction_cost_usd=friction)
        for i, tau_block in enumerate(candidates):
            policy = evaluate_policy(*validation, tau_review, tau_block, config, catch)
            if meets_guardrails(policy, config):
                costs[i, j] = policy["total_cost_usd"]
    if not np.isfinite(costs).all(axis=1).any():
        raise ValueError("No block threshold meets the operational limits")
    worst = (costs - costs.min(axis=0)).max(axis=1)
    return float(candidates[worst.argmin()]), {
        "rule": "Smallest worst-case regret on validation",
        "analyst_catch_rates": CATCH_RATES, "false_block_costs": FALSE_BLOCK_COSTS,
        "worst_regret_usd": {f"{t:.6g}": round(float(w), 2) for t, w in zip(candidates, worst) if np.isfinite(w)},
    }


def run_one_way(validation, holdouts, start):
    """Change one assumption at a time.

    `holdouts` maps a period name to (labels, scores, amounts). For each value the result
    has the cost with thresholds chosen again on validation, and with the `start` ones kept.
    """
    rows = []
    for name, values in ONE_WAY_VALUES.items():
        for value in values:
            scale = value if name == "amount_scale" else 1.
            catch = value if name == "analyst_catch_rate" else 1.
            config = replace(COST_CONFIG, **{name: value}) if hasattr(COST_CONFIG, name) else COST_CONFIG
            y_val, p_val, amount_val = validation
            chosen = optimize_dual_thresholds(y_val, p_val, amount_val * scale, config, catch, extra_thresholds=start)
            periods = {k: (y, p, amount * scale) for k, (y, p, amount) in holdouts.items()}
            rows.append({
                "assumption": name, "value": value, "is_base": value == getattr(COST_CONFIG, name, 1.),
                "tau_review": chosen["tau_review"], "tau_block": chosen["tau_block"],
                "val_policy": chosen,
                "retuned": {k: evaluate_policy(*d, chosen["tau_review"], chosen["tau_block"], config, catch)
                            for k, d in periods.items()},
                "kept": {k: evaluate_policy(*d, *start, config, catch) for k, d in periods.items()},
            })
    return rows


def run_ablation(validation, holdouts, extra_thresholds=()):
    """Choose thresholds without one part of the cost, then price them with the full cost."""
    y, score, amount = validation
    rows = []
    for name, change in ABLATIONS.items():
        # The same total loss, spread evenly, so the policy no longer knows that amounts differ.
        used = np.full(len(amount), amount[y == 1].mean()) if name == "same_loss_per_fraud" else amount
        chosen = optimize_dual_thresholds(y, score, used, replace(COST_CONFIG, **change),
                                          extra_thresholds=extra_thresholds)
        pair = chosen["tau_review"], chosen["tau_block"]
        rows.append({
            "removed": name, "tau_review": pair[0], "tau_block": pair[1],
            "policies": {k: evaluate_policy(*d, *pair, COST_CONFIG)
                         for k, d in {"val": validation, **holdouts}.items()},
        })
    return rows


def run_catch_by_false_block(validation, holdouts, start):
    """Change analyst accuracy and the cost of a wrong block together, because they pull apart."""
    rows = []
    for catch, friction in product(CATCH_RATES, FALSE_BLOCK_COSTS):
        config = replace(COST_CONFIG, false_decline_friction_cost_usd=friction)
        chosen = optimize_dual_thresholds(*validation, config, catch, extra_thresholds=start)
        pair = chosen["tau_review"], chosen["tau_block"]
        rows.append({
            "analyst_catch_rate": catch, "false_decline_cost": friction,
            "tau_review": pair[0], "tau_block": pair[1],
            "retuned": {k: evaluate_policy(*d, *pair, config, catch) for k, d in holdouts.items()},
            "kept": {k: evaluate_policy(*d, *start, config, catch) for k, d in holdouts.items()},
        })
    return rows
