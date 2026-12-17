from pathlib import Path

import numpy as np
import pytest

from src.config import BusinessCostConfig
from src.models.champion_selection import replay_benchmark, select_champion
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds


def test_v1_selection_and_holdout_warning():
    reports = Path(__file__).resolve().parents[1] / "reports"
    result = replay_benchmark(reports / "modeling_summary_v1.json", reports / "cleaning_summary.json")
    assert result["champion"] == "lgbm"
    assert len(result["candidates"]) == 7
    assert result["candidates"]["lgbm"]["val"]["total_cost_usd"] == 134652.68
    assert not result["candidates"]["gbdt_dl_blend"]["oot"]["guardrail_ok"]


def test_guardrails_precede_cost_and_ap_breaks_ties():
    def row(key, cost, ap, review, fpr):
        return {"model_key": key, "val_metrics": {"auc_pr": ap},
                "val_policy": {"total_cost_usd": cost, "review_rate": review, "auto_block_fpr": fpr}}

    rows = [row("over_review", 1, 1, .050001, 0), row("over_fpr", 1, 1, 0, .010001),
            row("a", 2, .7, .05, .01), row("b", 2, .8, .05, .01)]
    assert select_champion(rows)["model_key"] == "b"
    with pytest.raises(ValueError, match="No candidate"):
        select_champion(rows[:2])


def test_default_cost_and_imperfect_review():
    labels = np.array([1, 1, 0, 1, 0])
    scores = np.array([.01, .25, .25, .8, .9])
    amounts = np.array([100., 200., 10., 300., 30.])
    base = evaluate_policy(labels, scores, amounts, .25, .8)
    assert base["total_cost_usd"] == 125 + 2 * 4 + 15
    changed = evaluate_policy(labels, scores, amounts, .25, .8, analyst_catch_rate=.8, fn_multiplier=1.4)
    assert changed["missed_fraud_cost_usd"] == pytest.approx(1.4 * (125 + .2 * 225))
    assert changed["fraud_catch_rate_combined"] == pytest.approx(.6)
    assert changed["net_loss_avoided_usd"] == pytest.approx(1.4 * (600 + 75) - changed["total_cost_usd"])


def test_optimizer_matches_exhaustive_scenario_cost():
    labels = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([.01, .1, .35, .5, .85, .95])
    amounts = np.array([5., 50., 20., 300., 150., 80.])
    cfg = BusinessCostConfig(max_review_rate=.5, target_max_fpr=.34)
    optimized = optimize_dual_thresholds(labels, scores, amounts, cfg, .8, 1.4)
    candidates = [*scores, 1.0001]
    policies = [evaluate_policy(labels, scores, amounts, r, b, cfg, .8, 1.4)
                for r in candidates for b in candidates if r <= b]
    assert optimized["total_cost_usd"] == min(
        p["total_cost_usd"] for p in policies if p["review_rate"] <= .5 and p["auto_block_fpr"] <= .34)
