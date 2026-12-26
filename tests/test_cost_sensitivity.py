import numpy as np

from src.models.cost_sensitivity import run_grid
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds


def test_every_scenario_stays_within_the_limits():
    rng = np.random.default_rng(42)
    labels = np.arange(200) % 10 == 0
    score, amounts = 0.6 * rng.random(200) + 0.4 * labels, rng.uniform(0, 10000, 200)
    rows = run_grid((labels, score, amounts), (labels[::-1], score[::-1], amounts))
    assert len({(r["review_cost"], r["false_decline_cost"], r["analyst_catch_rate"], r["fn_multiplier"])
                for r in rows}) == 36
    for row in rows:
        val, test = row["val_policy"], row["test_policy"]
        assert val["review_rate"] <= .05 and val["auto_block_fpr"] <= .01
        assert val["tau_review"] == test["tau_review"] <= test["tau_block"] == val["tau_block"]


def test_baseline_and_no_test_leakage():
    y = np.arange(100) < 3
    scores = np.linspace(.95, .1, 100)
    val = (y, scores, np.full(100, 500.))
    test = (y[::-1], scores, np.full(100, 80.))
    rows = run_grid(val, test)
    assert [r["val_policy"] for r in rows] == [r["val_policy"] for r in run_grid(val, val)]
    baseline, = [row for row in rows if row["review_cost"] == 4 and row["false_decline_cost"] == 15
                 and row["analyst_catch_rate"] == row["fn_multiplier"] == 1]
    expected = optimize_dual_thresholds(*val)
    assert baseline["val_policy"] == expected
    assert baseline["test_policy"] == evaluate_policy(*test, expected["tau_review"], expected["tau_block"])
