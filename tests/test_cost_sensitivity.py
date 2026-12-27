import numpy as np

from src.config import COST_CONFIG
from src.models.cost_sensitivity import (
    ABLATIONS, ONE_WAY_VALUES, choose_block_threshold, run_ablation, run_catch_by_false_block, run_grid, run_one_way,
)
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


def test_one_way_changes_one_assumption_and_reports_the_deployed_thresholds():
    rng = np.random.default_rng(7)
    y = np.arange(400) % 20 == 0
    score, amounts = 0.6 * rng.random(400) + 0.4 * y, rng.uniform(10, 5000, 400)
    data, deployed = (y, score, amounts), (.55, .9)
    rows = run_one_way(data, {"test": data}, deployed)
    assert len(rows) == sum(map(len, ONE_WAY_VALUES.values()))
    base = [r for r in rows if r["is_base"]]
    assert {r["assumption"] for r in base} == set(ONE_WAY_VALUES)
    expected = optimize_dual_thresholds(*data, extra_thresholds=deployed)
    assert all(r["val_policy"] == expected for r in base)
    assert all(r["kept"]["test"] == evaluate_policy(*data, *deployed, COST_CONFIG) for r in base)
    for r in rows:
        if r["assumption"] == "amount_scale":
            assert r["kept"]["test"] == evaluate_policy(y, score, amounts * r["value"], *deployed, COST_CONFIG)
        limits = {"max_review_rate": .05, "target_max_fpr": .01, r["assumption"]: r["value"]}
        assert r["val_policy"]["review_rate"] <= limits["max_review_rate"]
        assert r["val_policy"]["auto_block_fpr"] <= limits["target_max_fpr"]


def test_ablation_prices_every_choice_with_the_full_cost():
    rng = np.random.default_rng(3)
    y = np.arange(400) % 20 == 0
    score, amounts = 0.6 * rng.random(400) + 0.4 * y, rng.uniform(10, 5000, 400)
    data = (y, score, amounts)
    rows = run_ablation(data, {"test": data})
    assert [r["removed"] for r in rows] == list(ABLATIONS)
    assert rows[0]["policies"]["val"] == optimize_dual_thresholds(*data)
    for r in rows:
        assert r["policies"]["test"] == evaluate_policy(*data, r["tau_review"], r["tau_block"], COST_CONFIG)
        # Dropping a cost can never beat the full cost on the data used to choose; dropping a limit can.
        if not r["removed"].endswith("_limit"):
            assert r["policies"]["val"]["total_cost_usd"] >= rows[0]["policies"]["val"]["total_cost_usd"]
    pairs = run_catch_by_false_block(data, {"test": data}, (.55, .9))
    assert len(pairs) == 16
    # The thresholds were chosen on this data with the deployed pair among the options.
    assert all(r["retuned"]["test"]["total_cost_usd"] <= r["kept"]["test"]["total_cost_usd"] for r in pairs
               if r["kept"]["test"]["review_rate"] <= .05 and r["kept"]["test"]["auto_block_fpr"] <= .01)


def test_block_threshold_has_the_smallest_worst_regret_and_meets_the_limits():
    rng = np.random.default_rng(5)
    y = np.arange(2000) % 50 == 0
    score, amounts = 0.5 * rng.random(2000) ** 4 + 0.5 * y * rng.random(2000), rng.uniform(10, 5000, 2000)
    review = float(np.quantile(score, .96))
    tau, choice = choose_block_threshold((y, score, amounts), review)
    worst = choice["worst_regret_usd"]
    assert worst[f"{tau:.6g}"] == min(worst.values()) and tau >= review
    assert evaluate_policy(y, score, amounts, review, tau)["auto_block_fpr"] <= .01
