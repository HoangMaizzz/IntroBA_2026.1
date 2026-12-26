import numpy as np
import pytest

from src.models.cost_sensitive import (
    APPROVE, BLOCK, REVIEW, action_costs, expected_cost_actions, paired_bootstrap,
    threshold_actions, training_weights,
)
from src.models.metrics_and_cost import evaluate_policy


def test_amount_variants_keep_mean_fraud_weight_and_leave_legitimate_rows_alone():
    y = np.array([0, 1, 1, 0, 1])
    amount = np.array([9e6, 10.0, 1_000.0, 5.0, 100_000.0])
    for name in ("amount_log", "amount_sqrt", "amount_linear"):
        w = training_weights(name, y, amount)
        assert w[y == 1].mean() == pytest.approx(1.0)
        assert (w[y == 0] == 1).all()
        assert (np.diff(w[y == 1]) > 0).all()
    assert training_weights("full_cost_ratio", y, amount)[1] == pytest.approx(35 / 4)
    with pytest.raises(ValueError):
        training_weights("nope", y, amount)


def test_expected_cost_rule_picks_cheapest_action():
    # Same 1% probability: a small order is approved, a large one is reviewed.
    actions = expected_cost_actions(np.array([0.01, 0.01, 0.9]), np.array([50.0, 10_000.0, 10_000.0]))
    assert actions.tolist() == [APPROVE, REVIEW, BLOCK]
    assert expected_cost_actions(np.array([0.01]), np.array([1_000.0]), review_price=5).tolist() == [APPROVE]
    # Analysts who miss half the fraud make blocking the better choice at the same probability.
    probability, amount = np.array([0.5]), np.array([10_000.0])
    assert expected_cost_actions(probability, amount).tolist() == [REVIEW]
    assert expected_cost_actions(probability, amount, catch_rate=0.5).tolist() == [BLOCK]


@pytest.mark.parametrize("catch_rate", [1.0, 0.9])
def test_action_costs_match_the_existing_policy_evaluator(catch_rate):
    rng = np.random.default_rng(0)
    y, p, amount = rng.integers(0, 2, 500), rng.random(500), rng.random(500) * 1e4
    expected = evaluate_policy(y, p, amount, 0.3, 0.8, analyst_catch_rate=catch_rate)["total_cost_usd"]
    actual = action_costs(y, amount, threshold_actions(p, 0.3, 0.8), catch_rate).sum()
    assert actual == pytest.approx(expected, abs=0.01)


def test_paired_bootstrap_is_zero_for_equal_policies():
    assert paired_bootstrap(np.ones(9), np.ones(9)) == {"difference_usd": 0.0, "low": 0.0, "high": 0.0}
    result = paired_bootstrap(np.full(400, 2.0), np.ones(400))
    assert result["low"] < result["difference_usd"] == 400 < result["high"]
