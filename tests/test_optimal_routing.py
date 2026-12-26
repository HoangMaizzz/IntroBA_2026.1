from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.config import OpsConfig
from src.ops.optimal_routing import (
    APPROVE, BLOCK, OTP, REVIEW_OTP, expected_gains, expected_net_value, realised_rows, recommend, review_cutoff,
    route, staffing_curve, stop_rates,
)
from src.ops.queue_sim import QueuePolicy, simulate_queue

PARAMS = OpsConfig()


def sample(n=240, hours=12, seed=5):
    rng = np.random.default_rng(seed)
    return (np.sort(rng.integers(1, hours + 1, n)), rng.lognormal(7, 2, n), rng.binomial(1, 0.2, n),
            rng.beta(0.6, 4, n))


def test_route_respects_capacity_contact_set_and_block_threshold():
    step, amount, _, p = sample()
    contact = p >= 0.02
    actions, price = route(step, p, amount, contact, 0.6, 3, PARAMS)
    assert max(np.bincount(step[actions == REVIEW_OTP])) == 3
    assert np.array_equal(actions == BLOCK, p >= 0.6)
    assert (actions[~contact] == APPROVE).all()
    assert (price >= 0).all() and price.max() > 0


def test_route_is_the_exact_optimum_for_one_hour():
    rng = np.random.default_rng(11)
    for _ in range(20):
        p, amount = rng.beta(0.5, 5, 6), rng.lognormal(3, 2, 6)
        actions, _ = route(np.ones(6, dtype=int), p, amount, np.ones(6, bool), 1.1, 2, PARAMS)
        best = max(
            expected_net_value(p, amount, np.array(plan), PARAMS)
            for plan in product((APPROVE, OTP, REVIEW_OTP), repeat=6) if plan.count(REVIEW_OTP) <= 2
        )
        assert expected_net_value(p, amount, actions, PARAMS) == pytest.approx(best)


def test_shadow_price_is_the_value_of_one_more_slot():
    step, amount, _, p = sample(hours=1)
    contact = np.ones(len(p), bool)
    few, price = route(step, p, amount, contact, 1.1, 4, PARAMS)
    more, _ = route(step, p, amount, contact, 1.1, 5, PARAMS)
    gain = expected_net_value(p, amount, more, PARAMS) - expected_net_value(p, amount, few, PARAMS)
    assert gain == pytest.approx(price[0])


def test_realised_cost_averages_to_the_expected_gain_when_scores_are_calibrated():
    p, amount = np.full(200_000, 0.1), np.full(200_000, 500.0)
    y = np.random.default_rng(3).binomial(1, p)
    for action, gain in zip((OTP, REVIEW_OTP), expected_gains(p, amount, PARAMS)):
        saved = (realised_rows(y, amount, np.zeros(len(p), int), PARAMS)
                 - realised_rows(y, amount, np.full(len(p), action), PARAMS))
        assert saved.mean() == pytest.approx(gain[0], rel=0.03)


def test_extra_otp_adds_nothing_when_it_never_stops_fraud():
    rate = stop_rates(replace(PARAMS, otp_after_review_stop_rate=0.0))
    assert rate[REVIEW_OTP] == pytest.approx(PARAMS.analyst_catch_rate)


def test_staffing_value_peaks_and_recommendation_follows_the_cutoffs():
    step, amount, _, p = sample(3000, hours=10)
    values = [r["expected_net_value_usd"] for r in
              staffing_curve(step, amount, p, p >= 0.02, 0.6, PARAMS, range(0, 40))]
    assert 0 < int(np.argmax(values)) < 39
    policy = {"otp_from_usd_at_risk": 1.0 / PARAMS.otp_fraud_stop_rate, "review_from_usd_at_risk": review_cutoff(2.5, PARAMS)}
    assert recommend(0.9, 100, True, True, policy) == "block"
    assert recommend(0.5, 1000, True, False, policy) == "review_and_otp"
    assert recommend(0.01, 500, True, False, policy) == "otp"
    assert recommend(0.5, 1000, False, False, policy) == "approve"


def test_drained_queue_finishes_every_case_and_row_costs_add_up():
    rng = np.random.default_rng(81)
    step, amount = np.repeat(np.arange(1, 13), 20), rng.integers(100, 10_000, 240)
    y, p = rng.binomial(1, 0.25, 240), rng.uniform(0.01, 0.9, 240)
    policy = QueuePolicy(0.10, 0.95, "expected_loss", 1)
    assert simulate_queue(step, amount, y, p, policy)["n_pending"] > 0
    result = simulate_queue(step, amount, y, p, policy, drain=True, return_rows=True)
    assert result["n_pending"] == 0
    assert result["reviewed"].sum() == result["n_reviewed"]
    assert result["n_reviewed"] + result["n_sla_breached"] == result["n_candidates"]
