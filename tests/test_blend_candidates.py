import numpy as np
import pytest

from src.models.blend_candidates import HOLDOUTS, ap_difference, build, row_costs, weight_grid
from src.models.metrics_and_cost import evaluate_policy


def test_weights_add_up_to_one_and_use_every_model():
    for n in (1, 2, 3):
        grid = weight_grid(n)
        assert all(len(w) == n and min(w) >= .1 and sum(w) == pytest.approx(1) for w in grid)
    assert len(weight_grid(2)) == 9 and len(weight_grid(3)) == 36


@pytest.mark.parametrize("catch", [1.0, .9])
def test_row_costs_add_up_to_the_policy_cost(catch):
    rng = np.random.default_rng(1)
    y, score, amount = (rng.random(500) < .1).astype(int), rng.random(500), rng.uniform(1, 900, 500)
    total = evaluate_policy(y, score, amount, .4, .8, analyst_catch_rate=catch)["total_cost_usd"]
    assert row_costs(y, score, amount, .4, .8, catch).sum() == pytest.approx(total, abs=.01)


def test_choices_do_not_depend_on_test_or_oot():
    rng = np.random.default_rng(2)

    def period(flip):
        y = (np.arange(4000) % 100 == 0).astype(int)
        raw = {m: np.clip(.6 * y * rng.random(4000) + .2 * rng.random(4000), 0, 1) for m in ("a", "b")}
        return (1 - y if flip else y), raw, rng.uniform(1, 900, 4000)

    val, held_out, flipped = period(False), period(False), period(True)

    def choose(other):
        targets = {s: {"y": p[0], "amount": p[2]} for s, p in zip(HOLDOUTS, (val, other, other))}
        raw = {m: {s: p[1][m] for s, p in zip(HOLDOUTS, (val, other, other))} for m in ("a", "b")}
        result = build(("a", "b"), raw, targets, 42)["result"]
        return result["weights"], result["thresholds"], result["val"]

    assert choose(held_out) == choose(flipped)


def test_ap_difference_is_zero_for_the_same_scores_and_positive_for_better_ones():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < .05).astype(int)
    noise = rng.random(2000)
    assert ap_difference(y, noise, noise, draws=20) == {"difference": 0, "low": 0, "high": 0}
    assert ap_difference(y, y + noise, noise, draws=20)["low"] > 0
