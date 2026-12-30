import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import COST_CONFIG
from src.models.metrics_and_cost import evaluate_policy
from src.models.threshold_exchange import GRID, break_even, cost_by_threshold, cost_parts, curves, robust_threshold, total, walk_forward


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 6000
    step = np.sort(rng.integers(281, 420, n))
    y = (rng.random(n) < 0.05).astype(int)
    score = np.clip(np.where(y == 1, rng.beta(4, 1, n), rng.beta(1, 30, n)), 0, 1)
    split = np.where(step <= 340, "val", np.where(step <= 400, "test", "oot"))
    return pd.DataFrame({"split": split, "step": step, "day": (step - 1) // 24 + 1, "customer_id": np.arange(n) // 2,
                         "y": y, "amount": rng.uniform(10, 5000, n), "score": score})


def test_curves_match_direct_counts(frame):
    y, score, amount = (frame[c].to_numpy() for c in ("y", "score", "amount"))
    left, wrong = curves(y, score, amount, [0.02, 0.5])
    for i, tau in enumerate((0.02, 0.5)):
        assert left[i] == pytest.approx(amount[(y == 1) & (score < tau)].sum())
        assert wrong[i] == ((y == 0) & (score >= tau)).sum()


def test_robust_threshold_has_the_smallest_worst_ratio(frame):
    left, wrong = curves(frame["y"], frame["score"].to_numpy(), frame["amount"].to_numpy())
    chosen, worst = robust_threshold(left, wrong)
    assert worst[np.flatnonzero(GRID == chosen)[0]] == worst.min() >= 1


def test_break_even_is_the_rate_where_both_thresholds_cost_the_same(frame):
    result = break_even(frame, 0.05, 0.5)
    left, wrong = curves(frame["y"], frame["score"].to_numpy(), frame["amount"].to_numpy(), [0.05, 0.5])
    low, high = total(left, wrong, [result["break_even_usd"]])[:, 0]
    assert low == pytest.approx(high)
    assert result["low"] <= result["break_even_usd"] <= result["high"]


def test_walk_forward_never_uses_labels_that_are_not_known_yet(frame):
    before = walk_forward(frame, delay=24)
    day = max(before)
    first = frame.loc[frame["day"] == day, "step"].min()
    changed = frame.copy()
    recent = changed["step"] >= first - 24
    changed.loc[recent, "y"] = 1 - changed.loc[recent, "y"]
    assert walk_forward(changed, delay=24)[day] == before[day]


def test_cost_parts_add_up_to_the_policy_cost(frame):
    y, score, amount = (frame[c].to_numpy() for c in ("y", "score", "amount"))
    row = cost_parts(y, score, amount, 0.01, [0.2]).iloc[0]
    config = replace(COST_CONFIG, false_decline_friction_cost_usd=150.0)
    expected = evaluate_policy(y, score, amount, 0.01, 0.2, config, 0.9)["total_cost_usd"]
    cost = row["approved_fraud_usd"] + 0.1 * row["reviewed_fraud_usd"] + row["review_usd"] + 150 * row["wrong_blocks"]
    assert cost == pytest.approx(expected, abs=0.02)


def test_deployed_threshold_is_close_to_the_cheapest_shown_on_validation():
    report = json.loads(Path("reports/threshold_exchange_v3.json").read_text(encoding="utf-8"))
    rows = {r["threshold"]: r for r in report["costs"]["periods"]["val"]}
    used = rows[report["thresholds"]["deployed"]]
    for key in ("average_cost_usd", "worst_regret_usd"):
        assert used[key] <= 1.02 * min(r[key] for r in rows.values())


def test_no_threshold_has_a_negative_regret(frame):
    rows = cost_by_threshold(frame["y"].to_numpy(), frame["score"].to_numpy(), frame["amount"].to_numpy(), 0.2, [0.3, 0.5])
    assert [r["threshold"] for r in rows] == [0.3, 0.5]
    assert all(r["worst_regret_usd"] >= 0 for r in rows)
