import numpy as np
import pandas as pd
import pytest

from src.models.threshold_exchange import GRID, break_even, curves, robust_threshold, total, walk_forward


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
