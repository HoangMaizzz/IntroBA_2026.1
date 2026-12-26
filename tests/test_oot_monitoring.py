import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.models.benchmark_replay import weighted_ap
from src.monitoring.run_oot_monitoring import (
    _level, _performance_replay, _rolling_performance, _window_flags, adjusted_ap, adjusted_ap_upper,
    fit_traffic_line, trailing_volume,
)

PREVALENCE = 0.01


def scores(n, rate, seed, shift=3.0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, rate, n)
    return y, 1 / (1 + np.exp(-(rng.normal(0, 1, n) + shift * y - 4)))


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(2)
    y, p, w = rng.binomial(1, 0.3, 500), rng.integers(0, 40, 500) / 40, rng.uniform(0.1, 3, 500)
    order = np.argsort(-p, kind="stable")
    last = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)
    assert weighted_ap(y[order], last, w[order]) == pytest.approx(average_precision_score(y, p, sample_weight=w))


def test_adjusted_ap_is_stable_when_only_the_fraud_rate_changes():
    low, high = scores(200_000, 0.01, 1), scores(200_000, 0.10, 2)
    assert average_precision_score(*high) - average_precision_score(*low) > 0.1
    assert adjusted_ap(*high, PREVALENCE) == pytest.approx(adjusted_ap(*low, PREVALENCE), abs=0.03)
    y, p = low
    assert adjusted_ap(y, p, y.mean()) == pytest.approx(average_precision_score(y, p))
    assert adjusted_ap(np.zeros(5), np.arange(5.0), PREVALENCE) is None


def test_trailing_volume_excludes_the_current_step():
    volume = trailing_volume([1, 1, 2, 3, 3, 3], history=2)
    assert volume[1] == 0 and volume[2] == 2 and volume[3] == 3


def test_drop_is_confirmed_only_when_the_upper_bound_is_below_the_floor():
    y, p = scores(20_000, 0.02, 4)
    value, upper = adjusted_ap(y, p, PREVALENCE), adjusted_ap_upper(y, p, PREVALENCE)
    assert value < upper
    status = lambda floor: _rolling_performance(y, p, PREVALENCE, floor / 0.95)["status"]  # noqa: E731
    assert status(value - 0.01) == "ok"
    assert status((value + upper) / 2) == "watch"
    assert status(upper + 0.01) == "confirmed_drop"
    assert _rolling_performance(y[:100] * 0, p[:100], PREVALENCE, 0.9)["status"] == "too_few_labels"


def test_retraining_waits_for_labels_after_performance_breaks():
    good, bad = scores(20_000, 0.02, 6), scores(20_000, 0.02, 7, shift=0.0)
    y = np.concatenate([good[0], good[0], bad[0], bad[0], bad[0]])
    p = np.concatenate([good[1], good[1], bad[1], bad[1], bad[1]])
    blocks = np.repeat(np.arange(5), 20_000)
    windows = [(int(i) * 24, blocks == i) for i in range(5)]
    replay = _performance_replay(windows, y, p, 0.1, 0.9, PREVALENCE, adjusted_ap(*good, PREVALENCE))
    # The change starts in the window at step 48. Its labels arrive at step 72.
    assert replay["retrain_decision_steps"][0] == 72


def window(**changes):
    row = {"rows": 5000, "high_drift": False, "volume_explained": False, "score_psi": 0.01, "review_rate": 0.02,
           "label_metrics": {"auto_block_fpr": 0.0}, "rolling_performance": {"status": "ok"}, "queue": {}}
    return row | changes


def test_traffic_shift_is_information_and_other_signals_escalate():
    flags = lambda row, prior=(): _window_flags(row, list(prior), 4)  # noqa: E731
    assert _level(flags(window())) == "healthy"
    assert _level(flags(window(volume_explained=True))) == "info"
    drifting = window(high_drift=True)
    assert _level(flags(drifting)) == "healthy"
    assert _level(flags(drifting, [drifting])) == "investigate"
    assert _level(flags(window(review_rate=0.2))) == "operate"
    assert _level(flags(window(rolling_performance={"status": "watch"}))) == "investigate"
    assert _level(flags(window(rolling_performance={"status": "confirmed_drop"}, volume_explained=True))) == "retrain"
    assert "score_drift" not in flags(window(rows=80, score_psi=8.0))


def test_traffic_line_recovers_the_session_share_and_skips_the_first_day():
    steps = np.repeat(np.arange(1, 61), 5)
    volume = np.arange(61) * 100.0
    counts = 0.2 + 0.001 * volume[steps]
    counts[steps <= 24] = 99.0
    intercept, slope = fit_traffic_line(steps, counts, volume)
    assert intercept == pytest.approx(0.2)
    assert slope == pytest.approx(0.001)
