import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.models.imbalance_matrix import BootstrapAP, FOCAL_ALPHA, FOCAL_GAMMA, focal_grad_hess, paired_intervals, resample, sigmoid

SPEC = {"numeric_cols": ["a", "b"], "categorical_cols": ["c"], "categorical_vocabs": {"c": {"x": 0, "y": 1}}}


def test_focal_gradient_matches_the_loss_used_by_the_network():
    torch = pytest.importorskip("torch")
    from src.models.tabular_resnet import BinaryFocalLoss

    z, y = np.linspace(-6, 6, 25), np.arange(25) % 2
    t = torch.tensor(z, requires_grad=True)
    (BinaryFocalLoss(FOCAL_ALPHA, FOCAL_GAMMA)(t, torch.tensor(y, dtype=torch.float64)) * len(z)).backward()
    grad, hess = focal_grad_hess(z, y)
    assert grad == pytest.approx(t.grad.numpy(), abs=1e-6)
    assert (hess > 0).all()


def test_fast_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y, score, w = (rng.random(3000) < .05).astype(int), rng.integers(0, 40, 3000) / 40, rng.poisson(1, 3000).astype(float)
    assert BootstrapAP(y, score)(w) == pytest.approx(average_precision_score(y, score, sample_weight=w))


def test_paired_interval_is_zero_for_equal_scores():
    rng = np.random.default_rng(1)
    y, s = (rng.random(2000) < .05).astype(int), rng.random(2000)
    out = paired_intervals(y, {"unweighted": s, "same": s, "better": s + y}, "unweighted", 20, 0)
    assert out["same"] == {"difference": 0, "low": 0, "high": 0}
    assert out["better"]["low"] > 0


def test_resampling_ratios_and_valid_category_codes():
    rng = np.random.default_rng(2)
    n, y = 50_000, np.zeros(50_000, dtype=np.int8)
    y[:100] = 1
    X = pd.DataFrame({"a": rng.random(n), "b": rng.random(n), "c": rng.integers(0, 3, n).astype(np.int32)})
    _, yu = resample(X, y, "undersampling", SPEC, 0)
    Xs, ys = resample(X, y, "smote_hybrid", SPEC, 0)
    assert (yu == 0).sum() == 2000 and yu.sum() == 100
    assert (ys == 0).sum() == 4000 and ys.sum() == 400
    assert set(Xs["c"]) <= {0, 1, 2}
    assert resample(X, y, "unweighted", SPEC, 0)[0] is X


def test_sigmoid_is_stable():
    assert sigmoid(np.array([-1e9, 0, 1e9])).tolist() == pytest.approx([0, .5, 1])


def test_replacement_rule_needs_a_clear_gain_at_both_catch_rates():
    from src.models.matrix_candidates import replaces_current

    def candidate(costs, highs=(-1, -1), limits=True):
        rates = ("catch_100pct", "catch_90pct")
        return {"summary": {"val": {r: {"total_cost_usd": {"median": c}} for r, c in zip(rates, costs)}},
                "runs": [{"val": {r: {"guardrails_pass": limits} for r in rates}}],
                "cost_difference_vs_current": {f"val_{r}": {"high": h} for r, h in zip(rates, highs)}}

    current = candidate((100, 200))
    assert replaces_current(candidate((90, 190)), current)["replace"]
    assert not replaces_current(candidate((90, 210)), current)["replace"]
    assert not replaces_current(candidate((90, 190), highs=(-1, 5)), current)["replace"]
    assert not replaces_current(candidate((90, 190), limits=False), current)["replace"]
