import numpy as np
import pandas as pd

from src.models.ablation import BALANCE, PAYSIM, feature_sets, recall_at_depth, repeat_case, run_case, undersample


def test_ablation_groups_are_nested():
    spec = {"all_candidate_numeric_cols": [col for col in PAYSIM if col != "type"] + ["test_signal"],
            "categorical_cols": ["type"]}
    cases = feature_sets(spec)
    assert set(cases["A_paysim_only"]) | set(cases["B_synthetic_only"]) == set(cases["C_full"])
    assert set(cases["A_paysim_only"]).isdisjoint(cases["B_synthetic_only"])
    assert set(cases["C_full"]) - set(cases["D_full_no_balance"]) == BALANCE
    assert set(cases["A_paysim_only"]) - set(cases["E_paysim_no_balance"]) == BALANCE


def test_recall_can_change_faster_by_count_than_by_value():
    y = np.array([1, 0, 1, 0])
    amounts = np.array([10, 20, 90, 40])
    score = np.array([0.8, 0.7, 0.6, 0.5])
    assert recall_at_depth(y, amounts, score, 0.25) == (0.5, 0.1)


def test_case_trains_and_evaluates_three_independent_splits():
    rng = np.random.default_rng(42)
    frames = {}
    for split in ("train", "val", "test"):
        y = rng.binomial(1, 0.08, 800)
        frames[split] = pd.DataFrame({"isFraud": y, "amount": rng.uniform(1, 1000, size=len(y)),
                                     "signal": rng.normal(y, 0.2), "step": np.linspace(1, 280, len(y))})
    result, _ = run_case(["signal"], frames, {"n_estimators": 12, "verbosity": -1, "n_jobs": 1})
    assert result["test_ap"] > result["fraud_rate"]
    assert 0 < result["value_recall_at_5pct"] <= 1
    assert result["tau_review"] <= result["tau_block"]


def test_undersample_keeps_every_fraud_and_repeats_with_its_seed():
    y = np.r_[np.ones(5, int), np.zeros(1000, int)]
    rows = undersample(y, seed=1)
    assert y[rows].sum() == 5 and len(rows) == 105
    assert np.array_equal(rows, undersample(y, seed=1))
    assert not np.array_equal(rows, undersample(y, seed=2))


def test_repeat_case_reports_the_spread_over_draws():
    rng = np.random.default_rng(7)
    frames = {}
    for split in ("train", "val", "test"):
        y = rng.binomial(1, 0.05, 1500)
        frames[split] = pd.DataFrame({"isFraud": y, "amount": rng.uniform(1, 1000, len(y)), "signal": rng.normal(y, 0.4),
                                      "step": np.linspace(1, 280, len(y))})
    summary, _ = repeat_case(["signal"], frames, {"n_estimators": 10, "verbosity": -1, "n_jobs": 1}, seeds=(1, 2, 3))
    assert len(summary["test_ap_by_seed"]) == 3
    assert abs(np.mean(summary["test_ap_by_seed"]) - summary["test_ap"]) < 1e-12
    assert summary["test_ap_sd"] >= 0
