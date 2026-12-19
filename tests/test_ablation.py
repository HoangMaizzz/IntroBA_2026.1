import numpy as np
import pandas as pd

from src.models.ablation import BALANCE, PAYSIM, feature_sets, recall_at_depth, run_case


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
                                     "signal": rng.normal(y, 0.2)})
    result, _ = run_case(["signal"], frames, {"n_estimators": 12, "verbosity": -1, "n_jobs": 1})
    assert result["test_ap"] > result["fraud_rate"]
    assert 0 < result["value_recall_at_5pct"] <= 1
    assert result["tau_review"] <= result["tau_block"]
