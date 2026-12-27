"""Tests for the EDA hypothesis tests (task 21)."""

import numpy as np
import pandas as pd
import pytest

from src.eda.hypothesis_tests import chi2_rate_test, mann_whitney_test, run_hypothesis_tests


def test_chi2_matches_hand_computed_table():
    # group A: 10 fraud / 1000, group B: 40 fraud / 1000
    df = pd.DataFrame({
        "g": ["A"] * 1000 + ["B"] * 1000,
        "isFraud": [1] * 10 + [0] * 990 + [1] * 40 + [0] * 960,
    })
    r = chi2_rate_test(df, "g")
    assert r["n"] == 2000
    assert r["groups"]["B"]["fraud_rate_pct"] == 4.0
    assert r["risk_ratio"] == 4.0
    # chi2 without continuity correction for this table
    assert r["chi2"] == pytest.approx(18.46, abs=0.01)
    assert r["reject_h0"]


def test_mann_whitney_sign_is_positive_when_fraud_is_larger():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "amount": np.r_[rng.normal(100, 10, 200), rng.normal(50, 10, 2000)],
        "isFraud": [1] * 200 + [0] * 2000,
    })
    r = mann_whitney_test(df, "amount")
    assert r["rank_biserial_r"] > 0.9
    assert r["median_ratio"] > 1.5


def test_run_hypothesis_tests_has_three_tests_with_h0_and_effect_size():
    rng = np.random.default_rng(1)
    n = 5000
    df = pd.DataFrame({
        "step": rng.integers(1, 744, n),
        "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], n),
        "amount": rng.lognormal(10, 1, n),
        "isFraud": rng.binomial(1, 0.05, n),
    })
    out = run_hypothesis_tests(df)
    assert [t["id"] for t in out["tests"]] == ["H-a", "H-b", "H-c"]
    for t in out["tests"]:
        assert t["H0"] and t["H1"] and t["effect_size"] and t["conclusion"]
        assert "p_value" in t["result"]
