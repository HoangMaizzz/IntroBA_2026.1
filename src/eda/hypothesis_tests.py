"""Task 21 / B12: formal hypothesis tests for the EDA (course chapter 8).

Three hypotheses, fixed before looking at p-values, alpha = 0.05, raw PaySim columns only:

  H-a  Within TRANSFER + CASH_OUT, the fraud rate does not depend on transaction type.
  H-b  Fraud and legitimate transactions have the same amount distribution.
  H-c  The fraud rate is the same before and after step 400.

Synthetic columns are not tested: their differences between fraud and legit were put
there by the data generator, so a test would only confirm the generator's settings.

With 6.36 million rows almost any difference gives p < 0.05, so every test also
reports an effect size (Cramer's V, rank-biserial r, risk ratio) and the decision is
based on the effect size and on cost, not on the p-value.

Run:  python -m src.eda.hypothesis_tests
Out:  reports/eda_tests.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.eda.raw_paysim import REPORTS_DIR, load_raw, report_metadata

ALPHA = 0.05
EDA_TESTS_PATH = f"{REPORTS_DIR}/eda_tests.json"
REGIME_SPLIT_STEP = 400  # boundary found in EDA stage 7


def chi2_rate_test(df: pd.DataFrame, col: str, target: str = "isFraud", alpha: float = ALPHA) -> Dict[str, Any]:
    """Pearson chi-square test of independence between a category and the fraud label."""
    sub = df[[col, target]].dropna()
    tab = pd.crosstab(sub[col].astype(str), sub[target])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        raise ValueError(f"Need at least 2 groups and both classes for a chi-square test on '{col}'.")
    chi2, p, dof, expected = stats.chi2_contingency(tab, correction=False)
    n = int(tab.values.sum())
    cramers_v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))

    groups: Dict[str, Dict[str, Any]] = {}
    for g, row in tab.iterrows():
        cnt, fr = int(row.sum()), int(row.get(1, 0))
        groups[str(g)] = {"count": cnt, "fraud_count": fr, "fraud_rate_pct": round(100 * fr / cnt, 4)}
    rates = [v["fraud_rate_pct"] for v in groups.values()]
    risk_ratio = round(max(rates) / min(rates), 2) if len(rates) == 2 and min(rates) > 0 else None

    return {
        "n": n,
        "chi2": round(float(chi2), 2),
        "dof": int(dof),
        "p_value": float(p),
        "min_expected_count": round(float(expected.min()), 1),
        "cramers_v": round(cramers_v, 4),
        "risk_ratio": risk_ratio,
        "reject_h0": bool(p < alpha),
        "groups": groups,
    }


def mann_whitney_test(df: pd.DataFrame, col: str, target: str = "isFraud", alpha: float = ALPHA) -> Dict[str, Any]:
    """Two-sided Mann-Whitney U test with rank-biserial r (positive = fraud values larger)."""
    a = df.loc[df[target] == 1, col].dropna().to_numpy(np.float64)
    b = df.loc[df[target] == 0, col].dropna().to_numpy(np.float64)
    if len(a) == 0 or len(b) == 0:
        raise ValueError(f"Both classes must be present for a Mann-Whitney test on '{col}'.")
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    prob_superiority = float(u / (len(a) * len(b)))  # P(fraud value > legit value), ties count half
    return {
        "n_fraud": int(len(a)),
        "n_legit": int(len(b)),
        "U": float(u),
        "p_value": float(p),
        "prob_fraud_gt_legit": round(prob_superiority, 4),
        "rank_biserial_r": round(2 * prob_superiority - 1, 4),
        "median_fraud": round(float(np.median(a)), 2),
        "median_legit": round(float(np.median(b)), 2),
        "median_ratio": round(float(np.median(a) / np.median(b)), 2) if np.median(b) > 0 else None,
        "reject_h0": bool(p < alpha),
    }


def _effect_label_v(v: float) -> str:
    # Cohen's conventions for Cramer's V with dof = 1
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


def _effect_label_r(r: float) -> str:
    r = abs(r)
    return "negligible" if r < 0.1 else "small" if r < 0.3 else "medium" if r < 0.5 else "large"


def _verdict(res: Dict[str, Any]) -> str:
    return "Reject H0 at alpha = 0.05." if res["reject_h0"] else "Do not reject H0 at alpha = 0.05."


def run_hypothesis_tests(df: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, Any]:
    rails = df.loc[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    h_a = chi2_rate_test(rails, "type", alpha=alpha)
    h_b = mann_whitney_test(df, "amount", alpha=alpha)
    h_b_rails = mann_whitney_test(rails, "amount", alpha=alpha)
    regime = pd.DataFrame({
        "regime": np.where(df["step"] > REGIME_SPLIT_STEP, f"after_step_{REGIME_SPLIT_STEP}", f"up_to_step_{REGIME_SPLIT_STEP}"),
        "isFraud": df["isFraud"].to_numpy(),
    })
    h_c = chi2_rate_test(regime, "regime", alpha=alpha)

    g_a, g_c = h_a["groups"], h_c["groups"]
    pre, post = g_c[f"up_to_step_{REGIME_SPLIT_STEP}"], g_c[f"after_step_{REGIME_SPLIT_STEP}"]

    tests: List[Dict[str, Any]] = [
        {
            "id": "H-a",
            "question": "Q1 (KPI node D1)",
            "scope": f"TRANSFER + CASH_OUT only (n = {h_a['n']:,}); the other 3 types have no fraud at all",
            "H0": "Within TRANSFER and CASH_OUT, the fraud rate does not depend on the transaction type.",
            "H1": "The fraud rate differs between TRANSFER and CASH_OUT.",
            "test": "Pearson chi-square test of independence (2 x 2, dof = 1)",
            "result": h_a,
            "effect_size": f"Cramer's V = {h_a['cramers_v']} ({_effect_label_v(h_a['cramers_v'])}); risk ratio = {h_a['risk_ratio']}x",
            "conclusion": (
                f"{_verdict(h_a)} TRANSFER has a fraud rate of {g_a['TRANSFER']['fraud_rate_pct']}% against "
                f"{g_a['CASH_OUT']['fraud_rate_pct']}% for CASH_OUT, {h_a['risk_ratio']} times higher. Cramer's V is "
                f"{_effect_label_v(h_a['cramers_v'])} because fraud is rare in both groups, but the risk ratio is what matters "
                "for the review queue: a TRANSFER is several times more likely to be fraud, so it deserves more review capacity "
                "per transaction."
            ),
        },
        {
            "id": "H-b",
            "question": "Q1 (KPI node D1)",
            "scope": f"All transactions (fraud n = {h_b['n_fraud']:,}, legit n = {h_b['n_legit']:,})",
            "H0": "Fraud and legitimate transactions have the same distribution of amount.",
            "H1": "The amount distributions differ (two-sided).",
            "test": "Mann-Whitney U test, two-sided (amount is heavily skewed, so no t-test)",
            "result": h_b,
            "result_within_transfer_cash_out": h_b_rails,
            "effect_size": (
                f"rank-biserial r = {h_b['rank_biserial_r']:+} ({_effect_label_r(h_b['rank_biserial_r'])}); "
                f"P(fraud amount > legit amount) = {h_b['prob_fraud_gt_legit']}"
            ),
            "conclusion": (
                f"{_verdict(h_b)} The median fraud is {h_b['median_fraud']:,.0f} against {h_b['median_legit']:,.0f} for legit "
                f"({h_b['median_ratio']}x). A random fraud is larger than a random legit transaction "
                f"{100 * h_b['prob_fraud_gt_legit']:.0f}% of the time. Inside TRANSFER + CASH_OUT the effect is "
                f"r = {h_b_rails['rank_biserial_r']:+} ({_effect_label_r(h_b_rails['rank_biserial_r'])}), so part of the "
                "difference comes from fraud only happening in the high-value types. Because each missed fraud costs its amount, "
                "thresholds are chosen by cost in USD and each review case shows its expected loss (probability x amount). The order of the queue is a separate choice, tested in docs/ops_capacity.md."
            ),
        },
        {
            "id": "H-c",
            "question": "Q2 (KPI nodes D1, L1)",
            "scope": f"All transactions (n = {h_c['n']:,}), step <= {REGIME_SPLIT_STEP} against step > {REGIME_SPLIT_STEP}",
            "H0": f"The fraud rate is the same before and after step {REGIME_SPLIT_STEP}.",
            "H1": f"The fraud rate differs before and after step {REGIME_SPLIT_STEP}.",
            "test": "Pearson chi-square test of independence (2 x 2, dof = 1)",
            "result": h_c,
            "effect_size": f"Cramer's V = {h_c['cramers_v']} ({_effect_label_v(h_c['cramers_v'])}); risk ratio = {h_c['risk_ratio']}x",
            "conclusion": (
                f"{_verdict(h_c)} The fraud rate goes from {pre['fraud_rate_pct']}% to {post['fraud_rate_pct']}% "
                f"({h_c['risk_ratio']}x). Hourly counts show why: legitimate traffic falls while fraud keeps its pace "
                "(EDA stage 7). A random train/test split would mix the two periods, so the data is split by time and "
                "steps after 400 are kept as an out-of-time stream for monitoring. A model whose review queue is sized for "
                "the first period will be under pressure in the second."
            ),
        },
    ]

    return {
        "data": "raw PaySim CSV (independent of the synthetic data version)",
        "n_rows": int(len(df)),
        "alpha": alpha,
        "alpha_set_before_testing": True,
        "large_sample_note": (
            f"With n = {len(df):,}, even a tiny difference gives p < 0.05, so all three p-values are effectively 0. "
            "The p-value only tells us the difference is not chance; the effect size and the cost tell us whether it "
            "matters. Decisions in this project are based on the effect size and on the KPI tree, not on p-values."
        ),
        "synthetic_columns_note": (
            "Synthetic columns are not tested. Their differences between fraud and legit were set by the data generator, "
            "so a significant result would only confirm the generator's parameters."
        ),
        "tests": tests,
    }


def main() -> None:
    df = load_raw(columns=("step", "type", "amount", "isFraud"))
    out = {**report_metadata(), **run_hypothesis_tests(df)}
    Path(EDA_TESTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(EDA_TESTS_PATH).write_text(json.dumps(out, indent=2))
    for t in out["tests"]:
        print(f"{t['id']}: p = {t['result']['p_value']:.2e} | {t['effect_size']}")
    print(f"Wrote {EDA_TESTS_PATH}")


if __name__ == "__main__":
    main()
