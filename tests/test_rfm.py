"""Tests for the recipient RFM analysis (task 19)."""

import pandas as pd

from src.eda.run_rfm import compute_rfm_table, realtime_rule_check


def _toy_rfm_frame():
    return pd.DataFrame({
        "nameDest": ["C1", "C1", "C2", "C3", "M1", "M1", "C4", "C5", "C6", "C7"],
        "step": [1, 5, 2, 3, 1, 2, 4, 4, 5, 5],
        "amount": [10, 20, 500, 30, 5, 5, 40, 50, 60, 70],
        "isFraud": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    })


def test_rfm_excludes_merchants_from_scores():
    rfm = compute_rfm_table(_toy_rfm_frame())
    merch = rfm[rfm["is_merchant"]]
    assert len(merch) == 1 and merch["F_score"].isna().all()
    assert merch["segment"].iloc[0] == "Merchant (M*)"
    cust = rfm[~rfm["is_merchant"]]
    assert cust["F_score"].notna().all()
    assert set(cust["M_score"].dropna().astype(int)) <= {1, 2, 3, 4, 5}
    c1 = rfm.set_index("nameDest").loc["C1"]
    assert c1["F"] == 2 and c1["M"] == 30 and c1["R"] == 1  # ref step = 6, last step = 5


def test_realtime_rule_only_uses_earlier_rows():
    df = pd.DataFrame({
        "nameDest": ["C1", "C2", "C1", "C3", "C2"],
        "step": [1, 1, 3, 3, 4],
        "amount": [100, 100, 900, 900, 50],
        "isFraud": [0, 0, 1, 1, 0],
    })
    r = realtime_rule_check(df, m_cutoff=500, start_step=3, end_step=4)
    rules = {x["rule"].split(" AND")[0] if "AND" in x["rule"] else x["rule"]: x for x in r["rules"]}
    # in steps 3-4 only C3 is new; C1 and C2 were seen at step 1
    assert rules["new recipient"]["flagged_tx"] == 1
    combo = r["rules"][2]
    assert combo["flagged_tx"] == 1 and combo["fraud_caught"] == 1
    assert combo["fraud_count_recall_pct"] == 50.0
