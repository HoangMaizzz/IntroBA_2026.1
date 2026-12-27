import json

import numpy as np
import pandas as pd

from src.data.clean import clean_and_split


def _make_df(n=600, seed=0):
    rng = np.random.default_rng(seed)
    step = rng.integers(1, 744, n)
    step[:4] = [10, 300, 360, 500]  # every split gets rows
    df = pd.DataFrame({
        "step": step, "type": "TRANSFER",
        "amount": rng.uniform(1, 1e5, n), "isFraud": (rng.random(n) < 0.1).astype(int),
        "isFlaggedFraud": 0, "newbalanceOrig": 0.0, "newbalanceDest": 0.0,
        "account_age_days": rng.uniform(0, 1000, n),
        "ip_to_billing_distance_km": rng.uniform(0, 5000, n),
        "ip_country": rng.choice(["US", "VN", None], n),
        "browser_family": rng.choice(["chrome", "safari", None], n),
        "channel": rng.choice([" Web ", "MOBILE_APP", "mobile_web"], n),
    })
    df.loc[::7, "account_age_days"] = -1.0
    df.loc[::11, "ip_to_billing_distance_km"] = np.nan
    return df


def _run(df, tmp_path, tag):
    src = tmp_path / f"{tag}.parquet"
    df.to_parquet(src, index=False)
    out = tmp_path / tag
    summary = clean_and_split(
        parquet_path=str(src), processed_dir=str(out / "proc"), artifacts_dir=str(out / "art"),
        summary_path=str(out / "s.json"), report_path=str(out / "r.md"),
        figures_dir=str(out / "fig"), audit_log_path=str(out / "audit.csv"))
    imp = json.loads((out / "art" / "cleaning_imputers.json").read_text())
    return summary, imp, out


def test_medians_use_train_only(tmp_path):
    df = _make_df()
    df2 = df.copy()
    m = df2["step"] > 280
    df2.loc[m, "account_age_days"] = 9999.0
    df2.loc[m, "ip_to_billing_distance_km"] = 9999.0
    _, imp1, _ = _run(df, tmp_path, "a")
    _, imp2, _ = _run(df2, tmp_path, "b")
    assert imp1["numeric_medians_fit_on_train"] == imp2["numeric_medians_fit_on_train"]


def test_train_change_moves_median(tmp_path):
    df = _make_df()
    df2 = df.copy()
    df2.loc[df2["step"] <= 280, "account_age_days"] = 5000.0
    _, imp1, _ = _run(df, tmp_path, "a")
    _, imp2, _ = _run(df2, tmp_path, "b")
    assert imp1["numeric_medians_fit_on_train"] != imp2["numeric_medians_fit_on_train"]


def test_duplicates_dropped_and_logged(tmp_path):
    df = _make_df()
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    summary, _, out = _run(dup, tmp_path, "c")
    audit = pd.read_csv(out / "audit.csv")
    c00 = audit[audit["step_id"] == "C00"].iloc[0]
    assert c00["rows_affected"] == 1
    assert c00["rows_before"] - c00["rows_after"] == 1
    assert summary["after_audit"]["rows"] == len(df)
    assert summary["after_audit"]["exact_duplicates"] == 0
    assert len(audit.columns) == 15