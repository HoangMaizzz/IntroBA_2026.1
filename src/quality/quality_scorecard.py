"""Data quality scorecard (7 dimensions) on the raw PaySim CSV and the enriched parquet.

Run: python -m src.quality.quality_scorecard
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_QUALITY_PATH, DATA_QUALITY_REPORT_PATH, DATA_VERSION,
    ENRICHED_DATA_PATH, RAW_DATA_PATH,
)

TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"}
CHANNELS = {"mobile_app", "web", "mobile_web"}
BAL_TOL = 1.0


def _rec(dimension, metric, value, threshold, mode="max", on_fail="Fail", note=""):
    ok = value <= threshold if mode == "max" else value >= threshold
    return {
        "dimension": dimension, "metric": metric, "value": value,
        "threshold": f"{'<=' if mode == 'max' else '>='} {threshold}",
        "verdict": "Pass" if ok else on_fail, "note": note,
    }


def _na(dimension, note):
    return {"dimension": dimension, "metric": "-", "value": None,
            "threshold": "-", "verdict": "N/A", "note": note}


def paysim_checks(df: pd.DataFrame, label: str):
    fixed = "Fail (fixed in cleaning)" if label == "enriched" else "Fail"
    recs, det = [], {}

    nonnull = df.notna().mean()
    det["nonnull_pct"] = (nonnull * 100).round(4).to_dict()
    recs.append(_rec("Completeness", "min non-null share over all columns",
                     round(float(nonnull.min()), 6), 0.99, "min", on_fail=fixed,
                     note=f"worst column: {nonnull.idxmin()}"))

    dups = int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
    recs.append(_rec("Uniqueness", "exact duplicate rows", dups, 0, on_fail=fixed,
                     note="dropped in clean.py step C00" if label == "enriched" else ""))

    recs.append(_rec("Validity", "amount < 0", int((df["amount"] < 0).sum()), 0))
    recs.append(_rec("Validity", "type outside the 5 PaySim types", int((~df["type"].isin(TYPES)).sum()), 0))
    recs.append(_rec("Validity", "step outside 1-743", int((~df["step"].between(1, 743)).sum()), 0))
    recs.append(_rec("Validity", "isFraud not in {0,1}", int((~df["isFraud"].isin([0, 1])).sum()), 0))

    # Consistency: type-aware balance identities
    amt, ob, nb = df["amount"], df["oldbalanceOrg"], df["newbalanceOrig"]
    od, nd = df["oldbalanceDest"], df["newbalanceDest"]
    is_in = df["type"] == "CASH_IN"
    is_m = df["nameDest"].str.startswith("M")

    # sender: CASH_IN adds to the balance, every other type subtracts
    orig_bad = ((ob + amt - nb).abs() > BAL_TOL).where(is_in, (ob - amt - nb).abs() > BAL_TOL)
    # receiver: only non-merchant destinations in TRANSFER / CASH_OUT / DEBIT
    dest_scope = ~is_m & df["type"].isin(["TRANSFER", "CASH_OUT", "DEBIT"])
    dest_bad = (od + amt - nd).abs() > BAL_TOL

    orig = float(orig_bad.mean())
    dest = float(dest_bad[dest_scope].mean())
    det["orig_balance_mismatch_pct"] = round(100 * orig, 4)
    det["dest_balance_mismatch_pct"] = round(100 * dest, 4)
    det["orig_mismatch_by_type_pct"] = (100 * orig_bad.groupby(df["type"]).mean()).round(4).to_dict()
    det["dest_mismatch_by_type_pct"] = (
        100 * dest_bad[~is_m].groupby(df.loc[~is_m, "type"]).mean()).round(4).to_dict()

    note = "type-aware identity; see details by type. newbalance columns are dropped from the model (C07)"
    recs.append(_rec("Consistency", "sender balance mismatch share (type-aware)", round(orig, 6), 0.01,
                     on_fail="Fail (accepted)", note=note))
    recs.append(_rec("Consistency", "receiver balance mismatch share (TRANSFER/CASH_OUT/DEBIT, non-merchant)",
                     round(dest, 6), 0.01, on_fail="Fail (accepted)", note=note))

    # Informational: payer balance is zero but money moves (PaySim shortcut, relevant to leakage checklist)
    zero = (ob == 0) & (amt > 0)
    det["zero_oldbalance_org_share"] = round(float(zero.mean()), 6)
    det["zero_oldbalance_org_by_type_pct"] = (100 * zero.groupby(df["type"]).mean()).round(4).to_dict()
    det["fraud_rate_if_zero_oldbalance_org"] = round(float(df.loc[zero, "isFraud"].mean()), 6)
    det["fraud_rate_if_nonzero_oldbalance_org"] = round(float(df.loc[~zero, "isFraud"].mean()), 6)
    det["orig_mismatch_nonzero_oldbalance_by_type_pct"] = (
        100 * orig_bad[~zero].groupby(df.loc[~zero, "type"]).mean()).round(4).to_dict()
    cin_dest = is_in & ~is_m
    det["dest_cash_in_reversed_identity_mismatch_pct"] = round(
        100 * float((((od - amt - nd).abs() > BAL_TOL)[cin_dest]).mean()), 4)
    recs.append({"dimension": "Consistency", "metric": "share of rows with oldbalanceOrg = 0 and amount > 0",
                 "value": det["zero_oldbalance_org_share"], "threshold": "-", "verdict": "Info",
                 "note": "fraud rate in this group vs the rest is in details"})

    det["merchant_dest_by_type"] = df.loc[is_m, "type"].value_counts().to_dict()
    nonzero_merchant_balance = od.ne(0) | nd.ne(0)
    recs.append(_rec("Integrity", "merchant (M...) destination with a nonzero balance",
                     int((is_m & nonzero_merchant_balance).sum()), 0))
    recs.append(_rec("Integrity", "merchant destination outside PAYMENT",
                     int((is_m & (df["type"] != "PAYMENT")).sum()), 0))
    return recs, det


def enriched_checks(df: pd.DataFrame):
    recs, det = [], {}
    for col in ("ip_country", "browser_family", "ip_to_billing_distance_km"):
        if col in df.columns:
            share = float(df[col].isna().mean())
            det[f"{col}_missing_pct"] = round(100 * share, 4)
            recs.append(_rec("Completeness", f"{col} missing share", round(share, 6), 0.01,
                             on_fail="Fail (fixed in cleaning)",
                             note="imputed + missing flag in clean.py"))
    if "account_age_days" in df.columns:
        recs.append(_rec("Validity", "account_age_days < 0 (sentinel)",
                         int((df["account_age_days"] < 0).sum()), 0,
                         on_fail="Fail (fixed in cleaning)", note="C05"))
    if "ip_to_billing_distance_km" in df.columns:
        recs.append(_rec("Validity", "ip_to_billing_distance_km < 0 (sentinel)",
                         int((df["ip_to_billing_distance_km"] < 0).sum()), 0,
                         on_fail="Fail (fixed in cleaning)", note="C06"))
    if "channel" in df.columns:
        recs.append(_rec("Validity", "channel outside 3 canonical values",
                         int((~df["channel"].isin(CHANNELS)).sum()), 0,
                         on_fail="Fail (fixed in cleaning)", note="C01"))
    return recs, det


def _table(recs):
    lines = ["| Dimension | Metric | Value | Threshold | Verdict | Note |", "| --- | --- | ---: | --- | --- | --- |"]
    for r in recs:
        v = "-" if r["value"] is None else (f"{r['value']:,}" if isinstance(r["value"], int) else r["value"])
        lines.append(f"| {r['dimension']} | {r['metric']} | {v} | {r['threshold']} | {r['verdict']} | {r['note']} |")
    return "\n".join(lines)


def _write_report(result: dict, path: str) -> None:
    parts = [f"# Data Quality Report\n\nData version: **{result['data_version']}**, generated {result['generated_on']}.\n"]
    for label, ds in result["datasets"].items():
        parts.append(f"## Scorecard: {label} ({ds['rows']:,} rows)\n\n`{ds['path']}`\n\n{_table(ds['records'])}\n")

    raw = result["datasets"].get("raw", {}).get("details", {})
    enr = result["datasets"].get("enriched", {}).get("details", {})
    o, d = raw.get("orig_balance_mismatch_pct"), raw.get("dest_balance_mismatch_pct")
    geo, br = enr.get("ip_country_missing_pct"), enr.get("browser_family_missing_pct")

    parts.append(
        "## Accuracy and timeliness\n\n"
        "- **Accuracy: N/A.** The data is simulated, so there is no ground-truth source to compare values against.\n"
        "- **Timeliness: N/A.** Not measurable on simulated data. In production, measure the delay from "
        "transaction to feature availability and from transaction to chargeback label.\n"
    )
    if o is not None:
        pct = lambda dct: ", ".join(f"{k} {v}%" for k, v in dct.items())
        z = raw["zero_oldbalance_org_share"]
        parts.append(
            "## Decision: balance inconsistencies\n\n"
            f"Using type-aware identities, the sender balance identity fails on {o}% of all rows "
            f"(by type: {pct(raw['orig_mismatch_by_type_pct'])}). Rows with `oldbalanceOrg = 0` and "
            f"`amount > 0` are {100 * z:.1f}% of rows and cannot satisfy it for outgoing types. Among rows with a nonzero old "
            f"balance the mismatch is still: {pct(raw['orig_mismatch_nonzero_oldbalance_by_type_pct'])}.\n\n"
            f"The receiver identity fails on {d}% of non-merchant TRANSFER/CASH_OUT/DEBIT rows "
            f"(by type: {pct({k: v for k, v in raw['dest_mismatch_by_type_pct'].items() if k != 'CASH_IN'})}). "
            f"CASH_IN receivers fail it on {raw['dest_mismatch_by_type_pct']['CASH_IN']}%. A reversed identity "
            f"(`old - amount = new`) fits most of them, since it fails on only "
            f"{raw['dest_cash_in_reversed_identity_mismatch_pct']}%, but not all, and the cause of the rest is "
            f"not established.\n\n"
        )
    parts.append(
        "## Missingness mechanism\n\n"
        f"- GeoIP timeout ({geo}% missing in `ip_country`): a lookup timeout, more common in the app. "
        "Missing at random given the channel (MAR). Imputed, with the `is_missing_geoip` flag.\n"
        f"- Blocked browser ({br}% missing in `browser_family`): happens only outside the app, at the same "
        "rate for fraud and legitimate payments (MAR). In real data it could depend on fraud, because attackers may hide "
        "the user agent, so the flag `is_missing_browser` is kept.\n"
        if geo is not None else ""
    )
    parts.append("See `reports/audit_log.csv` for every cleaning step with before/after counts, "
                 "and `docs/cleaning_report.md` for the cleaning summary.\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def run_scorecard(raw_path=RAW_DATA_PATH, enriched_path=ENRICHED_DATA_PATH,
                  out_json=DATA_QUALITY_PATH, out_md=DATA_QUALITY_REPORT_PATH) -> dict:
    now = datetime.now(timezone.utc)
    result = {
        "data_version": DATA_VERSION,
        "created_at": now.isoformat(timespec="seconds"),
        "generated_on": now.date().isoformat(),
        "datasets": {},
    }
    for label, path in (("raw", raw_path), ("enriched", enriched_path)):
        if not Path(path).is_file():
            print(f"[quality] {label}: {path} not found, skipping")
            continue
        print(f"[quality] Scoring {label}: {path}")
        df = pd.read_csv(path) if label == "raw" else pd.read_parquet(path)
        recs, det = paysim_checks(df, label)
        if label == "enriched":
            r2, d2 = enriched_checks(df)
            recs += r2
            det.update(d2)
        recs.append(_na("Accuracy", "simulated data, no ground-truth source"))
        recs.append(_na("Timeliness", "simulated data, not measurable; measure feature and label delay in production"))
        result["datasets"][label] = {"path": str(path), "rows": int(len(df)), "records": recs, "details": det}
        del df
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(
        json.dumps(result, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")
    _write_report(result, out_md)
    print(f"[quality] Wrote {out_json} and {out_md}")
    return result


if __name__ == "__main__":
    run_scorecard()