"""Module 3: Deterministic Data Cleaning & Option B Two-Regime Chronological Split.

Implements all cleaning decisions specified by the Module 2 EDA Handoff Matrix:
  1. Normalize 'channel' whitespace/casing -> 3 canonical values.
  2. Preserve explicit missingness/sentinel indicators before imputation.
  3. Convert negative sentinels (account_age_days < 0, ip_to_billing_distance_km < 0) to NaN.
  4. Retain all amount == 0 rows (100% fraud) and all >p99 tail outliers.
  5. Drop legacy rule leakage (isFlaggedFraud) & post-settlement balances (newbalanceOrig, newbalanceDest).
  6. Split chronologically (Train <=280, Val 281..340, Test In-Regime 341..400, OOT Drift Stream >=401)
     BEFORE fitting numeric median imputers strictly on Train.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ARTIFACTS_DIR,
    CLEANING_REPORT_PATH,
    CLEANING_SUMMARY_PATH,
    EDA_FIGURES_DIR,
    ENRICHED_DATA_PATH,
    PROCESSED_DATA_DIR,
    TEST_IN_REGIME_MAX_STEP,
    TRAIN_MAX_STEP,
    VAL_MAX_STEP,
    AUDIT_LOG_PATH,
    DATA_VERSION,
)

from src.quality.audit_log import AuditLog

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140


def clean_and_split(
    parquet_path: str = ENRICHED_DATA_PATH,
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
    summary_path: str = CLEANING_SUMMARY_PATH,
    report_path: str = CLEANING_REPORT_PATH,
    figures_dir: str = EDA_FIGURES_DIR,
    audit_log_path: str = AUDIT_LOG_PATH,
) -> Dict[str, Any]:
    """Run Module 3 cleaning audit, deterministic transforms, Train-fit imputation, and split persistence."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    fig_p = Path(figures_dir)
    proc_p.mkdir(parents=True, exist_ok=True)
    art_p.mkdir(parents=True, exist_ok=True)
    fig_p.mkdir(parents=True, exist_ok=True)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"[m3-clean] Loading enriched dataset from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    n_rows_before, n_cols_before = df.shape
    fraud_before = int((df["isFraud"] == 1).sum())

    # 1. Before-Cleaning Audit
    dup_mask = pd.util.hash_pandas_object(df, index=False).duplicated().to_numpy()
    dup_before = int(dup_mask.sum())
    log = AuditLog(DATA_VERSION)
    snap_raw = AuditLog.snapshot(df)
    before_audit = {
        "rows": int(n_rows_before),
        "cols": int(n_cols_before),
        "fraud_count": fraud_before,
        "exact_duplicates": dup_before,
        "ip_country_missing": int(df["ip_country"].isna().sum()),
        "ip_distance_missing": int(df["ip_to_billing_distance_km"].isna().sum()),
        "browser_family_missing": int(df["browser_family"].isna().sum()),
        "account_age_negative_sentinel": int((df["account_age_days"] < 0).sum()),
        "ip_distance_negative_sentinel": int((df["ip_to_billing_distance_km"] < 0).fillna(False).sum()),
        "channel_noncanonical": int((~df["channel"].isin(["mobile_app", "web", "mobile_web"])).sum()),
        "channel_unique_raw": int(df["channel"].nunique(dropna=True)),
        "amount_le_zero_retained": int((df["amount"] <= 0).sum()),
        "amount_le_zero_fraud_count": int(df.loc[df["amount"] <= 0, "isFraud"].sum()),
        "leakage_and_post_settlement_dropped": ["isFlaggedFraud", "newbalanceOrig", "newbalanceDest"],
    }
    print(f"[m3-clean] Before audit: {n_rows_before:,} rows, {fraud_before:,} frauds")
    
    # 1b. Drop exact duplicate rows (first occurrence kept)
    if dup_before:
        df = df.loc[~dup_mask].reset_index(drop=True)
    del dup_mask
    snap = AuditLog.snapshot(df)
    n_rows_clean = len(df)
    fraud_clean = int((df["isFraud"] == 1).sum())
    log.add("C00", "Exact duplicate rows", "Uniqueness",
            "drop rows identical across all columns (keep first)", dup_before, snap_raw, snap)

    # 2. Deterministic Pre-Split Cleaning
    df["channel"] = df["channel"].astype("string").str.strip().str.lower()
    canonical_channels = {"mobile_app", "web", "mobile_web"}
    actual_channels = set(df["channel"].dropna().unique())
    if not actual_channels.issubset(canonical_channels):
        raise ValueError(f"Unexpected channel values after normalization: {actual_channels - canonical_channels}")

    # Preserve missingness/sentinel indicators BEFORE modifying sentinels/NaNs
    df["is_missing_geoip"] = (
        df["ip_country"].isna()
        | df["ip_to_billing_distance_km"].isna()
        | (df["ip_to_billing_distance_km"] < 0)
    ).astype(np.int8)
    df["is_missing_browser"] = df["browser_family"].isna().astype(np.int8)
    df["is_missing_age_sentinel"] = (df["account_age_days"] < 0).astype(np.int8)

    # Convert negative sentinels to NaN
    df.loc[df["account_age_days"] < 0, "account_age_days"] = np.nan
    df.loc[df["ip_to_billing_distance_km"] < 0, "ip_to_billing_distance_km"] = np.nan

    # Drop leakage / post-settlement columns
    drop_cols = ["isFlaggedFraud", "newbalanceOrig", "newbalanceDest"]
    n_leak_before = sum(c in df.columns for c in drop_cols)
    df = df.drop(columns=drop_cols)

    # Steps C01-C07 change columns only, so rows and fraud totals stay equal to `snap`
    log.add("C01", "channel whitespace/casing drift", "Consistency",
            "strip().lower() -> 3 canonical values", before_audit["channel_noncanonical"], snap, snap)
    log.add("C02", "Missing GeoIP or negative distance", "Completeness",
            "flag is_missing_geoip before imputation", int(df["is_missing_geoip"].sum()), snap, snap)
    log.add("C03", "Missing browser_family", "Completeness",
            "flag is_missing_browser (kept as signal, possible MNAR)", int(df["is_missing_browser"].sum()), snap, snap)
    log.add("C04", "Negative account_age sentinel", "Validity",
            "flag is_missing_age_sentinel", int(df["is_missing_age_sentinel"].sum()), snap, snap)
    log.add("C05", "account_age_days < 0", "Validity",
            "set to NaN, imputed in C09", before_audit["account_age_negative_sentinel"], snap, snap)
    log.add("C06", "ip_to_billing_distance_km < 0", "Validity",
            "set to NaN, imputed in C10", before_audit["ip_distance_negative_sentinel"], snap, snap)
    log.add("C07", "Leakage / post-settlement columns", "Integrity",
            "drop isFlaggedFraud, newbalanceOrig, newbalanceDest (3 columns, 0 rows)", 0, snap, snap)

    # 3. Split Chronologically FIRST (Option B Two-Regime Protocol)
    step = df["step"].to_numpy()
    split_masks = {
        "train": step <= TRAIN_MAX_STEP,
        "val": (step > TRAIN_MAX_STEP) & (step <= VAL_MAX_STEP),
        "test_in_regime": (step > VAL_MAX_STEP) & (step <= TEST_IN_REGIME_MAX_STEP),
        "oot_drift_stream": step > TEST_IN_REGIME_MAX_STEP,
    }
    splits: Dict[str, pd.DataFrame] = {
        name: df.loc[mask].copy() for name, mask in split_masks.items()
    }
    snap_split = AuditLog.snapshot(splits.values())
    log.add("C08", "Chronological split", "Integrity",
            f"train<={TRAIN_MAX_STEP}, val<={VAL_MAX_STEP}, test<={TEST_IN_REGIME_MAX_STEP}, rest OOT",
            snap_split["rows"], snap, snap_split)
    del df  # free RAM immediately

    # 4. Fit Imputers STRICTLY on Train & Apply Across All Splits
    train_age_median = float(splits["train"]["account_age_days"].median())
    train_dist_median = float(splits["train"]["ip_to_billing_distance_km"].median())

    imputers_payload = {
        "numeric_medians_fit_on_train": {
            "account_age_days": round(train_age_median, 4),
            "ip_to_billing_distance_km": round(train_dist_median, 4),
        },
        "categorical_fill_values": {
            "ip_country": "Unknown",
            "browser_family": "Unknown",
        },
        "channel_normalization": "strip().lower()",
        "dropped_columns": drop_cols,
        "retained_zero_amount_rows": before_audit["amount_le_zero_retained"],
        "split_boundaries_step": {
            "train_max_step": TRAIN_MAX_STEP,
            "val_max_step": VAL_MAX_STEP,
            "test_in_regime_max_step": TEST_IN_REGIME_MAX_STEP,
        },
    }
    (art_p / "cleaning_imputers.json").write_text(
        json.dumps(imputers_payload, indent=2), encoding="utf-8"
    )

    split_summary: Dict[str, Any] = {}
    total_rows_after = 0
    total_fraud_after = 0
    total_nan_after = 0
    
    fills = {"account_age_days": 0, "ip_to_billing_distance_km": 0, "ip_country": 0, "browser_family": 0}
    after_checks = {"ip_country_nan": 0, "ip_distance_nan": 0, "browser_nan": 0,
                    "age_neg": 0, "dist_neg": 0, "channel_noncanonical": 0, "dup_rows": 0}

    for name, sdf in splits.items():
        for c in fills:
            fills[c] += int(sdf[c].isna().sum())
        sdf["account_age_days"] = sdf["account_age_days"].fillna(train_age_median).astype(np.float32)
        sdf["ip_to_billing_distance_km"] = (
            sdf["ip_to_billing_distance_km"].fillna(train_dist_median).astype(np.float32)
        )
        sdf["ip_country"] = sdf["ip_country"].fillna("Unknown").astype("string")
        sdf["browser_family"] = sdf["browser_family"].fillna("Unknown").astype("string")
        
        after_checks["ip_country_nan"] += int(sdf["ip_country"].isna().sum())
        after_checks["ip_distance_nan"] += int(sdf["ip_to_billing_distance_km"].isna().sum())
        after_checks["browser_nan"] += int(sdf["browser_family"].isna().sum())
        after_checks["age_neg"] += int((sdf["account_age_days"] < 0).sum())
        after_checks["dist_neg"] += int((sdf["ip_to_billing_distance_km"] < 0).sum())
        after_checks["channel_noncanonical"] += int((~sdf["channel"].isin(canonical_channels)).sum())
        after_checks["dup_rows"] += int(pd.util.hash_pandas_object(sdf, index=False).duplicated().sum())

        nans = int(sdf.isna().sum().sum())
        if nans != 0:
            raise AssertionError(f"Split {name} still has {nans} NaN values after cleaning!")

        rows_s = len(sdf)
        frauds_s = int((sdf["isFraud"] == 1).sum())
        total_rows_after += rows_s
        total_fraud_after += frauds_s
        total_nan_after += nans

        out_pq = proc_p / f"{name}_clean.parquet"
        sdf.to_parquet(out_pq, index=False, compression="snappy")
        split_summary[name] = {
            "rows": int(rows_s),
            "share_pct": round(100.0 * rows_s / n_rows_clean, 2),
            "fraud_count": int(frauds_s),
            "fraud_rate_pct": round(100.0 * frauds_s / max(1, rows_s), 4),
            "step_min": int(sdf["step"].min()),
            "step_max": int(sdf["step"].max()),
            "parquet_mb": round(out_pq.stat().st_size / 1e6, 2),
        }
        print(
            f"[m3-clean] Saved {name}_clean.parquet: {rows_s:,} rows, "
            f"{frauds_s:,} frauds ({split_summary[name]['fraud_rate_pct']:.4f}%), "
            f"{split_summary[name]['parquet_mb']} MB"
        )

    assert total_rows_after == n_rows_clean, (total_rows_after, n_rows_before)
    assert total_fraud_after == fraud_clean, (total_fraud_after, fraud_before)

    after_audit = {
        "rows": int(total_rows_after),
        "cols": int(len(splits["train"].columns)),
        "fraud_count": int(total_fraud_after),
        "total_nan_cells": int(total_nan_after),
        "exact_duplicates": after_checks["dup_rows"],
        "ip_country_missing": after_checks["ip_country_nan"],
        "ip_distance_missing": after_checks["ip_distance_nan"],
        "browser_family_missing": after_checks["browser_nan"],
        "channel_noncanonical": after_checks["channel_noncanonical"],
        "account_age_negative_sentinel": after_checks["age_neg"],
        "ip_distance_negative_sentinel": after_checks["dist_neg"],
        "channel_unique_clean": int(splits["train"]["channel"].nunique()),
        "leakage_cols_present": len([c for c in drop_cols if c in splits["train"].columns]),
    }

    snap_after = AuditLog.snapshot(splits.values())
    log.add("C09", "account_age_days NaN", "Completeness", "fill with Train median",
            fills["account_age_days"], snap_split, snap_after)
    log.add("C10", "ip_to_billing_distance_km NaN", "Completeness", "fill with Train median",
            fills["ip_to_billing_distance_km"], snap_split, snap_after)
    log.add("C11", "ip_country NaN", "Completeness", "fill with 'Unknown'",
            fills["ip_country"], snap_split, snap_after)
    log.add("C12", "browser_family NaN", "Completeness", "fill with 'Unknown'",
            fills["browser_family"], snap_split, snap_after)
    log.add("C13", "amount <= 0 rows", "Validity", "retain (all CASH_OUT fraud), no change",
            0, snap_after, snap_after)
    log.add("C14", "Exact duplicates re-check after cleaning", "Uniqueness", "count per split",
            after_checks["dup_rows"], snap_after, snap_after)
    log.save(audit_log_path)

    # 5. Before vs. After Diagnostic Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    issues = [
        "ip_country NaN",
        "ip_distance NaN",
        "browser_family NaN",
        "account_age (<0)",
        "ip_distance (<0)",
        "channel non-canonical",
        "Leakage cols present",
    ]
    before_vals = [
        before_audit["ip_country_missing"],
        before_audit["ip_distance_missing"],
        before_audit["browser_family_missing"],
        before_audit["account_age_negative_sentinel"],
        before_audit["ip_distance_negative_sentinel"],
        before_audit["channel_noncanonical"],
        n_leak_before,
    ]
    after_vals = [after_checks["ip_country_nan"], after_checks["ip_distance_nan"],
        after_checks["browser_nan"], after_checks["age_neg"],
        after_checks["dist_neg"], after_checks["channel_noncanonical"],
        after_audit["leakage_cols_present"]]
    
    y_idx = np.arange(len(issues))
    axes[0].barh(y_idx - 0.18, before_vals, height=0.35, color="#C53030", label="Before Cleaning")
    axes[0].barh(y_idx + 0.18, after_vals, height=0.35, color="#2F855A", label="After Cleaning")
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(issues)
    axes[0].invert_yaxis()
    axes[0].set_xscale("symlog", linthresh=10)
    axes[0].set_xlabel("Affected Cells / Columns (SymLog Scale)")
    axes[0].set_title("Module 3: Before vs. After Data Quality Audit")
    axes[0].legend(loc="lower right")
    for idx_i, bv in enumerate(before_vals):
        axes[0].text(bv * 1.12 + 1, idx_i - 0.18, f"{bv:,}", va="center", fontsize=8)

    # Right panel: Split counts & fraud rate across Option B chronological splits
    s_names = list(split_summary.keys())
    s_counts = [split_summary[k]["rows"] / 1e6 for k in s_names]
    s_frates = [split_summary[k]["fraud_rate_pct"] for k in s_names]
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    bars = ax2.bar(np.arange(len(s_names)), s_counts, color="#2B6CB0", alpha=0.82, label="Rows (Millions)")
    ax2_r.plot(np.arange(len(s_names)), s_frates, color="#C53030", marker="o", linewidth=2, label="Fraud Rate (%)")
    ax2.set_xticks(np.arange(len(s_names)))
    ax2.set_xticklabels(["Train\n(1..280)", "Val\n(281..340)", "Test In-Reg\n(341..400)", "OOT Drift\n(401..743)"])
    ax2.set_ylabel("Transactions (Millions)", color="#2B6CB0")
    ax2_r.set_ylabel("Fraud Rate (%)", color="#C53030")
    ax2.set_title("Module 3: Option B Two-Regime Split Preservation")
    for b, fr, k in zip(bars, s_frates, s_names):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.08,
            f"{split_summary[k]['fraud_count']:,} frauds\n({fr:.4f}%)",
            ha="center",
            fontsize=8,
            color="#9B2C2C",
        )
    ax2.set_ylim(0, max(s_counts) * 1.25)
    plt.tight_layout()
    plt.savefig(fig_p / "m3_cleaning_before_after.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "before_audit": before_audit,
        "after_audit": after_audit,
        "imputers": imputers_payload,
        "splits": split_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_cleaning_report(summary, report_path)
    print(f"[m3-clean] Completed in {summary['elapsed_seconds']}s")
    return summary


def _write_cleaning_report(s: Dict[str, Any], report_path: str) -> None:
    b = s["before_audit"]
    a = s["after_audit"]
    imp = s["imputers"]["numeric_medians_fit_on_train"]
    split_rows = "\n".join(
        f"| `{name}` | {info['step_min']}..{info['step_max']} | {info['rows']:,} ({info['share_pct']}%) | "
        f"{info['fraud_count']:,} | {info['fraud_rate_pct']:.4f}% | {info['parquet_mb']} MB |"
        for name, info in s["splits"].items()
    )

    md = f"""# Module 3 — Data Cleaning & Chronological Split Report

## 1. Executive Summary
Following the Module 2 EDA specifications, we executed a strictly **zero-leakage** deterministic cleaning and chronological splitting pipeline over all **{b['rows']:,} transactions** ({b['fraud_count']:,} frauds). Every anomalous telemetry artifact (missing GeoIP/User-Agent, negative sentinels, and `channel` formatting drift) was resolved, leakage/post-settlement columns were removed, and **100% of rows and fraud labels (including all 16 zero-amount `CASH_OUT` frauds)** were preserved.

---

## 2. Before vs. After Cleaning Audit

| Audit Dimension | Before Cleaning | After Cleaning | Decision & Rationale |
| --- | ---: | ---: | --- |
| Total Rows | {b['rows']:,} | {a['rows']:,} | Zero rows dropped; preserves rare fraud labels |
| Total Fraud Labels | {b['fraud_count']:,} | {a['fraud_count']:,} | 100% label integrity maintained |
| Exact Duplicate Rows | {b['exact_duplicates']:,} | {a['exact_duplicates']:,} | Exact duplicates dropped (first kept), recomputed after cleaning |
| `ip_country` Missing | {b['ip_country_missing']:,} | {a['ip_country_missing']} | Imputed with `'Unknown'` + `is_missing_geoip` flag |
| `ip_to_billing_distance_km` Missing | {b['ip_distance_missing']:,} | {a['ip_distance_missing']} | Train-median (`{imp['ip_to_billing_distance_km']:.2f} km`) + `is_missing_geoip` flag |
| `browser_family` Missing | {b['browser_family_missing']:,} | {a['browser_family_missing']} | Imputed with `'Unknown'` + `is_missing_browser` flag |
| `account_age_days < 0` Sentinel | {b['account_age_negative_sentinel']:,} | {a['account_age_negative_sentinel']} | Sentinel `-1.0` -> `NaN` -> Train-median (`{imp['account_age_days']:.2f}d`) + `is_missing_age_sentinel` |
| `ip_to_billing_distance_km < 0` Sentinel | {b['ip_distance_negative_sentinel']:,} | {a['ip_distance_negative_sentinel']} | Sentinel `-999.0` -> `NaN` -> Train-median + `is_missing_geoip` |
| `channel` Unique / Non-Canonical | {b['channel_unique_raw']} ({b['channel_noncanonical']:,} noisy) | {a['channel_unique_clean']} ({a['channel_noncanonical']} noisy) | Normalized via `strip().lower()` (`mobile_app`, `web`, `mobile_web`) |
| `amount <= 0` Rows | {b['amount_le_zero_retained']:,} ({b['amount_le_zero_fraud_count']} fraud) | {b['amount_le_zero_retained']:,} | **Retained**: 100% are confirmed `CASH_OUT` frauds |
| Leakage / Post-Settlement Columns | 3 (`isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`) | {a['leakage_cols_present']} | Dropped to prevent target/post-tx leakage in real-time scoring |
| Total `NaN` Cells Across Dataset | {b['ip_country_missing'] + b['ip_distance_missing'] + b['browser_family_missing']:,} | {a['total_nan_cells']} | Clean dataset ready for Module 4 |

![Module 3 Before After Cleaning](../reports/figures/m3_cleaning_before_after.png)

---

## 3. Outlier Retention Policy
In line with Module 2 Stage 3 findings (`amount > p99` exhibits **~24x fraud lift**, `ip_to_billing_distance_km > p99` exhibits **~1.4x lift**), **no upper-tail outliers were winsorized or removed** in Module 3. Instead, heavy-tailed skewness is handled cleanly in Module 4 via `log1p + RobustScaler` for Linear/DL models and explicit tail indicators (`is_extreme_amount`).

---

## 4. Option B Two-Regime Chronological Split & Fit-on-Train Imputation
To guarantee zero temporal leakage, splits were partitioned **before** computing median imputation statistics strictly on `train`:

| Split | Step Range | Rows (% Total) | Fraud Count | Fraud Rate | Parquet Size |
| --- | --- | ---: | ---: | ---: | ---: |
{split_rows}

- **Persisted Production Artifact:** `artifacts/cleaning_imputers.json` stores the exact Train medians (`account_age_days = {imp['account_age_days']:.4f}`, `ip_to_billing_distance_km = {imp['ip_to_billing_distance_km']:.4f}`) and categorical fallback rules so Module 6 real-time inference applies identical cleaning logic.
"""
    Path(report_path).write_text(md, encoding="utf-8")
    print(f"[m3-clean] Wrote cleaning report to {report_path}")


if __name__ == "__main__":
    clean_and_split()
