"""Module 2: exploratory data analysis.

Reads the full enriched data and writes:
  - 9 figures in reports/figures/eda_01_*.png to eda_09_*.png
  - Summary numbers in reports/eda_summary.json
  - docs/eda_report.md, written by src/eda/eda_report.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    EDA_FIGURES_DIR,
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    ENRICHED_DATA_PATH,
    RANDOM_SEED,
)
from src.data.generate_synthetic import P
from src.eda.eda_report import write_eda_report

MAX_SINGLE_AUC = P["max_single_auc"][0]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


def _compute_iv(feature_series: pd.Series, target: np.ndarray, bins: int = 10) -> float:
    """Compute Information Value (IV) using quantile bins for numeric or categories for discrete."""
    s = feature_series.copy()
    mask = s.notna()
    s = s[mask]
    y = target[mask.to_numpy()]
    if len(s) == 0 or y.sum() == 0:
        return 0.0

    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
        try:
            binned = pd.qcut(s, q=bins, duplicates="drop")
        except Exception:
            binned = s.astype(str)
    else:
        binned = s.astype(str)

    df_tmp = pd.DataFrame({"bin": binned, "y": y})
    grp = df_tmp.groupby("bin", observed=False)["y"].agg(["count", "sum"])
    grp["non_event"] = grp["count"] - grp["sum"]
    total_events = max(1.0, float(grp["sum"].sum()))
    total_non_events = max(1.0, float(grp["non_event"].sum()))

    # Smooth by 0.5 to avoid log(0)
    dist_event = (grp["sum"] + 0.5) / (total_events + 0.5 * len(grp))
    dist_non = (grp["non_event"] + 0.5) / (total_non_events + 0.5 * len(grp))
    iv = float(((dist_event - dist_non) * np.log(dist_event / dist_non)).sum())
    return round(iv, 4)


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and target arrays."""
    exp = expected[np.isfinite(expected)]
    act = actual[np.isfinite(actual)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp)), 1e-6, None)
    act_pct = np.clip(act_counts / max(1, len(act)), 1e-6, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 5)


def run_eda(
    parquet_path: str = ENRICHED_DATA_PATH,
    summary_path: str = EDA_SUMMARY_PATH,
    report_path: str = EDA_REPORT_PATH,
    figures_dir: str = EDA_FIGURES_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Run all 8 EDA stages and persist charts, JSON summary, and Markdown report."""
    t0 = time.time()
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"[eda] Loading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    n_rows, n_cols = df.shape
    mem_mb = round(float(df.memory_usage(deep=True).sum() / 1e6), 2)
    print(f"[eda] Loaded {n_rows:,} rows x {n_cols} cols ({mem_mb} MB in RAM)")

    rng = np.random.default_rng(seed)
    y = df["isFraud"].to_numpy(dtype=np.int8)
    n_fraud = int(y.sum())
    n_legit = n_rows - n_fraud
    global_fraud_rate = float(n_fraud / n_rows)

    # Stratified sample (all fraud + up to 491,787 legit = 500,000 rows) for statistical tests & correlations
    fraud_idx = np.flatnonzero(y == 1)
    legit_idx = np.flatnonzero(y == 0)
    sample_legit_idx = rng.choice(legit_idx, size=min(491_787, n_legit), replace=False)
    sample_idx = np.sort(np.concatenate([fraud_idx, sample_legit_idx]))
    sdf = df.iloc[sample_idx].copy()
    y_sample = sdf["isFraud"].to_numpy(dtype=np.int8)

    # Clean temporary view for bivariate & correlation inspection (without mutating raw audit)
    channel_clean = df["channel"].astype("string").str.strip().str.lower()
    ip_mismatch = np.where(
        df["ip_country"].isna(),
        pd.NA,
        (df["ip_country"] != df["billing_country"]).astype("Int8"),
    )
    ip_mismatch_s = pd.Series(ip_mismatch, index=df.index, dtype="Int8")

    # =========================================================================
    # STAGE 1: Data Integrity, Schema & Cardinality Audit
    # =========================================================================
    print("[stage 1] Auditing schema, missingness, sentinels, duplicates, cardinality...")
    missing_summary = {}
    for col in df.columns:
        mc = int(df[col].isna().sum())
        if mc > 0:
            missing_summary[col] = {"count": mc, "pct": round(100.0 * mc / n_rows, 4)}

    dup_count = int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
    sentinel_counts = {
        "amount_le_zero": int((df["amount"] <= 0).sum()),
        "account_age_negative": int((df["account_age_days"] < 0).sum()),
        "ip_distance_negative": int((df["ip_to_billing_distance_km"] < 0).fillna(False).sum()),
        "channel_noncanonical": int(
            (~df["channel"].isin(["mobile_app", "web", "mobile_web"])).sum()
        ),
    }

    cat_cols = [
        "type",
        "nameOrig",
        "nameDest",
        "device_id",
        "channel",
        "browser_family",
        "billing_country",
        "shipping_country",
        "ip_country",
    ]
    cardinality = {col: int(df[col].nunique(dropna=True)) for col in cat_cols}
    cardinality["channel_cleaned"] = int(channel_clean.nunique(dropna=True))

    dest_is_merchant = df["nameDest"].str.startswith("M")
    dest_prefix_counts = {
        "merchant_M": int(dest_is_merchant.sum()),
        "customer_C": int((~dest_is_merchant).sum()),
        "merchant_fraud_count": int(y[dest_is_merchant.to_numpy()].sum()),
    }

    zero_amt_mask = df["amount"] <= 0
    zero_amt_df = df.loc[zero_amt_mask, ["type", "isFraud"]]
    amount_le_zero_audit = {
        "total_count": int(zero_amt_mask.sum()),
        "fraud_count": int((zero_amt_df["isFraud"] == 1).sum()),
        "legit_count": int((zero_amt_df["isFraud"] == 0).sum()),
        "fraud_rate_pct": round(
            100.0 * float((zero_amt_df["isFraud"] == 1).mean()) if len(zero_amt_df) > 0 else 0.0,
            2,
        ),
        "by_type": zero_amt_df.groupby("type", observed=False)["isFraud"]
        .agg(count="count", fraud_count="sum")
        .reset_index()
        .to_dict(orient="records"),
    }

    stage1 = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "memory_mb": mem_mb,
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "exact_duplicate_rows": dup_count,
        "missing_values": missing_summary,
        "sentinel_and_noise_counts": sentinel_counts,
        "amount_le_zero_audit": amount_le_zero_audit,
        "cardinality": cardinality,
        "nameDest_prefix_breakdown": dest_prefix_counts,
    }

    # Chart 01: Data Quality & Imperfections
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    dq_labels = [
        "ip_country (NaN)",
        "ip_to_billing_dist (NaN)",
        "browser_family (NaN)",
        "channel (casing/space)",
        "account_age (<0 sentinel)",
        "ip_distance (<0 sentinel)",
        "amount (<=0)",
        "Exact Duplicates",
    ]
    dq_counts = [
        missing_summary.get("ip_country", {}).get("count", 0),
        missing_summary.get("ip_to_billing_distance_km", {}).get("count", 0),
        missing_summary.get("browser_family", {}).get("count", 0),
        sentinel_counts["channel_noncanonical"],
        sentinel_counts["account_age_negative"],
        sentinel_counts["ip_distance_negative"],
        sentinel_counts["amount_le_zero"],
        dup_count,
    ]
    dq_pcts = [100.0 * c / n_rows for c in dq_counts]
    y_pos = np.arange(len(dq_labels))
    bars = axes[0].barh(y_pos, dq_pcts, color="#2B6CB0")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(dq_labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Share of Dataset (%)")
    axes[0].set_title("Rows with a data quality problem")
    for b, cnt, pct in zip(bars, dq_counts, dq_pcts):
        axes[0].text(
            b.get_width() + 0.03,
            b.get_y() + b.get_height() / 2,
            f"{cnt:,} ({pct:.3f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max(dq_pcts) * 1.45 if max(dq_pcts) > 0 else 1.0)

    # Right panel: Cardinality of categorical/entity fields (log scale)
    card_items = [
        ("nameOrig", cardinality["nameOrig"]),
        ("nameDest", cardinality["nameDest"]),
        ("device_id", cardinality["device_id"]),
        ("billing_country", cardinality["billing_country"]),
        ("browser_family", cardinality["browser_family"]),
        ("type", cardinality["type"]),
        ("channel (raw)", cardinality["channel"]),
        ("channel (clean)", cardinality["channel_cleaned"]),
    ]
    c_names = [x[0] for x in card_items]
    c_vals = [x[1] for x in card_items]
    bars2 = axes[1].barh(np.arange(len(c_names)), c_vals, color="#2F855A")
    axes[1].set_xscale("log")
    axes[1].set_yticks(np.arange(len(c_names)))
    axes[1].set_yticklabels(c_names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Unique Values (Log Scale)")
    axes[1].set_title("Number of different values")
    for b, val in zip(bars2, c_vals):
        axes[1].text(
            b.get_width() * 1.15,
            b.get_y() + b.get_height() / 2,
            f"{val:,}",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(1, max(c_vals) * 12)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_01_data_quality_missing_invalid.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 2: Target Distribution, Class Imbalance & Financial Exposure
    # =========================================================================
    print("[stage 2] Analyzing class imbalance & financial exposure...")
    total_volume_usd = float(df["amount"].sum())
    fraud_volume_usd = float(df.loc[df["isFraud"] == 1, "amount"].sum())

    type_grp = (
        df.groupby("type", observed=False)
        .agg(
            tx_count=("isFraud", "count"),
            fraud_count=("isFraud", "sum"),
            total_amount=("amount", "sum"),
        )
        .reset_index()
    )
    fraud_amt_by_type = (
        df[df["isFraud"] == 1].groupby("type", observed=False)["amount"].sum().to_dict()
    )
    type_grp["fraud_amount"] = type_grp["type"].map(lambda t: float(fraud_amt_by_type.get(t, 0.0)))
    type_grp["fraud_rate_pct"] = 100.0 * type_grp["fraud_count"] / type_grp["tx_count"]
    type_grp = type_grp.sort_values("tx_count", ascending=False)

    fraud_amounts = df.loc[df["isFraud"] == 1, "amount"]
    fraud_amt_quantiles = {
        "min": round(float(fraud_amounts.min()), 2),
        "p10": round(float(fraud_amounts.quantile(0.10)), 2),
        "p25": round(float(fraud_amounts.quantile(0.25)), 2),
        "median": round(float(fraud_amounts.median()), 2),
        "mean": round(float(fraud_amounts.mean()), 2),
        "p75": round(float(fraud_amounts.quantile(0.75)), 2),
        "p90": round(float(fraud_amounts.quantile(0.90)), 2),
        "p95": round(float(fraud_amounts.quantile(0.95)), 2),
        "p99": round(float(fraud_amounts.quantile(0.99)), 2),
        "max": round(float(fraud_amounts.max()), 2),
    }

    stage2 = {
        "legit_count": int(n_legit),
        "fraud_count": int(n_fraud),
        "imbalance_ratio": round(float(n_legit / max(1, n_fraud)), 2),
        "global_fraud_rate_pct": round(100.0 * global_fraud_rate, 4),
        "total_volume_usd": round(total_volume_usd, 2),
        "fraud_volume_usd": round(fraud_volume_usd, 2),
        "fraud_volume_share_pct": round(100.0 * fraud_volume_usd / max(1.0, total_volume_usd), 4),
        "by_type": type_grp.to_dict(orient="records"),
        "fraud_amount_quantiles": fraud_amt_quantiles,
    }

    # Chart 02: Imbalance & Type Exposure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(type_grp))
    bars_cnt = axes[0].bar(x, type_grp["tx_count"], color="#4A5568", alpha=0.85, label="Total Tx")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(type_grp["type"])
    axes[0].set_ylabel("Payments (log scale)")
    axes[0].set_title("Payments, frauds and fraud rate by type")
    for b, fr, fc in zip(bars_cnt, type_grp["fraud_rate_pct"], type_grp["fraud_count"]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() * 1.18,
            f"Fraud: {int(fc):,}\n({fr:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#C53030" if fc > 0 else "#4A5568",
            fontweight="bold" if fc > 0 else "normal",
        )
    axes[0].set_ylim(1, type_grp["tx_count"].max() * 8)

    # Right panel: Fraud exposure by amount bracket
    amt_bins = [0, 1000, 10000, 50000, 200000, 1000000, np.inf]
    amt_labels = ["<1k", "1k-10k", "10k-50k", "50k-200k", "200k-1M", ">1M"]
    amt_cat = pd.cut(df["amount"], bins=amt_bins, labels=amt_labels, include_lowest=True)
    amt_grp = (
        pd.DataFrame({"bracket": amt_cat, "y": y, "amount": df["amount"]})
        .groupby("bracket", observed=False)
        .agg(tx_count=("y", "count"), fraud_count=("y", "sum"))
        .reset_index()
    )
    amt_grp["fraud_rate_pct"] = 100.0 * amt_grp["fraud_count"] / np.maximum(1, amt_grp["tx_count"])
    fraud_dollar_bracket = (
        pd.DataFrame({"bracket": amt_cat[y == 1], "amount": df.loc[y == 1, "amount"]})
        .groupby("bracket", observed=False)["amount"]
        .sum()
        .reindex(amt_labels, fill_value=0.0)
    )
    for ax, values, color, title, fmt in (
        (axes[1], fraud_dollar_bracket.to_numpy() / 1e9, "#DD6B20", "Fraud amount by payment size (USD billion)", "{:.2f}"),
        (axes[2], amt_grp["fraud_rate_pct"].to_numpy(), "#9B2C2C", "Fraud rate by payment size (%)", "{:.2f}%"),
    ):
        bars = ax.bar(amt_labels, values, color=color, width=0.65)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], fontsize=8, padding=2)
        ax.set_xlabel("Amount, USD")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_02_imbalance_and_type_exposure.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 3: Univariate Distributions, Heavy Tails & Outlier Analysis
    # =========================================================================
    print("[stage 3] Computing univariate distributions & outlier fraud rates...")
    num_cols_audit = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "account_age_days",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
        "prior_tx_count_1h",
        "prior_tx_count_24h",
        "device_age_hours",
        "time_since_last_tx_hours",
        "tx_hour_of_day",
    ]
    univariate_stats: List[Dict[str, Any]] = []
    for col in num_cols_audit:
        s = df[col].astype("float64")
        # Exclude injected negative sentinels for clean distributional stats
        if col in ("account_age_days", "ip_to_billing_distance_km"):
            valid_mask = s.notna() & (s >= 0)
        else:
            valid_mask = s.notna()
        sv = s[valid_mask]
        q_vals = sv.quantile([0.01, 0.05, 0.50, 0.95, 0.99]).to_dict()
        univariate_stats.append(
            {
                "feature": col,
                "valid_count": int(len(sv)),
                "missing_or_sentinel_pct": round(100.0 * (1.0 - len(sv) / n_rows), 4),
                "min": round(float(sv.min()), 4),
                "p01": round(float(q_vals[0.01]), 4),
                "p05": round(float(q_vals[0.05]), 4),
                "median": round(float(q_vals[0.50]), 4),
                "mean": round(float(sv.mean()), 4),
                "p95": round(float(q_vals[0.95]), 4),
                "p99": round(float(q_vals[0.99]), 4),
                "max": round(float(sv.max()), 4),
                "skewness": round(float(sv.skew()), 3),
                "kurtosis": round(float(sv.kurtosis()), 3),
            }
        )

    outlier_fraud_audit: List[Dict[str, Any]] = []
    outlier_fraud_pivoted: List[Dict[str, Any]] = []
    for col in [
        "amount",
        "oldbalanceOrg",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
    ]:
        s = df[col].astype("float64")
        valid = s.notna() & (s >= 0)
        sv = s[valid]
        yv = y[valid.to_numpy()]
        p95 = float(sv.quantile(0.95))
        p99 = float(sv.quantile(0.99))
        m_low = sv < p95
        m_mid = (sv >= p95) & (sv <= p99)
        m_high = sv > p99
        piv_row: Dict[str, Any] = {
            "feature": col,
            "p95_cutoff": round(p95, 2),
            "p99_cutoff": round(p99, 2),
        }
        for label, key_pfx, mask in [
            ("< p95", "lt_p95", m_low),
            ("p95 - p99", "p95_p99", m_mid),
            ("> p99", "gt_p99", m_high),
        ]:
            cnt = int(mask.sum())
            fc = int(yv[mask.to_numpy()].sum())
            fr = float(fc / max(1, cnt))
            lift = round(fr / global_fraud_rate, 2)
            fr_pct = round(100.0 * fr, 4)
            outlier_fraud_audit.append(
                {
                    "feature": col,
                    "bucket": label,
                    "count": cnt,
                    "fraud_count": fc,
                    "fraud_rate_pct": fr_pct,
                    "lift_vs_global": lift,
                }
            )
            piv_row[f"{key_pfx}_count"] = cnt
            piv_row[f"{key_pfx}_fraud_count"] = fc
            piv_row[f"{key_pfx}_fraud_rate_pct"] = fr_pct
            piv_row[f"{key_pfx}_lift"] = lift
        outlier_fraud_pivoted.append(piv_row)

    stage3 = {
        "univariate_summary": univariate_stats,
        "outlier_vs_fraud": outlier_fraud_audit,
        "outlier_vs_fraud_pivoted": outlier_fraud_pivoted,
    }

    # Chart 03: Univariate Distributions (Fraud vs Legit on stratified sample)
    plot_cols = [
        ("amount", True, "Amount (log)"),
        ("account_age_days", True, "Account age in days (log)"),
        ("ip_to_billing_distance_km", True, "IP distance in km (log)"),
        ("time_since_last_tx_hours", True, "Hours since last payment (log)"),
        ("failed_payment_attempts_24h", False, "Failed attempts in 24 hours"),
        ("prior_tx_count_24h", False, "Payments in the last 24 hours"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes_flat = axes.ravel()
    for ax, (col, use_log, title) in zip(axes_flat, plot_cols):
        vals = sdf[col].astype("float64").to_numpy()
        valid = np.isfinite(vals) & (vals >= 0)
        v_legit = vals[valid & (y_sample == 0)]
        v_fraud = vals[valid & (y_sample == 1)]
        if use_log:
            v_legit = np.log1p(v_legit)
            v_fraud = np.log1p(v_fraud)
            ax.hist(v_legit, bins=40, density=True, alpha=0.5, color="#3182CE", label="Legit")
            ax.hist(v_fraud, bins=40, density=True, alpha=0.55, color="#E53E3E", label="Fraud")
        else:
            max_v = int(min(15, max(v_legit.max(), v_fraud.max())))
            bins = np.arange(-0.5, max_v + 1.5, 1.0)
            ax.hist(np.clip(v_legit, 0, max_v), bins=bins, density=True, alpha=0.5, color="#3182CE", label="Legit")
            ax.hist(np.clip(v_fraud, 0, max_v), bins=bins, density=True, alpha=0.55, color="#E53E3E", label="Fraud")
        ax.set_title(title)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    plt.suptitle("Fraud and legitimate payments, valid values only", y=1.01, fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_03_univariate_distributions_skew.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 4: Bivariate Fraud Patterns, Risk Lift & Feature Interactions
    # =========================================================================
    print("[stage 4] Computing risk lift, hypothesis tests, IV/MI, and 2D interactions...")
    bivariate_lift: List[Dict[str, Any]] = []

    def _add_group_lift(feat_name: str, series_key: pd.Series) -> None:
        tmp = pd.DataFrame({"group": series_key, "y": y}).dropna(subset=["group"])
        grp = tmp.groupby("group", observed=False)["y"].agg(["count", "sum"]).reset_index()
        for _, row in grp.iterrows():
            cnt = int(row["count"])
            fc = int(row["sum"])
            fr = float(fc / max(1, cnt))
            bivariate_lift.append(
                {
                    "feature": feat_name,
                    "subgroup": str(row["group"]),
                    "count": cnt,
                    "share_pct": round(100.0 * cnt / n_rows, 2),
                    "fraud_count": fc,
                    "fraud_rate_pct": round(100.0 * fr, 4),
                    "risk_lift": round(fr / global_fraud_rate, 2),
                }
            )

    _add_group_lift("channel_clean", channel_clean)
    _add_group_lift("browser_family", df["browser_family"].fillna("MISSING"))
    _add_group_lift("is_new_device", df["is_new_device"].map({0: "0_known_device", 1: "1_new_device"}))
    _add_group_lift(
        "shipping_billing_mismatch",
        df["shipping_billing_mismatch"].map({0: "0_match", 1: "1_mismatch"}),
    )
    _add_group_lift(
        "ip_billing_mismatch",
        ip_mismatch_s.astype("object").fillna("MISSING").map(
            lambda v: "MISSING" if v == "MISSING" else ("1_mismatch" if int(v) == 1 else "0_match")
        ),
    )
    _add_group_lift("is_night_tx", df["is_night_tx"].map({0: "0_daytime", 1: "1_night_00_05"}))

    # Bucketed continuous risk signals
    age_clean = df["account_age_days"].where(df["account_age_days"] >= 0)
    age_bucket = pd.cut(
        age_clean,
        bins=[0, 7, 30, 90, 365, 5000],
        labels=["0-7d", "7-30d", "30-90d", "90-365d", ">365d"],
        include_lowest=True,
    )
    _add_group_lift("account_age_bucket", age_bucket)

    fail_bucket = pd.cut(
        df["failed_payment_attempts_24h"],
        bins=[-1, 0, 1, 3, 100],
        labels=["0", "1", "2-3", ">=4"],
    )
    _add_group_lift("failed_attempts_bucket", fail_bucket)

    dist_clean = df["ip_to_billing_distance_km"].where(df["ip_to_billing_distance_km"] >= 0)
    dist_bucket = pd.cut(
        dist_clean,
        bins=[0, 50, 300, 2000, 25000],
        labels=["0-50km", "50-300km", "300-2000km", ">2000km"],
        include_lowest=True,
    )
    _add_group_lift("ip_distance_bucket", dist_bucket)
    _add_group_lift("prior_tx_1h_bucket", pd.cut(df["prior_tx_count_1h"], [-1, 0, 1, 100], labels=["0", "1", ">=2"]))
    _add_group_lift("billing_country", df["billing_country"])
    _add_group_lift("ip_country", df["ip_country"].fillna("MISSING"))

    # Statistical tests (Mann-Whitney U, KS, IV, MI, AUC-ROC, AUC-PR) on stratified sample
    sdf["channel_clean"] = sdf["channel"].astype("string").str.strip().str.lower()
    sdf["ip_billing_mismatch"] = np.where(
        sdf["ip_country"].isna(),
        np.nan,
        (sdf["ip_country"] != sdf["billing_country"]).astype(float),
    )
    sdf["is_merchant_dest"] = sdf["nameDest"].str.startswith("M").astype(int)

    stat_features = [
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "account_age_days",
        "is_new_device",
        "shipping_billing_mismatch",
        "ip_billing_mismatch",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
        "prior_tx_count_1h",
        "prior_tx_count_24h",
        "device_age_hours",
        "time_since_last_tx_hours",
        "is_night_tx",
        "is_merchant_dest",
    ]
    feature_predictive_audit: List[Dict[str, Any]] = []
    for col in stat_features:
        vals = sdf[col].astype("float64").to_numpy()
        valid = np.isfinite(vals)
        if col in ("account_age_days", "ip_to_billing_distance_km"):
            valid &= vals >= 0
        v = vals[valid]
        yv = y_sample[valid]
        v_f = v[yv == 1]
        v_l = v[yv == 0]
        ks_stat, ks_p = stats.ks_2samp(v_f, v_l)
        mw_stat, mw_p = stats.mannwhitneyu(v_f, v_l, alternative="two-sided")
        auc_raw = float(roc_auc_score(yv, v))
        auc_dir = max(auc_raw, 1.0 - auc_raw)
        score_dir = v if auc_raw >= 0.5 else -v
        ap_sample = float(average_precision_score(yv, score_dir))
        iv = _compute_iv(pd.Series(v), yv)
        mi = float(mutual_info_classif(v.reshape(-1, 1), yv, random_state=seed, n_neighbors=5)[0])
        feature_predictive_audit.append(
            {
                "feature": col,
                "ks_stat": round(float(ks_stat), 4),
                "mann_whitney_p": float(f"{mw_p:.2e}"),
                "roc_auc_raw": round(auc_raw, 4),
                "roc_auc_directional": round(auc_dir, 4),
                "sample_auc_pr": round(ap_sample, 4),
                "information_value": iv,
                "mutual_info": round(mi, 5),
            }
        )

    # Conditional EDA on High-Risk Segment (TRANSFER + CASH_OUT)
    hr_mask_full = df["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    hr_tx_count = int(hr_mask_full.sum())
    hr_fraud_count = int(y[hr_mask_full].sum())
    hr_legit_count = hr_tx_count - hr_fraud_count
    hr_fraud_rate = float(hr_fraud_count / max(1, hr_tx_count))
    conditional_high_risk_summary = {
        "tx_count": hr_tx_count,
        "share_of_total_tx_pct": round(100.0 * hr_tx_count / n_rows, 2),
        "zero_fraud_types_tx_count": int(n_rows - hr_tx_count),
        "zero_fraud_types_share_pct": round(100.0 * (n_rows - hr_tx_count) / n_rows, 2),
        "fraud_count": hr_fraud_count,
        "share_of_total_fraud_pct": round(100.0 * hr_fraud_count / max(1, n_fraud), 2),
        "conditional_fraud_rate_pct": round(100.0 * hr_fraud_rate, 4),
        "conditional_imbalance_ratio": round(float(hr_legit_count / max(1, hr_fraud_count)), 2),
    }

    hr_sdf_mask = sdf["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    hr_sdf = sdf.loc[hr_sdf_mask]
    y_hr_sample = y_sample[hr_sdf_mask]
    conditional_high_risk_audit: List[Dict[str, Any]] = []
    for col in [c for c in stat_features if c != "is_merchant_dest"]:
        vals = hr_sdf[col].astype("float64").to_numpy()
        valid = np.isfinite(vals)
        if col in ("account_age_days", "ip_to_billing_distance_km"):
            valid &= vals >= 0
        v = vals[valid]
        yv = y_hr_sample[valid]
        v_f = v[yv == 1]
        v_l = v[yv == 0]
        ks_stat, _ = stats.ks_2samp(v_f, v_l)
        auc_raw = float(roc_auc_score(yv, v))
        auc_dir = max(auc_raw, 1.0 - auc_raw)
        score_dir = v if auc_raw >= 0.5 else -v
        ap_sample = float(average_precision_score(yv, score_dir))
        iv = _compute_iv(pd.Series(v), yv)
        conditional_high_risk_audit.append(
            {
                "feature": col,
                "cond_roc_auc_directional": round(auc_dir, 4),
                "cond_sample_auc_pr": round(ap_sample, 4),
                "cond_information_value": iv,
                "cond_ks_stat": round(float(ks_stat), 4),
            }
        )

    # 2D Interaction Lift Heatmaps (on full dataset)
    # 1) is_new_device x shipping_billing_mismatch
    int1 = (
        df.groupby(["is_new_device", "shipping_billing_mismatch"], observed=False)["isFraud"]
        .agg(["count", "mean"])
        .reset_index()
    )
    int1["lift"] = int1["mean"] / global_fraud_rate
    piv1 = int1.pivot(index="is_new_device", columns="shipping_billing_mismatch", values="lift")

    # 2) amount_bucket x failed_attempts_bucket
    amt_b = pd.cut(
        df["amount"],
        bins=[0, 10000, 100000, 500000, np.inf],
        labels=["<=10k", "10k-100k", "100k-500k", ">500k"],
        include_lowest=True,
    )
    int2 = (
        pd.DataFrame({"amt_b": amt_b, "fail_b": fail_bucket, "y": y})
        .groupby(["amt_b", "fail_b"], observed=False)["y"]
        .mean()
        .reset_index()
    )
    int2["lift"] = int2["y"] / global_fraud_rate
    piv2 = int2.pivot(index="amt_b", columns="fail_b", values="lift")

    # 3) ip_billing_mismatch x account_age_bucket
    int3 = (
        pd.DataFrame({"ip_mm": ip_mismatch_s, "age_b": age_bucket, "y": y})
        .dropna(subset=["ip_mm", "age_b"])
        .groupby(["ip_mm", "age_b"], observed=False)["y"]
        .mean()
        .reset_index()
    )
    int3["lift"] = int3["y"] / global_fraud_rate
    piv3 = int3.pivot(index="ip_mm", columns="age_b", values="lift")

    stage4 = {
        "bivariate_risk_lift": bivariate_lift,
        "statistical_predictive_audit": feature_predictive_audit,
        "conditional_high_risk_summary": conditional_high_risk_summary,
        "conditional_high_risk_audit": conditional_high_risk_audit,
        "interaction_lifts": {
            "new_device_x_shipping_mismatch": piv1.round(2).to_dict(),
            "amount_x_failed_attempts": piv2.round(2).to_dict(),
            "ip_mismatch_x_account_age": piv3.round(2).to_dict(),
        },
    }

    # Chart 04: Bivariate Risk Lift Highlights
    key_signals = [
        ("failed_attempts_bucket", ">=4"),
        ("failed_attempts_bucket", "2-3"),
        ("ip_billing_mismatch", "1_mismatch"),
        ("ip_distance_bucket", ">2000km"),
        ("is_new_device", "1_new_device"),
        ("browser_family", "Other_Headless"),
        ("account_age_bucket", "0-7d"),
        ("shipping_billing_mismatch", "1_mismatch"),
        ("channel_clean", "web"),
        ("channel_clean", "mobile_app"),
        ("is_new_device", "0_known_device"),
        ("ip_billing_mismatch", "0_match"),
    ]
    lift_rows = []
    lift_lookup = {(r["feature"], r["subgroup"]): r for r in bivariate_lift}
    for feat, subg in key_signals:
        if (feat, subg) in lift_lookup:
            r = lift_lookup[(feat, subg)]
            lift_rows.append(
                {
                    "label": f"{feat}: {subg}",
                    "lift": r["risk_lift"],
                    "fraud_rate_pct": r["fraud_rate_pct"],
                }
            )
    lift_df = pd.DataFrame(lift_rows).sort_values("lift", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = ["#C53030" if v >= 1.5 else ("#DD6B20" if v >= 1.0 else "#3182CE") for v in lift_df["lift"]]
    bars = ax.barh(lift_df["label"], lift_df["lift"], color=colors)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1, label="Average fraud rate")
    ax.set_xlabel("Fraud rate divided by the average")
    ax.set_title("Lift of single synthetic signals")
    for b, fr in zip(bars, lift_df["fraud_rate_pct"]):
        ax.text(
            b.get_width() + 0.08,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.2f}x ({fr:.3f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, lift_df["lift"].max() * 1.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_04_bivariate_risk_lift.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 05: 2D Feature Interaction Heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    sns.heatmap(piv1, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Lift"})
    axes[0].set_title("New Device x Shipping Mismatch")
    axes[0].set_xlabel("shipping_billing_mismatch")
    axes[0].set_ylabel("is_new_device")
    axes[0].set_yticklabels(axes[0].get_yticklabels(), rotation=0)

    sns.heatmap(piv2, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1], cbar_kws={"label": "Lift"})
    axes[1].set_title("Amount Bracket x Failed Attempts")
    axes[1].set_xlabel("failed_payment_attempts_24h")
    axes[1].set_ylabel("amount")
    axes[1].set_yticklabels(axes[1].get_yticklabels(), rotation=0)

    sns.heatmap(piv3, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[2], cbar_kws={"label": "Lift"})
    axes[2].set_title("IP Mismatch x Account Age")
    axes[2].set_xlabel("account_age_days")
    axes[2].set_ylabel("ip_billing_mismatch")
    axes[2].set_yticklabels(axes[2].get_yticklabels(), rotation=0)
    plt.suptitle("Fraud rate divided by the average, two signals at a time", y=1.02, fontsize=13)
    plt.subplots_adjust(wspace=0.36)
    plt.savefig(fig_dir / "eda_05_feature_interactions_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Attack structure: frauds in one hour with one amount, and devices used by several customers
    attacks = _attack_structure(df, y, global_fraud_rate)
    _plot_attack_structure(attacks, fig_dir / "eda_09_attack_structure.png")

    # =========================================================================
    # STAGE 5: Leakage & PaySim Artifact Audit
    # =========================================================================
    print("[stage 5] Auditing leakage & post-settlement PaySim balance artifacts...")
    flagged = df["isFlaggedFraud"].to_numpy()
    flagged_cm = {
        "tp_flagged_and_fraud": int(((flagged == 1) & (y == 1)).sum()),
        "fp_flagged_and_legit": int(((flagged == 1) & (y == 0)).sum()),
        "fn_unflagged_and_fraud": int(((flagged == 0) & (y == 1)).sum()),
        "tn_unflagged_and_legit": int(((flagged == 0) & (y == 0)).sum()),
    }

    orig_drained = (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
    drained_fraud_rate = float(y[orig_drained.to_numpy()].mean())
    not_drained_fraud_rate = float(y[(~orig_drained).to_numpy()].mean())

    err_bal_orig = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    err_zero_mask = err_bal_orig.abs() < 1e-3
    err_zero_fraud_rate = float(y[err_zero_mask.to_numpy()].mean())

    # Compare post-settlement vs pre-auth predictive power on sample
    post_settlement_cols = ["newbalanceOrig", "newbalanceDest"]
    post_audit = []
    for col in post_settlement_cols:
        vals = sdf[col].astype("float64").to_numpy()
        auc_raw = float(roc_auc_score(y_sample, vals))
        auc_dir = max(auc_raw, 1.0 - auc_raw)
        iv = _compute_iv(pd.Series(vals), y_sample)
        post_audit.append(
            {
                "feature": col,
                "category": "Post-Settlement (Exclude from Real-Time API)",
                "roc_auc_directional": round(auc_dir, 4),
                "information_value": iv,
            }
        )

    # Also test errorBalanceOrig on sample
    s_err_orig = (sdf["newbalanceOrig"] + sdf["amount"] - sdf["oldbalanceOrg"]).to_numpy()
    err_auc = float(roc_auc_score(y_sample, s_err_orig))
    post_audit.append(
        {
            "feature": "errorBalanceOrig (derived post-tx)",
            "category": "Post-Settlement Artifact (Leakage Risk)",
            "roc_auc_directional": round(max(err_auc, 1.0 - err_auc), 4),
            "information_value": _compute_iv(pd.Series(s_err_orig), y_sample),
        }
    )

    stage5 = {
        "isFlaggedFraud_confusion_matrix": flagged_cm,
        "orig_drained_audit": {
            "drained_count": int(orig_drained.sum()),
            "drained_fraud_rate_pct": round(100.0 * drained_fraud_rate, 4),
            "drained_risk_lift": round(drained_fraud_rate / global_fraud_rate, 2),
            "not_drained_fraud_rate_pct": round(100.0 * not_drained_fraud_rate, 4),
        },
        "errorBalanceOrig_zero_fraud_rate_pct": round(100.0 * err_zero_fraud_rate, 4),
        "post_settlement_audit": post_audit,
        "policy_recommendation": (
            "Drop isFlaggedFraud (legacy rule leakage) and exclude post-settlement balances "
            "(newbalanceOrig, newbalanceDest) from primary real-time pre-authorization models."
        ),
    }

    # Chart 06: Leakage & Signal Audit
    audit_plot_rows = []
    for r in feature_predictive_audit:
        grp_lbl = (
            "PaySim, known before payment"
            if r["feature"] in ("amount", "oldbalanceOrg", "oldbalanceDest", "is_merchant_dest", "is_night_tx")
            else "Synthetic"
        )
        audit_plot_rows.append(
            {
                "feature": r["feature"],
                "auc": r["roc_auc_directional"],
                "iv": r["information_value"],
                "group": grp_lbl,
            }
        )
    for r in post_audit:
        audit_plot_rows.append(
            {
                "feature": r["feature"],
                "auc": r["roc_auc_directional"],
                "iv": r["information_value"],
                "group": "Known only after payment (excluded)",
            }
        )
    adf = pd.DataFrame(audit_plot_rows).sort_values("auc", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    palette = {
        "PaySim, known before payment": "#2B6CB0",
        "Synthetic": "#2F855A",
        "Known only after payment (excluded)": "#C53030",
    }
    bars = ax.barh(adf["feature"], adf["auc"], color=[palette[g] for g in adf["group"]])
    ax.axvline(0.50, color="gray", linestyle=":", linewidth=1)
    ax.axvline(MAX_SINGLE_AUC, color="#C53030", linestyle="--", linewidth=1.2)
    ax.set_xlim(0.48, 1.02)
    ax.set_xlabel("ROC-AUC of the column alone")
    ax.set_title("How well each column alone separates fraud")
    for b, iv_v in zip(bars, adf["iv"]):
        ax.text(
            b.get_width() + 0.005,
            b.get_y() + b.get_height() / 2,
            f"AUC={b.get_width():.3f} | IV={iv_v:.2f}",
            va="center",
            fontsize=8,
        )
    # Custom legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=c, label=lbl) for lbl, c in palette.items()]
    legend_handles.append(plt.Line2D([0], [0], color="#C53030", linestyle="--", label=f"Limit for a synthetic column ({MAX_SINGLE_AUC})"))
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_06_leakage_and_signal_audit.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 6: Correlation, Multicollinearity & Deep Learning Readiness
    # =========================================================================
    print("[stage 6] Computing Spearman correlations & DL Tabular ResNet spec...")
    corr_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "account_age_days",
        "is_new_device",
        "shipping_billing_mismatch",
        "ip_billing_mismatch",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
        "prior_tx_count_1h",
        "prior_tx_count_24h",
        "device_age_hours",
        "time_since_last_tx_hours",
        "tx_hour_of_day",
        "isFraud",
    ]
    corr_df = sdf[corr_cols].copy()
    corr_df.loc[corr_df["account_age_days"] < 0, "account_age_days"] = np.nan
    corr_df.loc[corr_df["ip_to_billing_distance_km"] < 0, "ip_to_billing_distance_km"] = np.nan
    corr_mat = corr_df.corr(method="spearman")

    collinear_pairs = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            val = float(corr_mat.iloc[i, j])
            if abs(val) >= 0.80:
                collinear_pairs.append(
                    {"f1": corr_cols[i], "f2": corr_cols[j], "spearman_r": round(val, 4)}
                )

    # DL Tabular ResNet Architecture Spec (cleaned pre-auth features)
    dl_cat_cols = [
        "type",
        "channel_cleaned",
        "browser_family",
        "billing_country",
        "shipping_country",
        "ip_country",
    ]
    dl_embeddings = []
    for c in dl_cat_cols:
        n_uniq = cardinality["channel_cleaned"] if c == "channel_cleaned" else cardinality[c]
        emb_dim = min(16, max(4, int(round(1.6 * (n_uniq ** 0.56)))))
        dl_embeddings.append(
            {
                "column": c,
                "cleaned_cardinality": int(n_uniq),
                "vocab_size_with_unk": int(n_uniq + 1),
                "recommended_emb_dim": int(emb_dim),
            }
        )

    skew_lookup = {r["feature"]: r["skewness"] for r in univariate_stats}
    dl_continuous_spec = []
    for c in [
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "account_age_days",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
        "prior_tx_count_1h",
        "prior_tx_count_24h",
        "device_age_hours",
        "time_since_last_tx_hours",
        "tx_hour_of_day",
    ]:
        sk = skew_lookup.get(c, 0.0)
        dl_continuous_spec.append(
            {
                "column": c,
                "skewness": sk,
                "recommended_transform": "log1p + RobustScaler" if abs(sk) > 1.5 else "StandardScaler / Cyclic",
            }
        )

    stage6 = {
        "high_collinearity_pairs_abs_ge_0_80": collinear_pairs,
        "dl_tabular_resnet_spec": {
            "categorical_embeddings": dl_embeddings,
            "continuous_preprocessing": dl_continuous_spec,
            "focal_loss_pos_alpha_hint": round(float(1.0 - global_fraud_rate), 4),
            "imbalance_pos_weight_hint": round(float(n_legit / max(1, n_fraud)), 1),
        },
    }

    # Chart 07: Spearman Correlation Matrix
    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask_tri = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        mask=mask_tri,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Spearman rank correlation, sample of 500,000 rows")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_07_correlation_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 7: Temporal Dynamics, Velocity Feasibility & Monitoring Baseline
    # =========================================================================
    print("[stage 7] Auditing temporal dynamics, split boundaries & PSI drift baseline...")
    step_grp = (
        df.groupby("step", observed=False)["isFraud"]
        .agg(tx_count="count", fraud_count="sum")
        .reset_index()
        .sort_values("step")
    )
    step_grp["fraud_rate_pct"] = 100.0 * step_grp["fraud_count"] / np.maximum(1, step_grp["tx_count"])
    step_grp["cum_tx_share"] = step_grp["tx_count"].cumsum() / n_rows
    step_grp["cum_fraud_share"] = step_grp["fraud_count"].cumsum() / max(1, n_fraud)

    # Determine Option A (Naive 70/15/15 by tx volume) vs Option B (Two-Regime Chronological Protocol)
    val_start_step = int(step_grp.loc[step_grp["cum_tx_share"] >= 0.70, "step"].iloc[0])
    test_start_step = int(step_grp.loc[step_grp["cum_tx_share"] >= 0.85, "step"].iloc[0])

    step_arr = df["step"].to_numpy()
    m_train_a = step_arr < val_start_step
    m_val_a = (step_arr >= val_start_step) & (step_arr < test_start_step)
    m_test_a = step_arr >= test_start_step

    def _summarize_splits(masks: List[Tuple[str, str, np.ndarray]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for s_name, s_range, s_mask in masks:
            cnt = int(s_mask.sum())
            fc = int(y[s_mask].sum())
            out[s_name] = {
                "step_range": s_range,
                "tx_count": cnt,
                "tx_share_pct": round(100.0 * cnt / n_rows, 2),
                "fraud_count": fc,
                "fraud_share_pct": round(100.0 * fc / max(1, n_fraud), 2),
                "fraud_rate_pct": round(100.0 * fc / max(1, cnt), 4),
            }
        return out

    max_step_val = int(step_arr.max())
    split_stats_a = _summarize_splits([
        ("train", f"1..{val_start_step - 1}", m_train_a),
        ("val", f"{val_start_step}..{test_start_step - 1}", m_val_a),
        ("test", f"{test_start_step}..{max_step_val}", m_test_a),
    ])

    # Option B: Two-Regime Protocol (High-Volume Regime 1..400 split chronologically + Post-Collapse OOT Drift Stream 401..743)
    m_train_b = step_arr <= 280
    m_val_b = (step_arr >= 281) & (step_arr <= 340)
    m_test_b = (step_arr >= 341) & (step_arr <= 400)
    m_oot_b = step_arr >= 401
    split_stats_b = _summarize_splits([
        ("train", "1..280", m_train_b),
        ("val", "281..340", m_val_b),
        ("test_in_regime", "341..400", m_test_b),
        ("oot_drift_stream", f"401..{max_step_val}", m_oot_b),
    ])

    # Regime summary (steps 1..400 vs 401..743)
    m_reg1 = step_arr <= 400
    m_reg2 = step_arr >= 401
    reg1_tx = int(m_reg1.sum())
    reg1_fr = int(y[m_reg1].sum())
    reg2_tx = int(m_reg2.sum())
    reg2_fr = int(y[m_reg2].sum())
    regime_comparison = {
        "regime_1_high_volume": {
            "step_range": "1..400",
            "hours": 400,
            "tx_count": reg1_tx,
            "tx_share_pct": round(100.0 * reg1_tx / n_rows, 2),
            "mean_tx_per_hour": round(reg1_tx / 400.0, 1),
            "fraud_count": reg1_fr,
            "mean_fraud_per_hour": round(reg1_fr / 400.0, 2),
            "fraud_rate_pct": round(100.0 * reg1_fr / max(1, reg1_tx), 4),
        },
        "regime_2_post_collapse": {
            "step_range": f"401..{max_step_val}",
            "hours": max_step_val - 400,
            "tx_count": reg2_tx,
            "tx_share_pct": round(100.0 * reg2_tx / n_rows, 2),
            "mean_tx_per_hour": round(reg2_tx / max(1, max_step_val - 400), 1),
            "fraud_count": reg2_fr,
            "mean_fraud_per_hour": round(reg2_fr / max(1, max_step_val - 400), 2),
            "fraud_rate_pct": round(100.0 * reg2_fr / max(1, reg2_tx), 4),
        },
    }

    # Baseline PSI for both Option A and Option B
    psi_features = ["amount", "oldbalanceOrg", "ip_to_billing_distance_km", "account_age_days",
                    "failed_payment_attempts_24h", "prior_tx_count_24h", "device_age_hours"]
    psi_baseline = {}
    psi_baseline_option_b = {}
    for col in psi_features:
        arr = df[col].astype("float64").to_numpy()
        valid = np.isfinite(arr) & (arr >= 0)
        psi_baseline[col] = {
            "train_vs_val_psi": _compute_psi(arr[m_train_a & valid], arr[m_val_a & valid]),
            "train_vs_test_psi": _compute_psi(arr[m_train_a & valid], arr[m_test_a & valid]),
        }
        psi_baseline_option_b[col] = {
            "train_vs_val_psi": _compute_psi(arr[m_train_b & valid], arr[m_val_b & valid]),
            "train_vs_test_in_regime_psi": _compute_psi(arr[m_train_b & valid], arr[m_test_b & valid]),
            "train_vs_oot_drift_psi": _compute_psi(arr[m_train_b & valid], arr[m_oot_b & valid]),
        }

    # Circadian profile (tx_hour_of_day)
    hour_grp = (
        df.groupby("tx_hour_of_day", observed=False)["isFraud"]
        .agg(tx_count="count", fraud_count="sum")
        .reset_index()
    )
    hour_grp["fraud_rate_pct"] = 100.0 * hour_grp["fraud_count"] / np.maximum(1, hour_grp["tx_count"])
    night_mask = (df["tx_hour_of_day"] >= 0) & (df["tx_hour_of_day"] <= 5)
    night_tx = int(night_mask.sum())
    night_fr = int(y[night_mask.to_numpy()].sum())
    circadian_summary = {
        "night_00_05_tx_count": night_tx,
        "night_00_05_tx_share_pct": round(100.0 * night_tx / n_rows, 2),
        "night_00_05_fraud_count": night_fr,
        "night_00_05_fraud_share_pct": round(100.0 * night_fr / max(1, n_fraud), 2),
        "night_00_05_fraud_rate_pct": round(100.0 * night_fr / max(1, night_tx), 4),
        "day_06_23_tx_count": int(n_rows - night_tx),
        "day_06_23_fraud_count": int(n_fraud - night_fr),
        "day_06_23_fraud_rate_pct": round(100.0 * (n_fraud - night_fr) / max(1, n_rows - night_tx), 4),
    }

    # Repeat entity feasibility for M4 velocity features
    repeat_audit = {}
    for ent in ["nameOrig", "nameDest", "device_id", "customer_id"]:
        vc = df[ent].value_counts(dropna=True)
        repeat_audit[ent] = {
            "unique_entities": int(len(vc)),
            "entities_with_ge_2_tx": int((vc >= 2).sum()),
            "pct_tx_on_repeat_entity": round(100.0 * float(vc[vc >= 2].sum()) / n_rows, 2),
            "max_tx_per_entity": int(vc.max()),
        }

    stage7 = {
        "max_step": max_step_val,
        "regime_comparison": regime_comparison,
        "naive_volume_split_option_a": {
            "val_start_step": val_start_step,
            "test_start_step": test_start_step,
            "splits": split_stats_a,
        },
        "recommended_two_regime_split_option_b": {
            "val_start_step": 281,
            "test_in_regime_start_step": 341,
            "oot_drift_start_step": 401,
            "splits": split_stats_b,
        },
        "psi_drift_baseline": psi_baseline,
        "psi_drift_baseline_option_b": psi_baseline_option_b,
        "repeat_entity_velocity_audit": repeat_audit,
        "circadian_summary": circadian_summary,
        "circadian_peak_fraud_hour": int(hour_grp.loc[hour_grp["fraud_rate_pct"].idxmax(), "tx_hour_of_day"]),
        "circadian_peak_volume_hour": int(hour_grp.loc[hour_grp["tx_count"].idxmax(), "tx_hour_of_day"]),
    }

    # Chart 08: payments and frauds over the month and over the day, on separate axes
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), gridspec_kw={"width_ratios": [2, 1]})
    smooth = step_grp.set_index("step")[["tx_count", "fraud_count"]].rolling(24, min_periods=1).mean()
    for row, (col, hour_col, title, color) in enumerate([
        ("tx_count", "tx_count", "Payments per hour", "#2B6CB0"),
        ("fraud_count", "fraud_count", "Frauds per hour", "#C53030"),
    ]):
        axes[row, 0].plot(smooth.index, smooth[col], color=color, linewidth=1.6)
        axes[row, 0].set(title=f"{title}, 24-hour average", xlabel="Step (hour of the simulation)", ylim=(0, None))
        for start, name in ((1, "Train"), (281, "Val"), (341, "Test"), (401, "Out-of-time")):
            axes[row, 0].axvline(start, color="#718096", linestyle="--", linewidth=0.9)
            axes[row, 0].annotate(name, (start + 4, 0.93), xycoords=("data", "axes fraction"), fontsize=8.5)
        axes[row, 1].bar(hour_grp["tx_hour_of_day"], hour_grp[hour_col], color=color)
        axes[row, 1].set(title=f"{title.split(' per')[0]} by hour of the day", xlabel="Hour of the day")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_08_temporal_dynamics_and_splits.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # STAGE 8: Export Summary JSON & Downstream-Oriented EDA Report (Markdown)
    # =========================================================================
    def _to_json_safe(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                (int(k) if isinstance(k, np.integer) else str(k) if not isinstance(k, (str, int, float, bool, type(None))) else k): _to_json_safe(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [_to_json_safe(v) for v in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    summary: Dict[str, Any] = _to_json_safe({
        "dataset_path": parquet_path,
        "elapsed_seconds": round(time.time() - t0, 2),
        "stage1_integrity": stage1,
        "stage2_imbalance_exposure": stage2,
        "stage3_univariate_outliers": stage3,
        "stage4_bivariate_interactions": stage4,
        "attack_structure": attacks,
        "stage5_leakage_audit": stage5,
        "stage6_correlations_dl_readiness": stage6,
        "stage7_temporal_monitoring": stage7,
    })

    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[save] Wrote EDA summary JSON to {summary_path}")

    write_eda_report(summary, report_path)
    print(f"[done] Complete 8-stage EDA finished in {summary['elapsed_seconds']}s")
    return summary


def _attack_structure(df: pd.DataFrame, y: np.ndarray, base_rate: float) -> Dict[str, Any]:
    """How frauds pair up in raw PaySim, and how fraud concentrates on shared devices."""
    fraud = df.loc[y == 1, ["step", "amount", "type", "customer_id", "device_id"]]
    sizes = fraud.groupby(["step", "amount"])["type"].agg(["size", "nunique"])
    in_pair = int(sizes.loc[(sizes["size"] >= 2) & (sizes["nunique"] == 2), "size"].sum())
    customers = df.groupby("device_id", observed=True)["customer_id"].nunique()
    users = df["device_id"].map(customers).to_numpy()
    rows = []
    for label, low, high in (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5 or more", 5, np.inf)):
        mask = (users >= low) & (users <= high)
        frauds = int(y[mask].sum())
        rows.append({"customers_on_device": label, "tx": int(mask.sum()), "fraud": frauds,
                     "fraud_rate_pct": round(100.0 * frauds / max(1, int(mask.sum())), 4),
                     "lift": round(frauds / max(1, int(mask.sum())) / base_rate, 2)})
    hour = df["step"].to_numpy() % 24
    fraud_by_hour = np.bincount(hour[y == 1], minlength=24)
    return {
        "frauds": int(y.sum()),
        "frauds_sharing_hour_and_amount": in_pair,
        "share_pct": round(100.0 * in_pair / max(1, int(y.sum())), 1),
        "fraud_by_device_users": rows,
        "attacked_customers": int(fraud["customer_id"].nunique()),
        "fraud_per_clock_hour_min_max": [int(fraud_by_hour.min()), int(fraud_by_hour.max())],
    }


def _plot_attack_structure(a: Dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(["Alone", "TRANSFER and CASH_OUT\nin one hour, same amount"],
                 [a["frauds"] - a["frauds_sharing_hour_and_amount"], a["frauds_sharing_hour_and_amount"]], color="#C53030")
    axes[0].set(title="Frauds in raw PaySim", xlabel="Frauds")
    rows = a["fraud_by_device_users"]
    axes[1].bar([r["customers_on_device"] for r in rows], [r["lift"] for r in rows], color="#2F855A")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set(title="Fraud on shared devices (synthetic)", xlabel="Customers seen on the device in the month",
                ylabel="Fraud rate divided by the average")
    for i, r in enumerate(rows):
        axes[1].text(i, r["lift"], f"{r['lift']:.1f}x", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_eda()
