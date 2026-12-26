"""Module 2: Standard, Downstream-Oriented Exploratory Data Analysis (EDA).

Executes an 8-stage audit on the full enriched PaySim Parquet dataset and exports:
  - 8 publication-quality figures in reports/figures/eda_01_*.png .. eda_08_*.png
  - Structured quantitative summary in reports/eda_summary.json
  - Downstream handoff report in docs/eda_report.md (serving Modules 3 through 8)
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
    axes[0].set_title("Stage 1: Data Quality Issues (Missing, Sentinels, Drift)")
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
    axes[1].set_title("Stage 1: Entity & Categorical Cardinality")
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(type_grp))
    bars_cnt = axes[0].bar(x, type_grp["tx_count"], color="#4A5568", alpha=0.85, label="Total Tx")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(type_grp["type"])
    axes[0].set_ylabel("Transaction Count (Log Scale)")
    axes[0].set_title("Stage 2: Volume & Fraud Rate by Transaction Type")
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
    ax2_twin = axes[1].twinx()
    b_dol = axes[1].bar(
        np.arange(len(amt_labels)),
        fraud_dollar_bracket.to_numpy() / 1e9,
        color="#DD6B20",
        alpha=0.8,
        label="Fraud Exposure ($B)",
    )
    ax2_twin.plot(
        np.arange(len(amt_labels)),
        amt_grp["fraud_rate_pct"].to_numpy(),
        color="#9B2C2C",
        marker="o",
        linewidth=2,
        label="Fraud Rate (%)",
    )
    axes[1].set_xticks(np.arange(len(amt_labels)))
    axes[1].set_xticklabels(amt_labels)
    axes[1].set_ylabel("Total Fraud Loss Exposure ($ Billions)", color="#C05621")
    ax2_twin.set_ylabel("Fraud Rate (%)", color="#9B2C2C")
    axes[1].set_title("Stage 2: Fraud Rate & Dollar Exposure by Amount Bracket")
    for idx_b, (bar_v, fr_v) in enumerate(zip(b_dol, amt_grp["fraud_rate_pct"])):
        ax2_twin.text(
            idx_b,
            fr_v + max(amt_grp["fraud_rate_pct"]) * 0.04,
            f"{fr_v:.2f}%",
            ha="center",
            fontsize=8,
            color="#9B2C2C",
        )
    ax2_twin.set_ylim(0, max(amt_grp["fraud_rate_pct"]) * 1.22)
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
        "prior_tx_count_24h",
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
        ("amount", True, "Transaction Amount (log1p)"),
        ("account_age_days", True, "Account Age Days (log1p)"),
        ("ip_to_billing_distance_km", True, "IP-to-Billing Distance km (log1p)"),
        ("time_since_last_tx_hours", True, "Time Since Last Tx Hours (log1p)"),
        ("failed_payment_attempts_24h", False, "Failed Payment Attempts (24h)"),
        ("prior_tx_count_24h", False, "Prior Tx Count (24h)"),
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
    plt.suptitle("Stage 3: Univariate Feature Distributions — Legit vs. Fraud (Valid Values)", y=1.01, fontsize=13)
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
        "prior_tx_count_24h",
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
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1, label="Global Baseline (1.0x)")
    ax.set_xlabel("Risk Lift vs. Global Fraud Rate (x)")
    ax.set_title("Stage 4: Contextual Signal Risk Lift & Fraud Rates")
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
    sns.heatmap(piv1, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Risk Lift (x)"})
    axes[0].set_title("New Device x Shipping Mismatch")
    axes[0].set_xlabel("shipping_billing_mismatch")
    axes[0].set_ylabel("is_new_device")
    axes[0].set_yticklabels(axes[0].get_yticklabels(), rotation=0)

    sns.heatmap(piv2, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1], cbar_kws={"label": "Risk Lift (x)"})
    axes[1].set_title("Amount Bracket x Failed Attempts")
    axes[1].set_xlabel("failed_payment_attempts_24h")
    axes[1].set_ylabel("amount")
    axes[1].set_yticklabels(axes[1].get_yticklabels(), rotation=0)

    sns.heatmap(piv3, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[2], cbar_kws={"label": "Risk Lift (x)"})
    axes[2].set_title("IP Mismatch x Account Age")
    axes[2].set_xlabel("account_age_days")
    axes[2].set_ylabel("ip_billing_mismatch")
    axes[2].set_yticklabels(axes[2].get_yticklabels(), rotation=0)
    plt.suptitle("Stage 4: 2D Feature Interaction Risk Lift Heatmaps (x Global Rate)", y=1.02, fontsize=13)
    plt.subplots_adjust(wspace=0.36)
    plt.savefig(fig_dir / "eda_05_feature_interactions_heatmap.png", bbox_inches="tight")
    plt.close(fig)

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
            "Base Pre-Auth"
            if r["feature"] in ("amount", "oldbalanceOrg", "oldbalanceDest", "is_merchant_dest")
            else "Synthetic Contextual"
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
                "group": "Post-Settlement (Exclude)",
            }
        )
    adf = pd.DataFrame(audit_plot_rows).sort_values("auc", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    palette = {
        "Base Pre-Auth": "#2B6CB0",
        "Synthetic Contextual": "#2F855A",
        "Post-Settlement (Exclude)": "#C53030",
    }
    bars = ax.barh(adf["feature"], adf["auc"], color=[palette[g] for g in adf["group"]])
    ax.axvline(0.50, color="gray", linestyle=":", linewidth=1)
    ax.axvline(0.85, color="#C53030", linestyle="--", linewidth=1.2, label="Anti-Leakage Ceiling (0.85)")
    ax.set_xlim(0.48, 1.02)
    ax.set_xlabel("Directional Single-Feature ROC-AUC")
    ax.set_title("Stage 5: Signal Strength vs. Post-Settlement Leakage Audit")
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
    legend_handles.append(plt.Line2D([0], [0], color="#C53030", linestyle="--", label="Anti-Leakage Ceiling (0.85)"))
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
        "prior_tx_count_24h",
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
        "prior_tx_count_24h",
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
    ax.set_title("Stage 6: Spearman Rank Correlation Matrix (Clean Stratified Sample)")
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
    psi_features = ["amount", "oldbalanceOrg", "ip_to_billing_distance_km", "account_age_days"]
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
    for ent in ["nameOrig", "nameDest", "device_id"]:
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

    # Chart 08: Temporal Dynamics & Recommended Two-Regime Splits
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5))
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1.plot(step_grp["step"], step_grp["tx_count"], color="#2B6CB0", linewidth=1.1, label="Hourly Tx Volume")
    ax1_r.plot(
        step_grp["step"],
        step_grp["fraud_count"].rolling(12, min_periods=1).mean(),
        color="#C53030",
        linewidth=1.5,
        label="Fraud Count (12h MA)",
    )
    ax1.axvline(281, color="#DD6B20", linestyle="--", linewidth=1.8, label="Val Start (step=281)")
    ax1.axvline(341, color="#2F855A", linestyle="--", linewidth=1.8, label="Test In-Regime (step=341)")
    ax1.axvline(401, color="#805AD5", linestyle="-.", linewidth=2.0, label="OOT Drift Stream (step=401)")
    ax1.axvspan(401, max_step_val, color="#805AD5", alpha=0.08, label="Regime 2: Volume Collapse / M7 Drift")
    ax1.set_xlabel("Simulation Step (Hours, 1..743)")
    ax1.set_ylabel("Hourly Transaction Volume", color="#2B6CB0")
    ax1_r.set_ylabel("Hourly Fraud Count (12h Moving Avg)", color="#C53030")
    ax1.set_title("Stage 7: Two-Regime Temporal Dynamics & Recommended Chronological Split Protocol")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, ncol=2)

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    ax2.bar(hour_grp["tx_hour_of_day"], hour_grp["tx_count"] / 1e3, color="#4A5568", alpha=0.72, label="Tx Volume (k)")
    ax2_r.plot(hour_grp["tx_hour_of_day"], hour_grp["fraud_rate_pct"], color="#C53030", marker="o", linewidth=2, label="Fraud Rate (%)")
    ax2.axvspan(-0.5, 5.5, color="#E53E3E", alpha=0.06, label="Late-Night Window (00h–05h)")
    ax2.set_xticks(range(24))
    ax2.set_xlabel("Hour of Day (step % 24)")
    ax2.set_ylabel("Transaction Volume (Thousands)", color="#4A5568")
    ax2_r.set_ylabel("Fraud Rate (%)", color="#C53030")
    ax2.set_title("Stage 7: Circadian Volume Collapse Artifact (00h–05h) vs. Fraud Rate")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5)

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
        "stage5_leakage_audit": stage5,
        "stage6_correlations_dl_readiness": stage6,
        "stage7_temporal_monitoring": stage7,
    })

    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[save] Wrote EDA summary JSON to {summary_path}")

    _write_eda_markdown_report(summary, report_path)
    print(f"[done] Complete 8-stage EDA finished in {summary['elapsed_seconds']}s")
    return summary


def _fmt_cutoff(feature: str, val: float) -> str:
    """Format quantile cutoff cleanly according to feature unit."""
    if feature in ("amount", "oldbalanceOrg"):
        if val >= 1e6:
            return f"${val / 1e6:.2f}M"
        if val >= 1e3:
            return f"${val / 1e3:.1f}k"
        return f"${val:,.0f}"
    if feature == "ip_to_billing_distance_km":
        return f"{val:,.0f} km"
    return f"{val:,.0f}"


def _write_eda_markdown_report(s: Dict[str, Any], report_path: str) -> None:
    """Generate publication-grade English EDA report with full interpretation and Downstream Handoff Matrix."""
    s1 = s["stage1_integrity"]
    s2 = s["stage2_imbalance_exposure"]
    s3 = s["stage3_univariate_outliers"]
    s4 = s["stage4_bivariate_interactions"]
    s5 = s["stage5_leakage_audit"]
    s6 = s["stage6_correlations_dl_readiness"]
    s7 = s["stage7_temporal_monitoring"]

    # Section 1: Univariate descriptive stats table
    uni_rows = "\n".join(
        f"| `{r['feature']}` | {100.0 - r['missing_or_sentinel_pct']:.2f}% | "
        f"{r['min']:,.2f} | {r['median']:,.2f} | {r['mean']:,.2f} | "
        f"{r['p95']:,.2f} | {r['p99']:,.2f} | {r['max']:,.2f} | {r['skewness']:.2f} |"
        for r in s3["univariate_summary"]
    )

    # Zero-amount audit details
    za = s1["amount_le_zero_audit"]
    za_types = ", ".join(
        f"{row['type']}: {row['count']} ({row['fraud_count']} fraud)"
        for row in za["by_type"]
    )

    # Section 3: Type breakdown
    type_rows = "\n".join(
        f"| `{r['type']}` | {r['tx_count']:,} | {100.0 * r['tx_count'] / s1['n_rows']:.2f}% | "
        f"{r['fraud_count']:,} | {r['fraud_rate_pct']:.4f}% | ${r['fraud_amount']:,.2f} |"
        for r in s2["by_type"]
    )

    # Section 4: Quantile-subcolumn HTML table
    piv_html_rows = "\n".join(
        f"""    <tr>
      <td><code>{r['feature']}</code></td>
      <td>{_fmt_cutoff(r['feature'], r['p95_cutoff'])} / {_fmt_cutoff(r['feature'], r['p99_cutoff'])}</td>
      <td>{r['lt_p95_fraud_rate_pct']:.4f}%</td><td>{r['lt_p95_lift']:.2f}x</td>
      <td>{r['p95_p99_fraud_rate_pct']:.4f}%</td><td>{r['p95_p99_lift']:.2f}x</td>
      <td><b>{r['gt_p99_fraud_rate_pct']:.4f}%</b></td><td><b>{r['gt_p99_lift']:.2f}x</b></td>
    </tr>"""
        for r in s3["outlier_vs_fraud_pivoted"]
    )

    # Section 5: Categorical & bucket risk lift table (exclude high-cardinality countries from main summary; summarize countries separately)
    cat_feats = [
        "channel_clean",
        "browser_family",
        "is_new_device",
        "shipping_billing_mismatch",
        "ip_billing_mismatch",
        "is_night_tx",
        "account_age_bucket",
        "failed_attempts_bucket",
        "ip_distance_bucket",
    ]
    cat_rows = "\n".join(
        f"| `{r['feature']}` | `{r['subgroup']}` | {r['count']:,} ({r['share_pct']:.2f}%) | "
        f"{r['fraud_count']:,} | {r['fraud_rate_pct']:.4f}% | **{r['risk_lift']:.2f}x** |"
        for r in s4["bivariate_risk_lift"]
        if r["feature"] in cat_feats
    )

    # Global vs Conditional (TRANSFER + CASH_OUT) side-by-side table
    cond_lookup = {r["feature"]: r for r in s4["conditional_high_risk_audit"]}
    hr_sum = s4["conditional_high_risk_summary"]
    global_vs_cond_rows = []
    for r in sorted(s4["statistical_predictive_audit"], key=lambda x: x["roc_auc_directional"], reverse=True):
        c = cond_lookup.get(r["feature"])
        c_auc = f"{c['cond_roc_auc_directional']:.4f}" if c else "N/A (constant)"
        c_ap = f"{c['cond_sample_auc_pr']:.4f}" if c else "N/A"
        c_iv = f"{c['cond_information_value']:.4f}" if c else "N/A"
        global_vs_cond_rows.append(
            f"| `{r['feature']}` | {r['roc_auc_directional']:.4f} | {r['sample_auc_pr']:.4f} | "
            f"{r['information_value']:.4f} | {r['ks_stat']:.4f} | {c_auc} | {c_ap} | {c_iv} |"
        )
    stat_comp_rows = "\n".join(global_vs_cond_rows)

    # Extract key interaction lift values for narrative citation
    piv_dev_ship = s4["interaction_lifts"]["new_device_x_shipping_mismatch"]
    dev1_ship1_lift = piv_dev_ship.get("1", {}).get("1", piv_dev_ship.get(1, {}).get(1, "N/A"))
    piv_amt_fail = s4["interaction_lifts"]["amount_x_failed_attempts"]
    amt_high_fail4_lift = piv_amt_fail.get(">=4", {}).get(">500k", "N/A")
    piv_ip_age = s4["interaction_lifts"]["ip_mismatch_x_account_age"]
    ip1_age0_7_lift = piv_ip_age.get("0-7d", {}).get("1", piv_ip_age.get("0-7d", {}).get(1, "N/A"))
    ip0_age0_7_lift = piv_ip_age.get("0-7d", {}).get("0", piv_ip_age.get("0-7d", {}).get(0, "N/A"))

    def _pair(table, outer, inner):
        cells = s4["interaction_lifts"][table]
        row = next(v for k, v in cells.items() if str(k) == outer)
        return next(v for k, v in row.items() if str(k) == inner)

    dev1_ship0_lift = _pair("new_device_x_shipping_mismatch", "0", "1")
    dev0_ship1_lift = _pair("new_device_x_shipping_mismatch", "1", "0")
    amt_high_fail0_lift = _pair("amount_x_failed_attempts", "0", ">500k")
    ip0_age7_30_lift = _pair("ip_mismatch_x_account_age", "7-30d", "0")
    ip1_age7_30_lift = _pair("ip_mismatch_x_account_age", "7-30d", "1")
    synthetic = {
        "account_age_days", "is_new_device", "shipping_billing_mismatch", "ip_billing_mismatch",
        "ip_to_billing_distance_km", "failed_payment_attempts_24h", "prior_tx_count_24h", "time_since_last_tx_hours",
    }
    synth_auc = [r["roc_auc_directional"] for r in s4["statistical_predictive_audit"] if r["feature"] in synthetic]

    # Lookup specific subgroup lifts for Executive Summary
    lift_map = {(r["feature"], r["subgroup"]): r for r in s4["bivariate_risk_lift"]}
    age_0_7 = lift_map.get(("account_age_bucket", "0-7d"), {})
    fail_ge4 = lift_map.get(("failed_attempts_bucket", ">=4"), {})
    new_dev = lift_map.get(("is_new_device", "1_new_device"), {})
    ip_mm = lift_map.get(("ip_billing_mismatch", "1_mismatch"), {})
    amt_gt_p99 = next(
        r for r in s3["outlier_vs_fraud_pivoted"] if r["feature"] == "amount"
    )
    oldbal_piv = next(
        r for r in s3["outlier_vs_fraud_pivoted"] if r["feature"] == "oldbalanceOrg"
    )

    # Section 7: Collinear pairs clean table
    if s6["high_collinearity_pairs_abs_ge_0_80"]:
        collinear_table = "\n".join(
            f"| `{p['f1']}` | `{p['f2']}` | {p['spearman_r']:.4f} | Excluded post-settlement (`newbalanceDest`) in real-time API |"
            for p in s6["high_collinearity_pairs_abs_ge_0_80"]
        )
    else:
        collinear_table = "| None | — | — | No pairs with |r| >= 0.80 |"

    dl_emb_rows = "\n".join(
        f"| `{r['column']}` | {r['cleaned_cardinality']} | {r['vocab_size_with_unk']} | {r['recommended_emb_dim']} |"
        for r in s6["dl_tabular_resnet_spec"]["categorical_embeddings"]
    )
    dl_cont_rows = "\n".join(
        f"| `{r['column']}` | {r['skewness']:.2f} | `{r['recommended_transform']}` |"
        for r in s6["dl_tabular_resnet_spec"]["continuous_preprocessing"]
    )

    # Section 8: Regimes, Option A vs Option B splits, PSI, repeat entities
    reg1 = s7["regime_comparison"]["regime_1_high_volume"]
    reg2 = s7["regime_comparison"]["regime_2_post_collapse"]
    circ = s7["circadian_summary"]

    opt_a_rows = "\n".join(
        f"| `Option A` | `{name.upper()}` | {info['step_range']} | {info['tx_count']:,} ({info['tx_share_pct']}%) | "
        f"{info['fraud_count']:,} ({info['fraud_share_pct']}%) | {info['fraud_rate_pct']:.4f}% |"
        for name, info in s7["naive_volume_split_option_a"]["splits"].items()
    )
    opt_b_rows = "\n".join(
        f"| `Option B (Recommended)` | `{name.upper()}` | {info['step_range']} | {info['tx_count']:,} ({info['tx_share_pct']}%) | "
        f"{info['fraud_count']:,} ({info['fraud_share_pct']}%) | {info['fraud_rate_pct']:.4f}% |"
        for name, info in s7["recommended_two_regime_split_option_b"]["splits"].items()
    )
    psi_b_rows = "\n".join(
        f"| `{col}` | {vals['train_vs_val_psi']:.5f} | {vals['train_vs_test_in_regime_psi']:.5f} | {vals['train_vs_oot_drift_psi']:.5f} |"
        for col, vals in s7["psi_drift_baseline_option_b"].items()
    )
    repeat_rows = "\n".join(
        f"| `{ent}` | {vals['unique_entities']:,} | {vals['entities_with_ge_2_tx']:,} | {vals['pct_tx_on_repeat_entity']}% | {vals['max_tx_per_entity']:,} |"
        for ent, vals in s7["repeat_entity_velocity_audit"].items()
    )

    err_auc_val = next(
        (r["roc_auc_directional"] for r in s5["post_settlement_audit"] if "errorBalanceOrig" in r["feature"]),
        0.0,
    )
    by_type_map = {r["type"]: r for r in s2["by_type"]}
    tr_info = by_type_map.get("TRANSFER", {})
    co_info = by_type_map.get("CASH_OUT", {})

    ip_uni = next(r for r in s3["univariate_summary"] if r["feature"] == "ip_to_billing_distance_km")
    amt_uni = next(r for r in s3["univariate_summary"] if r["feature"] == "amount")
    oldbal_dest_uni = next(r for r in s3["univariate_summary"] if r["feature"] == "oldbalanceDest")
    tsl_uni = next(r for r in s3["univariate_summary"] if r["feature"] == "time_since_last_tx_hours")
    ip_dist_piv = next(r for r in s3["outlier_vs_fraud_pivoted"] if r["feature"] == "ip_to_billing_distance_km")

    md = f"""# Exploratory Data Analysis (EDA) Report & Downstream Engineering Specification

**Project:** Real-Time Payment Fraud Detection for an E-Commerce Platform  
**Dataset:** `paysim_enriched.parquet` — **{s1['n_rows']:,} transactions × {s1['n_cols']} columns** ({s1['memory_mb']} MB in RAM) across **743 hourly steps (30 days)**  
**Global Target Balance:** **{s2['fraud_count']:,} Fraud ({s2['global_fraud_rate_pct']:.4f}%)** vs. **{s2['legit_count']:,} Legitimate** (Imbalance Ratio **1 : {s2['imbalance_ratio']:,.1f}**)  
**Total Financial Exposure:** **${s2['fraud_volume_usd']:,.2f}** fraudulent volume (**{s2['fraud_volume_share_pct']:.4f}%** of ${s2['total_volume_usd']:,.2f} total platform volume)

---

## 0. Executive Summary (Key Findings)

1. **Extreme Class Imbalance Coupled with Asymmetric Dollar Exposure:** Fraud accounts for only **{s2['global_fraud_rate_pct']:.4f}%** of transactions (`1 : {s2['imbalance_ratio']:,.1f}`), yet represents **{s2['fraud_volume_share_pct']:.4f}%** of gross payment value (**${s2['fraud_volume_usd']:,.2f}**), with median fraudulent order size of **${s2['fraud_amount_quantiles']['median']:,.2f}** and mean of **${s2['fraud_amount_quantiles']['mean']:,.2f}**. Consequently, accuracy is uninformative; model selection and thresholding must rely on **AUC-PR**, **Recall @ FPR <= 1%**, and **dollar-weighted expected cost**.
2. **100% Structural Concentration in Two Transaction Mechanisms:** Every single fraudulent transaction in the dataset occurs in **`TRANSFER`** ({tr_info.get('fraud_count', 0):,} frauds, {tr_info.get('fraud_rate_pct', 0):.4f}% rate) and **`CASH_OUT`** ({co_info.get('fraud_count', 0):,} frauds, {co_info.get('fraud_rate_pct', 0):.4f}% rate). The remaining three types (`PAYMENT`, `CASH_IN`, `DEBIT`) comprise **{hr_sum['zero_fraud_types_tx_count']:,} rows ({hr_sum['zero_fraud_types_share_pct']:.2f}%)** with **zero observed fraud**. Conditional analysis inside the `{hr_sum['tx_count']:,}` high-risk `TRANSFER + CASH_OUT` segment raises the baseline fraud rate to **{hr_sum['conditional_fraud_rate_pct']:.4f}%** (`1 : {hr_sum['conditional_imbalance_ratio']:,.1f}`).
3. **High-Value Tail Outliers & Zero-Amount Records Are Fraud Signals, Not Noise:** Transactions above the 99th percentile of `amount` carry a **{amt_gt_p99['gt_p99_lift']:.2f}x** fraud risk lift (**{amt_gt_p99['gt_p99_fraud_rate_pct']:.4f}%**), while all **{za['total_count']}** records with `amount <= 0` are confirmed **{za['fraud_rate_pct']:.1f}%** fraudulent (`{za_types}`). Dropping outliers or zero-amount rows during cleaning would directly discard real fraud.
4. **Two Critical Data Traps Uncovered (Post-Settlement Leakage & Temporal Regime Shift):**
   - *Post-settlement leakage:* `isFlaggedFraud` catches only **{s5['isFlaggedFraud_confusion_matrix']['tp_flagged_and_fraud']}/{s2['fraud_count']:,}** frauds, whereas `newbalanceOrig`/`newbalanceDest` (and derived `errorBalanceOrig`, AUC **{err_auc_val:.4f}**) encode post-settlement outcomes unavailable at pre-authorization checkout. Both must be excluded from real-time inference.
   - *Two-regime temporal collapse:* After `step 400`, legitimate hourly volume collapses from **{reg1['mean_tx_per_hour']:,.0f} tx/hr** (`step 1..400`) to **{reg2['mean_tx_per_hour']:,.0f} tx/hr** (`step 401..{s7['max_step']}`), raising the fraud rate **{reg2['fraud_rate_pct'] / reg1['fraud_rate_pct']:.1f}x** (`{reg1['fraud_rate_pct']:.4f}%` $\\rightarrow$ `{reg2['fraud_rate_pct']:.4f}%`) while the features in section 8.3 keep almost the same distribution (`PSI < 0.03`). A naive 70/15/15 split therefore introduces severe label-prior shift between Validation and Test.
5. **Synthetic Signals Are Weak on Purpose:** The v2 generator gives single synthetic columns a directional ROC-AUC between **{min(synth_auc):.2f}** and **{max(synth_auc):.2f}**, so the model cannot simply learn the team's assumptions. `oldbalanceOrg` is stronger but **not monotonic** (AUC `0.81`, yet `{oldbal_piv['gt_p99_lift']:.2f}x` lift above `p99`), which favours trees and neural networks over a linear model. The largest combined lift is `amount > 500k × failed_attempts >= 4` at **{amt_high_fail4_lift}x**.
6. **Velocity & Deep Learning Readiness:** Raw `nameOrig` repeats in only **{s7['repeat_entity_velocity_audit']['nameOrig']['pct_tx_on_repeat_entity']}%** of transactions, whereas `device_id` (**{s7['repeat_entity_velocity_audit']['device_id']['pct_tx_on_repeat_entity']}%**) and `nameDest` (**{s7['repeat_entity_velocity_audit']['nameDest']['pct_tx_on_repeat_entity']}%**) support rich historical velocity engineering in Module 4. Exact embedding dimensions and heavy-tail `log1p + RobustScaler` specifications are established for the Module 5 PyTorch Tabular ResNet branch.

---

## 1. Dataset Overview & Descriptive Profile

### 1.1 Business & Structural Taxonomy
This dataset merges the PaySim mobile/e-commerce payment simulation log (11 base columns across 30 simulated days, `step = 1..743`) with 15 Faker-seeded and domain-engineered behavioral/contextual features (26 columns total). From a real-time production risk perspective, columns partition into four strict operational roles:

| Operational Role | Columns | Real-Time Pre-Auth Availability | Downstream Policy |
| --- | --- | --- | --- |
| **Base Pre-Auth Transaction & Balance** | `step`, `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest` | Yes (at checkout) | Core numeric/categorical inputs |
| **Synthetic Contextual & Behavioral** | `account_age_days`, `device_id`, `is_new_device`, `browser_family`, `channel`, `billing_country`, `shipping_country`, `shipping_billing_mismatch`, `ip_country`, `ip_to_billing_distance_km`, `failed_payment_attempts_24h`, `prior_tx_count_24h`, `time_since_last_tx_hours`, `tx_hour_of_day`, `is_night_tx` | Yes (session & pre-auth history) | Core contextual features + velocity keys |
| **Entity Identifiers** | `nameOrig`, `nameDest` | Yes (lookup keys) | Drop raw IDs; engineer `is_merchant_dest` & historical `nameDest`/`device_id` velocity |
| **Post-Settlement & Legacy Target/Rules** | `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`, `isFraud` (target) | **No** (post-tx / target) | Exclude `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest` from real-time API |

### 1.2 Global Univariate Descriptive Statistics (All Numeric Features, Valid Non-Sentinel Values)

| Feature | Valid % | Min | Median | Mean | p95 | p99 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{uni_rows}

**Interpretation:** Monetary and spatial variables exhibit extreme positive skewness (`amount` skewness = **{amt_uni['skewness']:.2f}**, `oldbalanceDest` = **{oldbal_dest_uni['skewness']:.2f}**, `time_since_last_tx_hours` = **{tsl_uni['skewness']:.2f}**, `ip_to_billing_distance_km` = **{ip_uni['skewness']:.2f}**). Mean `amount` (**${amt_uni['mean']:,.2f}**) is **{amt_uni['mean'] / amt_uni['median']:.1f}x** its median (**${amt_uni['median']:,.2f}**), and mean `ip_to_billing_distance_km` (**{ip_uni['mean']:,.2f} km**) is **{ip_uni['mean'] / ip_uni['median']:.1f}x** its median (**{ip_uni['median']:,.2f} km**) due to domestic vs. cross-border bimodality. Linear and neural models (Logistic Regression and **Tabular ResNet**) therefore require `log1p` compression plus `RobustScaler` in Module 4, whereas tree ensembles remain scale-invariant.

---

## 2. Stage 1 — Data Integrity, Telemetry Imperfections & Zero-Amount Audit

- **Exact Duplicates:** **{s1['exact_duplicate_rows']:,}** duplicate rows across all 26 columns.
- **Controlled Upstream Telemetry Missingness:** `ip_country` and `ip_to_billing_distance_km` share **{s1['missing_values'].get('ip_country', {}).get('count', 0):,} missing values ({s1['missing_values'].get('ip_country', {}).get('pct', 0):.3f}%)** representing GeoIP lookup timeouts; `browser_family` has **{s1['missing_values'].get('browser_family', {}).get('count', 0):,} missing values ({s1['missing_values'].get('browser_family', {}).get('pct', 0):.3f}%)** representing privacy-blocked user agents.
- **Sentinels & Category Formatting Drift:** `account_age_days < 0` (`-1.0` sentinel) occurs in **{s1['sentinel_and_noise_counts']['account_age_negative']:,}** rows; `ip_to_billing_distance_km < 0` (`-999.0` sentinel) occurs in **{s1['sentinel_and_noise_counts']['ip_distance_negative']:,}** rows; non-canonical `channel` casing/whitespace (`'Web'`, `'MOBILE_APP'`, `'mobile_web '`) affects **{s1['sentinel_and_noise_counts']['channel_noncanonical']:,}** rows (`7` raw unique values collapsing cleanly to `3` canonical channels).
- **Critical Finding — Zero-Amount Audit (`amount <= 0`):** Exactly **{za['total_count']}** rows have `amount == 0.00` ({za_types}). **100% ({za['fraud_count']}/{za['total_count']}) of zero-amount transactions are confirmed fraudulent `CASH_OUT` records** (a known PaySim artifact of drained/cancelled fraud attempts).
- **Entity Cardinality (`nameDest`):** Out of **{s1['n_rows']:,}** transactions, **{s1['nameDest_prefix_breakdown']['customer_C']:,}** target `C*` customer accounts and **{s1['nameDest_prefix_breakdown']['merchant_M']:,}** target `M*` merchants, with **0 frauds** targeting `M*` merchants.

![Stage 1 Data Quality](../reports/figures/eda_01_data_quality_missing_invalid.png)

**Downstream Implication (Module 3):** Cleaning must normalize `channel`, convert negative sentinels to `NaN` *before* Train-median imputation, preserve explicit missingness flags (`is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`), and **retain** `amount == 0` rows rather than filtering `amount <= 0`.

---

## 3. Stage 2 — Target Imbalance, Transaction-Type Concentration & Financial Exposure

| Type | Transactions | Share of Volume | Fraud Count | Fraud Rate | Fraud Dollar Volume ($) |
| --- | ---: | ---: | ---: | ---: | ---: |
{type_rows}

- **Fraud Amount Quantiles ($):** `p10` = **${s2['fraud_amount_quantiles']['p10']:,.2f}**, `p25` = **${s2['fraud_amount_quantiles']['p25']:,.2f}**, `Median` = **${s2['fraud_amount_quantiles']['median']:,.2f}**, `Mean` = **${s2['fraud_amount_quantiles']['mean']:,.2f}**, `p75` = **${s2['fraud_amount_quantiles']['p75']:,.2f}**, `p90` = **${s2['fraud_amount_quantiles']['p90']:,.2f}**, `p95` = **${s2['fraud_amount_quantiles']['p95']:,.2f}**, `p99` = **${s2['fraud_amount_quantiles']['p99']:,.2f}**, `Max` = **${s2['fraud_amount_quantiles']['max']:,.2f}**.

![Stage 2 Imbalance and Type Exposure](../reports/figures/eda_02_imbalance_and_type_exposure.png)

**Interpretation (What $\\rightarrow$ Why $\\rightarrow$ So What):**  
While `CASH_OUT` and `TRANSFER` split total fraud counts nearly evenly (`4,116` vs. `4,097`), `TRANSFER` has more than **4x higher fraud density** (`0.7688%` vs. `0.1840%`) because PaySim models account takeover via a two-step *transfer-then-cash-out* laundering chain. Furthermore, the right panel of Figure 2 demonstrates that transactions **above \$1M** represent the majority of total platform fraud dollar exposure (**> \$10B**) and carry a **2.07%** fraud rate — **16x** the global baseline. This heavy-tailed financial exposure directly motivates Module 5's asymmetric cost matrix: missing one high-value fraud (`amount + \$25` chargeback) dwarfs the `\$4` manual review cost or `\$15` false-decline friction cost, justifying a **3-tier policy (`Auto-Approve` / `Manual Review` / `Auto-Block`)** and prioritizing high-dollar alerts in the analyst review queue.

---

## 4. Stage 3 — Univariate Distributions, Heavy Tails & Quantile-Subcolumn Outlier Audit

To test whether statistical outliers represent data errors or high-risk fraud behavior, we partition valid records into three empirical quantile regimes (`< p95`, `p95–p99`, `> p99`) across key risk variables:

<table>
  <thead>
    <tr>
      <th rowspan="2">Feature</th>
      <th rowspan="2">p95 / p99 Cutoff</th>
      <th colspan="2">&lt; p95 (Bulk 95%)</th>
      <th colspan="2">p95 – p99 (Upper 4%)</th>
      <th colspan="2">&gt; p99 (Extreme Top 1%)</th>
    </tr>
    <tr>
      <th>Fraud Rate</th><th>Lift</th>
      <th>Fraud Rate</th><th>Lift</th>
      <th>Fraud Rate</th><th>Lift</th>
    </tr>
  </thead>
  <tbody>
{piv_html_rows}
  </tbody>
</table>

![Stage 3 Univariate Distributions](../reports/figures/eda_03_univariate_distributions_skew.png)

**Interpretation (What $\\rightarrow$ Why $\\rightarrow$ So What):**  
1. **Tail Risk Concentration (`amount`, `ip_to_billing_distance_km`, `failed_payment_attempts_24h`):** Moving from the bulk 95% to the top 1% (`> p99`) raises fraud risk **{amt_gt_p99['gt_p99_lift']:.2f}x** for `amount`, **{ip_dist_piv['gt_p99_lift']:.2f}x** (`{ip_dist_piv['p95_p99_lift']:.2f}x` in `p95–p99`) for `ip_to_billing_distance_km`, and **{next(r['gt_p99_lift'] for r in s3['outlier_vs_fraud_pivoted'] if r['feature'] == 'failed_payment_attempts_24h'):.2f}x** for `failed_payment_attempts_24h` (reflecting card-testing retries and proxy/cross-border attacks). **Module 3 must keep all extreme values** and expose them via `log1p` transformations and tail flags (`is_extreme_amount`).
2. **The Non-Monotonic `oldbalanceOrg` Paradox:** Although `oldbalanceOrg` achieves the highest global single-feature ROC-AUC (`0.8112` in Stage 4), its fraud lift **drops below baseline (`{oldbal_piv['gt_p99_lift']:.2f}x`) above `p99`** (`> $16.03M`) while peaking in `p95–p99` (`{oldbal_piv['p95_p99_lift']:.2f}x`). This occurs because most legitimate PaySim transfers have zero or tiny originating balances, whereas fraud targets mid-to-high active balances below the mega-account tier (`p99`). This **non-monotonic U-shaped behavior** explains why linear models (Logistic Regression) underfit without spline/bucket features, whereas GBDT and **Tabular ResNet** naturally capture such thresholds.

---

## 5. Stage 4 — Bivariate Fraud Patterns, Conditional Risk-Segment EDA & 2D Interactions

### 5.1 Categorical & Contextual Risk Signal Breakdown (Full 6.36M Dataset)
| Feature | Subgroup | Transactions (% Share) | Fraud Count | Fraud Rate | Risk Lift |
| --- | --- | ---: | ---: | ---: | ---: |
{cat_rows}

**Interpretation of Contextual Drivers:**  
- **New-Account & Velocity Signals:** Accounts aged `7–30d` carry **{lift_map.get(('account_age_bucket', '7-30d'), {}).get('risk_lift', 'N/A')}x** lift. Newer accounts (`0–7d`) show only **{age_0_7.get('risk_lift', 'N/A')}x** risk lift (`{age_0_7.get('fraud_rate_pct', 0):.4f}%` fraud rate) while still representing `{age_0_7.get('share_pct', 0):.2f}%` of traffic (`{age_0_7.get('count', 0) - age_0_7.get('fraud_count', 0):,}` legitimate orders). High failed payment attempts (`>= 4` in 24h) signal card-testing bursts with **{fail_ge4.get('risk_lift', 'N/A')}x** lift, and `is_new_device=1` carries **{new_dev.get('risk_lift', 'N/A')}x** lift.
- **Session & GeoIP Signals:** `Other_Headless` browser user-agents (`{lift_map.get(('browser_family', 'Other_Headless'), {}).get('risk_lift', 'N/A')}x` lift) and `ip_billing_mismatch=1` (**{ip_mm.get('risk_lift', 'N/A')}x** lift) reflect automated scripts and VPN/cross-border attacker sessions. Note that missing GeoIP (`ip_billing_mismatch = MISSING`) tracks close to baseline (`{lift_map.get(('ip_billing_mismatch', 'MISSING'), {}).get('risk_lift', 'N/A')}x`), confirming non-leaking lookup timeouts.

![Stage 4 Bivariate Risk Lift](../reports/figures/eda_04_bivariate_risk_lift.png)

### 5.2 Global vs. High-Risk Segment (`TRANSFER + CASH_OUT`) Statistical Predictive Audit
Because `PAYMENT`, `CASH_IN`, and `DEBIT` contain **0 frauds** (`{hr_sum['zero_fraud_types_share_pct']:.2f}%` of rows), evaluating single-feature strength solely on the full dataset can overstate balance/type discriminability. Below we compare **Global** predictive power (500k stratified sample) against **Conditional** predictive power strictly within **`TRANSFER + CASH_OUT`** (`{hr_sum['tx_count']:,}` rows, `{hr_sum['conditional_fraud_rate_pct']:.4f}%` fraud rate):

| Feature | Global ROC-AUC | Global Sample AUC-PR | Global IV | Global KS | Cond. (`TRANSFER+CASH_OUT`) ROC-AUC | Cond. Sample AUC-PR | Cond. IV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{stat_comp_rows}

**Key Insight:** Restricting to `TRANSFER + CASH_OUT` preserves the strong ranking of `oldbalanceOrg` (`0.81+` $\\rightarrow$ even sharper within active cash-out/transfer flows), `amount`, and all synthetic behavioral features (`account_age_days`, `prior_tx_count_24h`, `failed_payment_attempts_24h`), while `is_merchant_dest` drops out (since `M*` merchants only appear in `PAYMENT`). This confirms our contextual signals genuinely separate fraud *within* the hardest high-risk transactions rather than merely acting as proxies for `type`.

### 5.3 Multi-Dimensional Feature Interactions (2D Risk Lift Heatmaps)

![Stage 4 2D Interactions](../reports/figures/eda_05_feature_interactions_heatmap.png)

**What the heatmaps show:** the signals multiply. None of the pairs is much riskier than the product of its two parts.
1. **`is_new_device × shipping_billing_mismatch`:** A new device alone has **{dev1_ship0_lift}x** lift and an address mismatch alone **{dev0_ship1_lift}x**. Together they reach **{dev1_ship1_lift}x**, which is still too weak for a blocking rule.
2. **`amount × failed_payment_attempts_24h`:** Payments above 500k have **{amt_high_fail0_lift}x** lift without failed attempts and **{amt_high_fail4_lift}x** with four or more. Below 10k the lift stays under 1x, whatever the number of attempts.
3. **`ip_billing_mismatch × account_age_days`:** Accounts aged 7 to 30 days carry the most risk (**{ip0_age7_30_lift}x** with a matching IP, **{ip1_age7_30_lift}x** with a foreign IP). The youngest accounts (`0–7d`) are close to average (**{ip0_age0_7_lift}x** and **{ip1_age0_7_lift}x**), because most of them are genuine new customers.

---

## 6. Stage 5 — Leakage & PaySim Post-Settlement Audit

- **Legacy Rule `isFlaggedFraud`:** Confusion matrix on 6.36M rows yields **TP = {s5['isFlaggedFraud_confusion_matrix']['tp_flagged_and_fraud']}**, **FP = {s5['isFlaggedFraud_confusion_matrix']['fp_flagged_and_legit']}**, **FN = {s5['isFlaggedFraud_confusion_matrix']['fn_unflagged_and_fraud']:,}** (`0.19%` recall). **Policy:** Drop immediately to avoid legacy-rule dependency.
- **Post-Settlement Balance Leakage (`newbalanceOrig`, `newbalanceDest`):**
  - When `oldbalanceOrg > 0` and `newbalanceOrig == 0` (`{s5['orig_drained_audit']['drained_count']:,}` transactions), the fraud rate jumps to **{s5['orig_drained_audit']['drained_fraud_rate_pct']:.4f}%** (**{s5['orig_drained_audit']['drained_risk_lift']}x** vs. `{s5['orig_drained_audit']['not_drained_fraud_rate_pct']:.4f}%` when not drained).
  - Deriving `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg` yields an artificial single-feature ROC-AUC of **{err_auc_val:.4f}** (`IV = 5.37`). In real-time checkout (Module 6 API), post-transaction balances do **not exist** prior to authorization. **Policy:** Exclude `newbalanceOrig`, `newbalanceDest`, and any derived `errorBalance*` features from all production real-time models (optionally logging an offline post-settlement ablation in Module 5 solely for academic comparison).
- **Anti-Leakage Guardrail:** All 15 synthetic contextual/derived variables stay strictly below the `0.85` single-feature ROC-AUC ceiling (Figure 6).

![Stage 5 Leakage Audit](../reports/figures/eda_06_leakage_and_signal_audit.png)

---

## 7. Stage 6 — Multicollinearity & Deep Learning (`Tabular ResNet`) Representation Readiness

### 7.1 Spearman Rank Correlation & Collinearity Audit
| Feature 1 | Feature 2 | Spearman r | Downstream Handling |
| --- | --- | ---: | --- |
{collinear_table}

Among all pre-authorization features, **no pair exceeds `|Spearman r| >= 0.80`** (the strongest legitimate link is `ip_billing_mismatch` vs. `ip_to_billing_distance_km` at `r = 0.45`), indicating low redundancy across the behavioral and monetary feature space.

![Stage 6 Correlation Matrix](../reports/figures/eda_07_correlation_matrix.png)

### 7.2 PyTorch `Tabular ResNet` Specification (Module 5 DL Branch)
To represent the Deep Learning branch cleanly without bloating deployment memory, Module 5 will implement a **Tabular ResNet with Entity Embeddings** (`src/models/tabular_resnet.py`, exportable to ONNX Runtime for Module 6):

| Categorical Feature | Cleaned Cardinality | Vocab Size (`+UNK`) | Recommended `emb_dim` |
| --- | ---: | ---: | ---: |
{dl_emb_rows}

| Continuous Feature | Observed Skewness | Preprocessing Schedule (`Module 4`) |
| --- | ---: | --- |
{dl_cont_rows}

- **Imbalance Loss Calibration:** With global imbalance `1 : {s6['dl_tabular_resnet_spec']['imbalance_pos_weight_hint']}`, Focal Loss (`gamma = 2.0`, `alpha` tuned on Validation around `0.75–0.90` vs. `BCEWithLogitsLoss(pos_weight)` baseline) will be benchmarked against unweighted training + post-hoc calibration.

---

## 8. Stage 7 — Temporal Dynamics, Two-Regime Shift & Monitoring Drift Baseline

### 8.1 Two-Regime Structural Shift & Circadian Artifact
![Stage 7 Temporal Dynamics and Splits](../reports/figures/eda_08_temporal_dynamics_and_splits.png)

1. **Two-Regime Volume Collapse (`step 1..400` vs. `401..{s7['max_step']}`):**
   - **Regime 1 (`step 1..400`, High-Volume Steady Operations):** **{reg1['tx_count']:,} transactions ({reg1['tx_share_pct']}%)**, averaging **{reg1['mean_tx_per_hour']:,.0f} tx/hr** and **{reg1['mean_fraud_per_hour']:.2f} frauds/hr** (fraud rate = **{reg1['fraud_rate_pct']:.4f}%**).
   - **Regime 2 (`step 401..{s7['max_step']}`, Post-Collapse Sparse Volume):** **{reg2['tx_count']:,} transactions ({reg2['tx_share_pct']}%)**, a **{reg1['mean_tx_per_hour'] / reg2['mean_tx_per_hour']:.1f}x** fall in traffic to **{reg2['mean_tx_per_hour']:,.0f} tx/hr**, while fraud agents persist at **{reg2['mean_fraud_per_hour']:.2f} frauds/hr** (apparent fraud rate spikes to **{reg2['fraud_rate_pct']:.4f}%**).
2. **Circadian Volume Artifact (`00h–05h`):** Hours `00:00–05:59` account for only **{circ['night_00_05_tx_share_pct']}%** of transaction volume ({circ['night_00_05_tx_count']:,} rows) yet contain **{circ['night_00_05_fraud_share_pct']}%** of frauds (`{circ['night_00_05_fraud_count']:,}` cases, apparent rate **{circ['night_00_05_fraud_rate_pct']:.4f}%** vs. `{circ['day_06_23_fraud_rate_pct']:.4f}%` daytime) because simulated legitimate shoppers pause overnight. **Risk Policy Caution (Module 8):** Do *not* auto-block late-night orders purely on `is_night_tx`; instead combine `is_night_tx` with behavioral risk scores or apply mild Step-up OTP.

### 8.2 Chronological Split Comparison: Why Option B Replaces Naive 70/15/15 (Option A)

| Protocol | Split | Step Range | Transactions (% Vol) | Fraud Count (% Frauds) | Fraud Rate |
| --- | --- | --- | ---: | ---: | ---: |
{opt_a_rows}
{opt_b_rows}

- **Why Option A Fails Calibration:** Under naive 70/15/15 (`val_start = {s7['naive_volume_split_option_a']['val_start_step']}`, `test_start = {s7['naive_volume_split_option_a']['test_start_step']}`), `TEST` straddles Regime 2, causing fraud prevalence to jump **7.2x** (`0.0586%` $\\rightarrow$ `0.4196%`) even though feature distributions hardly move. Thresholds (`tau_review`, `tau_block`) tuned on `VAL` would be systematically miscalibrated on `TEST`.
- **Why Option B (Recommended) Solves Both Modeling & Monitoring:** Training (`1..280`), Validation (`281..340`), and In-Regime Test (`341..400`) all evaluate strictly forward in time under comparable operating traffic, while **`step 401..743` (`OOT_DRIFT_STREAM`) becomes a realistic production monitoring & prior-shift stress test for Module 7 (Evidently)**!

### 8.3 Entity Repeat Feasibility & Baseline PSI Drift (Option B Reference = `Train 1..280`)

| Entity Key | Unique Entities | Entities with >= 2 Tx | % Tx on Repeat Entity | Max Tx / Entity |
| --- | ---: | ---: | ---: | ---: |
{repeat_rows}

| Drift-Monitored Feature | Train vs. Val PSI | Train vs. Test In-Regime PSI | Train vs. OOT Drift Stream PSI |
| --- | ---: | ---: | ---: |
{psi_b_rows}

All baseline covariate PSI values remain far below the `0.10` warning threshold (`< 0.03`), meaning Module 7 must monitor **both covariate PSI and prediction/prior-shift drift** (rolling predicted fraud rate & review-queue volume) to catch regime collapses like `step > 400`.

---

## 9. Stage 8 — Downstream Engineering Handoff Matrix (Modules 3–8)

| Downstream Module | Concrete Decisions & Specifications Grounded in EDA |
| --- | --- |
| **Module 3 — Data Cleaning** | 1. Normalize `channel` (`strip().lower()` $\\rightarrow$ 3 canonical values).<br>2. Replace negative sentinels (`account_age_days < 0`, `ip_to_billing_distance_km < 0`) with `NaN` and preserve explicit flags (`is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`).<br>3. Impute numeric nulls via **Train-fit median**; categorical nulls via `'Unknown'`.<br>4. **Retain** `amount == 0` rows (100% fraud) and extreme `> p99` tail outliers (high fraud lift).<br>5. Drop `isFlaggedFraud` and exclude `newbalanceOrig`/`newbalanceDest` from real-time features. |
| **Module 4 — Feature Engineering & Imbalance** | 1. Apply **Option B Temporal Split** (`Train: 1..280`, `Val: 281..340`, `Test_In_Regime: 341..400`, `OOT_Drift_Stream: 401..743`).<br>2. Engineer leakage-free expanding/rolling historical velocity & aggregation features keyed on `device_id` ({s7['repeat_entity_velocity_audit']['device_id']['pct_tx_on_repeat_entity']}% repeat) and `nameDest` (64.44% repeat) — **never** rely on `nameOrig` alone (0.29% repeat).<br>3. Leave out exact-drain ratios such as `amount / (oldbalanceOrg + 1)`, which copy a simulator shortcut. Add `is_merchant_dest`, `log1p` transforms, and key 2D interactions (`is_new_device * shipping_mismatch`, `failed_attempts * log_amount`, `ip_mismatch / (account_age + 1)`).<br>4. Dual preprocessing: Tree pipeline vs. Linear/DL (`log1p + RobustScaler` + Entity Embeddings).<br>5. Benchmark Class Weights / Focal Loss vs. Controlled Undersampling vs. SMOTE strictly on `Train`. |
| **Module 5 — Modeling (ML + Tabular ResNet DL)** | 1. Benchmark 4 model families: Logistic Regression, Random Forest, XGBoost / LightGBM, and **PyTorch Tabular ResNet (Entity Embeddings + Focal Loss)**.<br>2. Evaluate with **AUC-PR** (primary), `Recall @ FPR <= 1%`, Brier Score, Latency (ms/tx), and **Total Business Cost**.<br>3. Calibrate probabilities on `Val` (Isotonic / Platt) and optimize 2 cost thresholds (`tau_review`, `tau_block`) for 3-tier decisioning. |
| **Module 6 — Real-Time Deployment** | 1. FastAPI `/predict` accepts strictly pre-authorization transaction + session telemetry and serves the XGBoost and **Tabular ResNet (ONNX Runtime)** blend.<br>2. Streamlit Fraud Analyst Queue ranks `MANUAL_REVIEW` cases by Expected Dollar Risk (`fraud_prob * amount`). |
| **Module 7 — Model Monitoring** | 1. Compare rolling windows from `OOT_DRIFT_STREAM` (`step 401..743`) + synthetic drift scenario against `Train` reference in Evidently.<br>2. Define retrain triggers across **Covariate PSI (`> 0.20`)**, **Prediction/Prior Drift (`review_rate > 5%`)**, and **Rolling Performance (`AUC-PR drop > 5%` or `FPR > 1.5%`)**. |
| **Module 8 — Risk Policy & Final Report** | Combine model probabilities with high-lift interpretable rules (`failed_attempts >= 4 & amount > 500k`, `new_device & shipping_mismatch`, `TRANSFER/CASH_OUT` balance-drain ratio) into Step-up OTP, Manual Review, and Auto-Block playbooks while avoiding naive night-time blocking. |
"""
    Path(report_path).write_text(md, encoding="utf-8")
    print(f"[save] Wrote publication-grade English EDA report to {report_path}")


if __name__ == "__main__":
    run_eda()
