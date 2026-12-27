"""Module 4 (Part 1): Strictly Causal Feature Engineering & Dual Preprocessing.

Computes past-only (step <= t - 1) entity velocity features across chronological
splits, pre-authorization balance ratios, high-lift 2D interactions, and fits
dual preprocessing artifacts (for Trees vs. Linear/TabularResNet DL) strictly on Train.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    ARTIFACTS_DIR,
    DATA_VERSION,
    PROCESSED_DATA_DIR,
    SPLIT_NAMES,
)
from src.features.history import amount_ratio, cap_device_age

CATEGORICAL_COLS: List[str] = [
    "type",
    "channel",
    "browser_family",
    "billing_country",
    "shipping_country",
    "ip_country",
]

LOG1P_COLS: List[str] = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "account_age_days",
    "ip_to_billing_distance_km",
    "failed_payment_attempts_24h",
    "prior_tx_count_24h",
    "time_since_last_tx_hours",
    "prior_tx_count_1h",
    "device_age_hours",
    "cust_hist_tx_count",
    "cust_hist_amount_mean",
    "cust_amount_ratio_to_hist",
    "dev_other_customers",
    "dev_hist_tx_count",
    "dev_hist_amount_mean",
    "dev_amount_ratio_to_hist",
    "dest_hist_tx_count",
    "dest_hist_amount_mean",
    "failed_attempts_x_log_amount",
    "velocity_burst_score",
]

NUMERIC_FEATURE_COLS: List[str] = [
    # Base & cleaned contextual continuous/binary
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "account_age_days",
    "is_new_device",
    "shipping_billing_mismatch",
    "ip_to_billing_distance_km",
    "failed_payment_attempts_24h",
    "prior_tx_count_24h",
    "time_since_last_tx_hours",
    "tx_hour_of_day",
    "is_night_tx",
    "is_missing_geoip",
    "is_missing_browser",
    "is_missing_age_sentinel",
    "is_first_customer_tx",
    "prior_tx_count_1h",
    "device_age_hours",
    # History of the customer, the device and the recipient, from earlier hours only
    "cust_hist_tx_count",
    "cust_hist_amount_mean",
    "cust_amount_ratio_to_hist",
    "dev_other_customers",
    "dev_hist_tx_count",
    "dev_hist_amount_mean",
    "dev_amount_ratio_to_hist",
    "dev_tx_prev_step",
    "dest_hist_tx_count",
    "dest_hist_amount_mean",
    "dest_is_new_counterparty",
    "is_merchant_dest",
    # Pre-auth financial & balance signals (excluding PaySim exact-drain shortcuts)
    "is_zero_oldbalance_org",
    "is_zero_oldbalance_dest",
    "is_zero_amount",
    "is_extreme_amount",
    "is_high_risk_type",
    # Contextual, cyclic & high-lift 2D interaction signals
    "ip_billing_mismatch",
    "shipping_country_mismatch",
    "new_device_x_shipping_mismatch",
    "failed_attempts_x_log_amount",
    "ip_mismatch_div_account_age",
    "velocity_burst_score",
    "hour_sin",
    "hour_cos",
]


def _compute_past_only_entity_stats(
    keys_df: pd.DataFrame, entity_col: str, prefix: str, include_prev_step: bool
) -> pd.DataFrame:
    """Compute strictly past-only (step <= t - 1) cumulative stats per entity."""
    agg = (
        keys_df.groupby([entity_col, "step"], sort=True, observed=False)["amount"]
        .agg(step_cnt="count", step_sum="sum")
        .reset_index()
    )
    agg = agg.sort_values([entity_col, "step"], kind="mergesort")
    grp = agg.groupby(entity_col, sort=False)

    cum_cnt = grp["step_cnt"].cumsum()
    cum_sum = grp["step_sum"].cumsum()
    hist_cnt = (cum_cnt - agg["step_cnt"]).astype(np.float32)
    hist_sum = (cum_sum - agg["step_sum"]).astype(np.float64)
    hist_mean = np.where(hist_cnt > 0, hist_sum / np.maximum(hist_cnt, 1.0), 0.0).astype(
        np.float32
    )

    out_cols: Dict[str, Any] = {
        entity_col: agg[entity_col],
        "step": agg["step"],
        f"{prefix}_hist_tx_count": hist_cnt,
        f"{prefix}_hist_amount_mean": hist_mean,
    }
    if include_prev_step:
        prev_step = grp["step"].shift(1)
        prev_cnt = grp["step_cnt"].shift(1).fillna(0)
        out_cols[f"{prefix}_tx_prev_step"] = np.where(
            prev_step == (agg["step"] - 1), prev_cnt, 0
        ).astype(np.float32)

    stat_df = pd.DataFrame(out_cols)
    merged = keys_df[[entity_col, "step"]].merge(
        stat_df, on=[entity_col, "step"], how="left"
    )
    return merged.drop(columns=[entity_col, "step"])


def _count_other_customers(keys: pd.DataFrame) -> np.ndarray:
    """Other customers seen on the device in earlier hours (step <= t - 1). Finds devices used on many accounts."""
    pairs = keys.groupby(["device_id", "customer_id"], sort=False)["step"].min().reset_index(name="pair_step")
    joins = pairs.groupby(["device_id", "pair_step"]).size().rename("n").reset_index().sort_values(["device_id", "pair_step"])
    joins["before"] = joins.groupby("device_id")["n"].cumsum()
    # Only devices with two or more customers can have a non-zero count
    many = pairs["device_id"].value_counts()
    busy = keys["device_id"].isin(many.index[many > 1]).to_numpy()
    out = np.zeros(len(keys), dtype=np.float32)
    rows = keys.loc[busy].assign(position=np.flatnonzero(busy)).merge(pairs, on=["device_id", "customer_id"])
    rows["asof"] = rows["step"].astype(np.int64) - 1
    joins["asof"] = joins["pair_step"].astype(np.int64)
    rows = pd.merge_asof(rows.sort_values("asof"), joins[["device_id", "asof", "before"]].sort_values("asof"),
                         on="asof", by="device_id")
    seen = rows["before"].fillna(0).to_numpy() - (rows["pair_step"] < rows["step"]).to_numpy()
    out[rows["position"].to_numpy()] = seen
    return out


def transform_for_dl_continuous(
    df: pd.DataFrame, scaler: RobustScaler, feature_spec: Dict[str, Any]
) -> np.ndarray:
    """Apply log1p to heavy-tail continuous features, RobustScaler, and [-10, 10] clip."""
    num_cols: List[str] = feature_spec["numeric_cols"]
    log1p_set = set(feature_spec["log1p_cols"])
    arr = df[num_cols].to_numpy(dtype=np.float32, copy=True)
    for j, col in enumerate(num_cols):
        if col in log1p_set:
            arr[:, j] = np.log1p(np.clip(arr[:, j], 0.0, None))
    scaled = scaler.transform(arr).astype(np.float32)
    return np.clip(scaled, -10.0, 10.0)


def encode_categorical_indices(
    df: pd.DataFrame, feature_spec: Dict[str, Any]
) -> np.ndarray:
    """Map categorical strings to integer IDs using Train-fit vocab (+UNK index)."""
    cat_cols: List[str] = feature_spec["categorical_cols"]
    vocabs: Dict[str, Dict[str, int]] = feature_spec["categorical_vocabs"]
    out = np.empty((len(df), len(cat_cols)), dtype=np.int64)
    for j, col in enumerate(cat_cols):
        vocab = vocabs[col]
        unk_id = len(vocab)
        out[:, j] = df[col].astype(str).map(vocab).fillna(unk_id).astype(np.int64).to_numpy()
    return out


def build_features(
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Load cleaned splits, build causal features, fit dual preprocessors on Train, and persist."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    art_p.mkdir(parents=True, exist_ok=True)

    print("[m4-feat] Loading cleaned chronological splits...")
    frames = []
    for name in SPLIT_NAMES:
        part = pd.read_parquet(proc_p / f"{name}_clean.parquet")
        part["_split_name"] = name
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    del frames

    # 1. Strictly past-only entity velocity features across chronological timeline
    print("[m4-feat] Computing customer, device and recipient history from earlier hours...")
    cust_stats = _compute_past_only_entity_stats(
        df[["customer_id", "step", "amount"]], "customer_id", "cust", include_prev_step=False
    )
    for col in ("cust_hist_tx_count", "cust_hist_amount_mean"):
        df[col] = cust_stats[col].to_numpy()
    df["cust_amount_ratio_to_hist"] = amount_ratio(df["amount"], df["cust_hist_amount_mean"], df["cust_hist_tx_count"])
    del cust_stats
    df["device_age_hours"] = cap_device_age(df["device_age_hours"])
    df["dev_other_customers"] = _count_other_customers(df[["device_id", "customer_id", "step"]])
    dev_stats = _compute_past_only_entity_stats(
        df[["device_id", "step", "amount"]], "device_id", "dev", include_prev_step=True
    )
    dest_stats = _compute_past_only_entity_stats(
        df[["nameDest", "step", "amount"]], "nameDest", "dest", include_prev_step=False
    )

    df["dev_hist_tx_count"] = dev_stats["dev_hist_tx_count"].to_numpy()
    df["dev_hist_amount_mean"] = dev_stats["dev_hist_amount_mean"].to_numpy()
    df["dev_tx_prev_step"] = dev_stats["dev_tx_prev_step"].to_numpy()
    df["dev_amount_ratio_to_hist"] = amount_ratio(df["amount"], df["dev_hist_amount_mean"], df["dev_hist_tx_count"])
    del dev_stats

    df["dest_hist_tx_count"] = dest_stats["dest_hist_tx_count"].to_numpy()
    df["dest_hist_amount_mean"] = dest_stats["dest_hist_amount_mean"].to_numpy()
    df["dest_is_new_counterparty"] = (df["dest_hist_tx_count"] == 0).astype(np.int8)
    df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(np.int8)
    del dest_stats

    # 2. Pre-authorization financial & balance features
    amt = df["amount"].to_numpy(dtype=np.float64)
    old_org = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(dtype=np.float64)

    train_mask = (df["_split_name"] == "train").to_numpy()
    train_p99_amount = float(np.quantile(amt[train_mask], 0.99))

    df["is_zero_oldbalance_org"] = (old_org == 0.0).astype(np.int8)
    df["is_zero_oldbalance_dest"] = (old_dest == 0.0).astype(np.int8)
    df["is_zero_amount"] = (amt == 0.0).astype(np.int8)
    df["is_extreme_amount"] = (amt > train_p99_amount).astype(np.int8)
    df["is_high_risk_type"] = df["type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.int8)

    # 3. Contextual, cyclic & high-lift 2D interactions
    ip_mm = (
        (df["ip_country"] != "Unknown") & (df["ip_country"] != df["billing_country"])
    ).astype(np.int8)
    df["ip_billing_mismatch"] = ip_mm
    df["shipping_country_mismatch"] = (
        df["shipping_country"] != df["billing_country"]
    ).astype(np.int8)
    df["new_device_x_shipping_mismatch"] = (
        df["is_new_device"].to_numpy(dtype=np.int8)
        * df["shipping_billing_mismatch"].to_numpy(dtype=np.int8)
    ).astype(np.int8)
    df["failed_attempts_x_log_amount"] = (
        df["failed_payment_attempts_24h"].to_numpy(dtype=np.float32)
        * np.log1p(amt).astype(np.float32)
    ).astype(np.float32)
    df["ip_mismatch_div_account_age"] = (
        ip_mm.to_numpy(dtype=np.float32)
        / (df["account_age_days"].to_numpy(dtype=np.float32) + 1.0)
    ).astype(np.float32)
    df["velocity_burst_score"] = (
        (df["prior_tx_count_24h"].to_numpy(dtype=np.float32) + 1.0)
        / (df["time_since_last_tx_hours"].to_numpy(dtype=np.float32) + 0.5)
    ).astype(np.float32)
    hour_rad = 2.0 * np.pi * (df["tx_hour_of_day"].to_numpy(dtype=np.float32) / 24.0)
    df["hour_sin"] = np.sin(hour_rad).astype(np.float32)
    df["hour_cos"] = np.cos(hour_rad).astype(np.float32)

    # Drop raw entity IDs (never fed directly to models)
    drop_id_cols = [c for c in ["nameOrig", "nameDest", "device_id", "customer_id"] if c in df.columns]
    df = df.drop(columns=drop_id_cols)

    # Downcast float64 monetary cols slightly? Keep 'amount' float64 for exact cost calculation; cast others to float32
    for c in ["oldbalanceOrg", "oldbalanceDest"]:
        df[c] = df[c].astype(np.float32)

    # 4. Fit Dual Preprocessing Artifacts STRICTLY on Train
    print("[m4-feat] Fitting categorical vocabularies, RobustScaler, and OneHotEncoder on Train...")
    train_df = df.loc[df["_split_name"] == "train"]

    cat_vocabs: Dict[str, Dict[str, int]] = {}
    emb_dims: Dict[str, Dict[str, int]] = {}
    for col in CATEGORICAL_COLS:
        uniq = sorted(train_df[col].astype(str).unique().tolist())
        cat_vocabs[col] = {val: idx for idx, val in enumerate(uniq)}
        n_cat = len(uniq)
        emb_dim = min(16, max(4, int(round(1.6 * (n_cat ** 0.56)))))
        emb_dims[col] = {
            "cardinality": n_cat,
            "vocab_size_with_unk": n_cat + 1,
            "emb_dim": emb_dim,
        }

    feature_spec: Dict[str, Any] = {
        "data_version": DATA_VERSION,
        "all_candidate_numeric_cols": list(NUMERIC_FEATURE_COLS),
        "numeric_cols": list(NUMERIC_FEATURE_COLS),
        "log1p_cols": LOG1P_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categorical_vocabs": cat_vocabs,
        "dl_embedding_spec": emb_dims,
        "train_p99_amount_cutoff": round(train_p99_amount, 4),
        "total_model_features": len(NUMERIC_FEATURE_COLS) + len(CATEGORICAL_COLS),
        "excluded_leakage_and_id_cols": [
            "isFlaggedFraud",
            "newbalanceOrig",
            "newbalanceDest",
            "nameOrig",
            "nameDest",
            "device_id",
            "customer_id",
        ],
        "excluded_paysim_simulator_shortcuts": {
            "columns": [
                "is_exact_balance_drain_attempt",
                "amount_to_oldbalance_org_ratio",
                "is_amount_gt_oldbalance_org",
            ],
            "reason": (
                "PaySim simulator hard-codes amount == oldbalanceOrg on 99.04% of frauds vs 0.0008% of legit "
                "(single-feature AUC-PR=0.978), causing degenerate AUC-PR=0.99999. Dropped so models learn "
                "realistic multi-signal behavioral and financial patterns."
            ),
        },
    }

    # Fit RobustScaler on Train continuous features (post-log1p for heavy-tail cols)
    log1p_set = set(LOG1P_COLS)
    train_num = train_df[NUMERIC_FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
    for j, col in enumerate(NUMERIC_FEATURE_COLS):
        if col in log1p_set:
            train_num[:, j] = np.log1p(np.clip(train_num[:, j], 0.0, None))
    scaler = RobustScaler()
    scaler.fit(train_num)
    del train_num

    # Fit OneHotEncoder on Train categoricals
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(train_df[CATEGORICAL_COLS].astype(str))
    feature_spec["linear_ohe_feature_names"] = (
        NUMERIC_FEATURE_COLS + ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    )

    (art_p / "feature_spec.json").write_text(
        json.dumps(feature_spec, indent=2), encoding="utf-8"
    )
    joblib.dump(scaler, art_p / "dl_scaler.joblib")
    joblib.dump(ohe, art_p / "linear_ohe.joblib")

    # 5. Save feature-engineered Parquets per split
    keep_cols = ["step", "isFraud"] + NUMERIC_FEATURE_COLS + CATEGORICAL_COLS
    split_sizes: Dict[str, Any] = {}
    for name in SPLIT_NAMES:
        sub = df.loc[df["_split_name"] == name, keep_cols].copy()
        for c in CATEGORICAL_COLS:
            sub[c] = sub[c].astype("string")
        if int(sub.isna().sum().sum()) != 0:
            raise AssertionError(f"NaNs detected in {name}_features!")
        out_pq = proc_p / f"{name}_features.parquet"
        sub.to_parquet(out_pq, index=False, compression="snappy")
        split_sizes[name] = {
            "rows": int(len(sub)),
            "fraud_count": int((sub["isFraud"] == 1).sum()),
            "parquet_mb": round(out_pq.stat().st_size / 1e6, 2),
        }
        print(
            f"[m4-feat] Saved {name}_features.parquet: {len(sub):,} rows x {sub.shape[1]} cols "
            f"({split_sizes[name]['parquet_mb']} MB)"
        )

    elapsed = round(time.time() - t0, 2)
    print(f"[m4-feat] Feature engineering & preprocessors finished in {elapsed}s")
    return {
        "elapsed_seconds": elapsed,
        "feature_spec": feature_spec,
        "splits": split_sizes,
    }


if __name__ == "__main__":
    build_features()
