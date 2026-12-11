"""Module 1: Generate realistic contextual & behavioral synthetic features for PaySim.

Combines the base Kaggle Online Payments Fraud Detection Dataset (PaySim) with
Faker-seeded identity/device/browser pools and vectorized business-logic
simulations across three overlapping fraud archetypes:
  1. New-Account Fraud (~40%)
  2. Account Takeover of Established Accounts (~40%)
  3. Velocity / Card-Testing (~20%)

Also injects small, documented upstream telemetry imperfections (missing GeoIP,
missing user-agent, casing drift in channel, sentinel -1/-999 values) so Module 2
(EDA Audit) and Module 3 (Data Cleaning) operate on realistic production noise.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import (
    COUNTRY_METADATA,
    ENRICHED_DATA_PATH,
    FRAUD_COUNTRY_TILT,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SYNTHETIC_SUMMARY_PATH,
)


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized Haversine great-circle distance in kilometers."""
    r_earth = 6371.0088
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_earth * c


def _build_device_pools(
    seed: int, n_general: int = 350_000, n_shared: int = 6_000
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic hashed device fingerprint pools using Faker (with deterministic fallback)."""
    tokens: List[str] = []
    used_faker = False
    try:
        from faker import Faker

        fake = Faker()
        Faker.seed(seed)
        # Seed diverse user agents & UUID fragments via Faker, then expand deterministically
        ua_seeds = [fake.user_agent() for _ in range(500)]
        uuid_seeds = [fake.uuid4() for _ in range(500)]
        used_faker = True
    except Exception:
        ua_seeds = [f"UA_Fallback_{i}" for i in range(500)]
        uuid_seeds = [f"UUID_Fallback_{i}" for i in range(500)]

    total_needed = n_general + n_shared
    rng = np.random.default_rng(seed)
    salt_ints = rng.integers(0, 2**63 - 1, size=total_needed, dtype=np.int64)
    for idx in range(total_needed):
        raw = f"{ua_seeds[idx % 500]}|{uuid_seeds[idx % 500]}|{salt_ints[idx]}|{idx}"
        digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=5).hexdigest().upper()
        tokens.append(f"DEV_{digest}")

    arr = np.array(tokens, dtype=object)
    print(f"[device_pool] Built {total_needed:,} device IDs (used_faker={used_faker})")
    return arr[:n_general], arr[n_general:]


def generate_enriched_dataset(
    raw_path: str = RAW_DATA_PATH,
    out_path: str = ENRICHED_DATA_PATH,
    summary_path: str = SYNTHETIC_SUMMARY_PATH,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Load PaySim raw CSV, enrich with synthetic features, validate anti-leakage, and save."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    dtypes = {
        "step": "int32",
        "type": "string",
        "amount": "float64",
        "nameOrig": "string",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "nameDest": "string",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    print(f"[load] Reading raw PaySim CSV from {raw_path}...")
    df = pd.read_csv(raw_path, dtype=dtypes)
    n_rows = len(df)
    print(f"[load] Loaded {n_rows:,} rows x {df.shape[1]} columns in {time.time() - t0:.1f}s")

    is_fraud = df["isFraud"].to_numpy() == 1
    n_fraud = int(is_fraud.sum())
    n_legit = n_rows - n_fraud
    fraud_idx = np.flatnonzero(is_fraud)
    legit_idx = np.flatnonzero(~is_fraud)

    # Assign fraud archetypes: 0 = New-Account (~40%), 1 = Account Takeover (~40%), 2 = Velocity/Card-Testing (~20%)
    fraud_archetype = rng.choice(
        np.array([0, 1, 2], dtype=np.int8),
        size=n_fraud,
        p=[0.40, 0.40, 0.20],
    )

    # 1. account_age_days (float32) — realistic 2-component legit mixture + 3 fraud archetypes
    account_age = np.empty(n_rows, dtype=np.float32)
    legit_new_mask = rng.random(n_legit) < 0.035
    n_legit_new = int(legit_new_mask.sum())
    l_age = np.empty(n_legit, dtype=np.float32)
    l_age[legit_new_mask] = np.clip(
        rng.exponential(scale=5.0, size=n_legit_new), 0.1, 30.0
    ).astype(np.float32)
    l_age[~legit_new_mask] = np.clip(
        rng.lognormal(mean=5.15, sigma=1.02, size=n_legit - n_legit_new), 1.0, 2500.0
    ).astype(np.float32)
    account_age[legit_idx] = l_age

    f_age = np.empty(n_fraud, dtype=np.float32)
    m_new = fraud_archetype == 0
    m_ato = fraud_archetype == 1
    m_vel = fraud_archetype == 2
    f_age[m_new] = np.clip(rng.lognormal(mean=2.0, sigma=1.05, size=m_new.sum()), 0.1, 1500.0)
    f_age[m_ato] = np.clip(rng.lognormal(mean=5.0, sigma=1.05, size=m_ato.sum()), 0.5, 2500.0)
    f_age[m_vel] = np.clip(rng.lognormal(mean=3.5, sigma=1.10, size=m_vel.sum()), 0.2, 2000.0)
    account_age[fraud_idx] = f_age

    # 2. device_id (str) & 3. is_new_device (int8)
    general_pool, shared_pool = _build_device_pools(seed=seed)
    device_id = np.empty(n_rows, dtype=object)

    # Legit: ~94% individual/general pool, ~6% shared/household/corporate pool
    legit_shared_mask = rng.random(n_legit) < 0.06
    n_l_shared = int(legit_shared_mask.sum())
    l_devs = np.empty(n_legit, dtype=object)
    l_devs[~legit_shared_mask] = general_pool[
        rng.integers(0, len(general_pool), size=n_legit - n_l_shared)
    ]
    # Heavy-head sampling within shared pool
    l_devs[legit_shared_mask] = shared_pool[
        np.minimum(len(shared_pool) - 1, rng.geometric(p=0.002, size=n_l_shared) - 1)
    ]
    device_id[legit_idx] = l_devs

    # Fraud: ~74% general pool, ~26% shared/emulator pool (moderate fraud-ring reuse)
    fraud_shared_mask = rng.random(n_fraud) < 0.26
    n_f_shared = int(fraud_shared_mask.sum())
    f_devs = np.empty(n_fraud, dtype=object)
    f_devs[~fraud_shared_mask] = general_pool[
        rng.integers(0, len(general_pool), size=n_fraud - n_f_shared)
    ]
    f_devs[fraud_shared_mask] = shared_pool[
        np.minimum(len(shared_pool) - 1, rng.geometric(p=0.004, size=n_f_shared) - 1)
    ]
    device_id[fraud_idx] = f_devs

    is_new_device = np.zeros(n_rows, dtype=np.int8)
    is_new_device[legit_idx] = (rng.random(n_legit) < 0.14).astype(np.int8)
    f_new_dev_prob = np.where(m_ato, 0.62, np.where(m_new, 0.42, 0.34))
    is_new_device[fraud_idx] = (rng.random(n_fraud) < f_new_dev_prob).astype(np.int8)

    # 4. browser_family & 5. channel
    browsers = np.array(
        ["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless"],
        dtype=object,
    )
    browser_p_legit = [0.44, 0.24, 0.16, 0.08, 0.06, 0.02]
    browser_p_fraud = [0.35, 0.15, 0.23, 0.07, 0.07, 0.13]
    browser_family = np.empty(n_rows, dtype=object)
    browser_family[legit_idx] = rng.choice(browsers, size=n_legit, p=browser_p_legit)
    browser_family[fraud_idx] = rng.choice(browsers, size=n_fraud, p=browser_p_fraud)

    channels = np.array(["mobile_app", "web", "mobile_web"], dtype=object)
    channel = np.empty(n_rows, dtype=object)
    channel[legit_idx] = rng.choice(channels, size=n_legit, p=[0.50, 0.32, 0.18])
    channel[fraud_idx] = rng.choice(channels, size=n_fraud, p=[0.30, 0.44, 0.26])

    # 6. billing_country, 7. shipping_country, 8. shipping_billing_mismatch
    countries = np.array(list(COUNTRY_METADATA.keys()), dtype=object)
    c_weights_legit = np.array([COUNTRY_METADATA[c][1] for c in countries], dtype=np.float64)
    c_weights_legit /= c_weights_legit.sum()
    c_weights_fraud = np.array([FRAUD_COUNTRY_TILT[c] for c in countries], dtype=np.float64)
    c_weights_fraud /= c_weights_fraud.sum()

    country_to_idx = {c: i for i, c in enumerate(countries)}
    lats = np.array([COUNTRY_METADATA[c][2] for c in countries], dtype=np.float64)
    lons = np.array([COUNTRY_METADATA[c][3] for c in countries], dtype=np.float64)

    billing_idx = np.empty(n_rows, dtype=np.int16)
    billing_idx[legit_idx] = rng.choice(len(countries), size=n_legit, p=c_weights_legit)
    billing_idx[fraud_idx] = rng.choice(len(countries), size=n_fraud, p=c_weights_legit)

    # Shipping matches billing ~94% legit, ~72% fraud
    shipping_idx = billing_idx.copy()
    legit_ship_diff = rng.random(n_legit) < 0.06
    fraud_ship_diff = rng.random(n_fraud) < 0.28
    shipping_idx[legit_idx[legit_ship_diff]] = rng.choice(
        len(countries), size=int(legit_ship_diff.sum()), p=c_weights_legit
    )
    shipping_idx[fraud_idx[fraud_ship_diff]] = rng.choice(
        len(countries), size=int(fraud_ship_diff.sum()), p=c_weights_fraud
    )

    country_mismatch = shipping_idx != billing_idx
    # Domestic billing vs shipping address mismatch (gift/office vs mule drop address)
    domestic_mismatch = np.zeros(n_rows, dtype=bool)
    domestic_mismatch[legit_idx] = rng.random(n_legit) < 0.08
    domestic_mismatch[fraud_idx] = rng.random(n_fraud) < 0.26
    shipping_billing_mismatch = (country_mismatch | domestic_mismatch).astype(np.int8)

    # 9. ip_country & 10. ip_to_billing_distance_km
    ip_idx = billing_idx.copy()
    legit_ip_diff = rng.random(n_legit) < 0.08
    fraud_ip_diff = rng.random(n_fraud) < 0.35
    ip_idx[legit_idx[legit_ip_diff]] = rng.choice(
        len(countries), size=int(legit_ip_diff.sum()), p=c_weights_legit
    )
    ip_idx[fraud_idx[fraud_ip_diff]] = rng.choice(
        len(countries), size=int(fraud_ip_diff.sum()), p=c_weights_fraud
    )

    base_dist = _haversine_km(
        lats[ip_idx], lons[ip_idx], lats[billing_idx], lons[billing_idx]
    )
    same_country_ip = ip_idx == billing_idx
    jitter = np.where(
        same_country_ip,
        np.clip(rng.lognormal(mean=3.3, sigma=1.05, size=n_rows), 1.0, 450.0),
        np.clip(rng.normal(loc=0.0, scale=180.0, size=n_rows), -350.0, 350.0),
    )
    ip_distance_km = np.clip(base_dist + jitter, 1.0, 19500.0).astype(np.float32)

    billing_country = countries[billing_idx]
    shipping_country = countries[shipping_idx]
    ip_country = countries[ip_idx]

    # 11. failed_payment_attempts_24h (int16)
    failed_attempts = np.zeros(n_rows, dtype=np.int16)
    legit_has_fail = rng.random(n_legit) < 0.17
    l_fails = np.zeros(n_legit, dtype=np.int16)
    l_fails[legit_has_fail] = np.clip(
        1 + rng.poisson(lam=0.85, size=int(legit_has_fail.sum())), 1, 12
    ).astype(np.int16)
    failed_attempts[legit_idx] = l_fails

    f_has_fail_prob = np.where(m_vel, 0.68, np.where(m_ato, 0.42, 0.45))
    fraud_has_fail = rng.random(n_fraud) < f_has_fail_prob
    f_fails = np.zeros(n_fraud, dtype=np.int16)
    f_lam = np.where(m_vel[fraud_has_fail], 3.2, 1.6)
    f_fails[fraud_has_fail] = np.clip(
        1 + rng.poisson(lam=f_lam), 1, 20
    ).astype(np.int16)
    failed_attempts[fraud_idx] = f_fails

    # 12. prior_tx_count_24h (int16) & time_since_last_tx_hours (float32)
    prior_tx_24h = np.zeros(n_rows, dtype=np.int16)
    prior_tx_24h[legit_idx] = np.clip(rng.poisson(lam=0.55, size=n_legit), 0, 25).astype(np.int16)
    f_prior_lam = np.where(m_vel, 3.1, np.where(m_new, 1.4, 0.9))
    prior_tx_24h[fraud_idx] = np.clip(rng.poisson(lam=f_prior_lam), 0, 30).astype(np.int16)

    time_since_last = np.empty(n_rows, dtype=np.float32)
    time_since_last[legit_idx] = np.clip(
        rng.lognormal(mean=3.5, sigma=1.4, size=n_legit), 0.05, 2160.0
    ).astype(np.float32)
    f_tsl = np.empty(n_fraud, dtype=np.float32)
    f_tsl[m_vel] = np.clip(rng.lognormal(mean=0.9, sigma=1.1, size=m_vel.sum()), 0.02, 720.0)
    f_tsl[m_new] = np.clip(rng.lognormal(mean=1.8, sigma=1.2, size=m_new.sum()), 0.03, 720.0)
    f_tsl[m_ato] = np.clip(rng.lognormal(mean=3.8, sigma=1.5, size=m_ato.sum()), 0.05, 2160.0)
    time_since_last[fraud_idx] = f_tsl

    # 13. tx_hour_of_day & is_night_tx
    tx_hour = (df["step"].to_numpy() % 24).astype(np.int8)
    is_night = ((tx_hour >= 0) & (tx_hour <= 5)).astype(np.int8)

    # Assemble DataFrame
    df["account_age_days"] = account_age
    df["device_id"] = pd.Series(device_id, dtype="string")
    df["is_new_device"] = is_new_device
    df["browser_family"] = pd.Series(browser_family, dtype="string")
    df["channel"] = pd.Series(channel, dtype="string")
    df["billing_country"] = pd.Series(billing_country, dtype="string")
    df["shipping_country"] = pd.Series(shipping_country, dtype="string")
    df["shipping_billing_mismatch"] = shipping_billing_mismatch
    df["ip_country"] = pd.Series(ip_country, dtype="string")
    df["ip_to_billing_distance_km"] = ip_distance_km
    df["failed_payment_attempts_24h"] = failed_attempts
    df["prior_tx_count_24h"] = prior_tx_24h
    df["time_since_last_tx_hours"] = time_since_last
    df["tx_hour_of_day"] = tx_hour
    df["is_night_tx"] = is_night

    # Inject documented, realistic upstream telemetry imperfections (only in synthetic columns)
    geoip_timeout = rng.random(n_rows) < 0.015
    df.loc[geoip_timeout, "ip_country"] = pd.NA
    df.loc[geoip_timeout, "ip_to_billing_distance_km"] = np.nan

    ua_blocked = rng.random(n_rows) < 0.008
    df.loc[ua_blocked, "browser_family"] = pd.NA

    # Casing/whitespace drift in channel (~0.4%)
    ch_noise_mask = rng.random(n_rows) < 0.004
    ch_noise_idx = np.flatnonzero(ch_noise_mask)
    noise_variants = np.array(["Web", "MOBILE_APP", "mobile_web ", " Web"], dtype=object)
    df.loc[ch_noise_idx, "channel"] = rng.choice(noise_variants, size=len(ch_noise_idx))

    # Sentinel parsing errors (~0.15% combined)
    age_sentinel = rng.random(n_rows) < 0.0008
    df.loc[age_sentinel, "account_age_days"] = -1.0

    dist_sentinel = (~geoip_timeout) & (rng.random(n_rows) < 0.0007)
    df.loc[dist_sentinel, "ip_to_billing_distance_km"] = -999.0

    # Anti-leakage verification on stratified 500k sample (including ALL fraud rows)
    print("[validate] Running anti-leakage single-feature ROC-AUC check...")
    sample_legit = rng.choice(legit_idx, size=min(491_787, n_legit), replace=False)
    sample_idx = np.concatenate([fraud_idx, sample_legit])
    sample_df = df.iloc[sample_idx]
    y_sample = sample_df["isFraud"].to_numpy()

    synthetic_numeric_cols = [
        "account_age_days",
        "is_new_device",
        "shipping_billing_mismatch",
        "ip_to_billing_distance_km",
        "failed_payment_attempts_24h",
        "prior_tx_count_24h",
        "time_since_last_tx_hours",
        "tx_hour_of_day",
        "is_night_tx",
    ]
    auc_checks: Dict[str, Dict[str, float]] = {}
    for col in synthetic_numeric_cols:
        vals = sample_df[col].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if col in ("account_age_days", "ip_to_billing_distance_km"):
            valid &= vals >= 0
        raw_auc = float(roc_auc_score(y_sample[valid], vals[valid]))
        directional_auc = max(raw_auc, 1.0 - raw_auc)
        auc_checks[col] = {
            "raw_roc_auc": round(raw_auc, 4),
            "directional_roc_auc": round(directional_auc, 4),
        }
        print(f"  - {col:30s}: raw_auc={raw_auc:.4f}, directional_auc={directional_auc:.4f}")
        if directional_auc > 0.85:
            raise AssertionError(
                f"Anti-leakage check FAILED for {col}: directional ROC-AUC={directional_auc:.4f} > 0.85"
            )

    # Subgroup realism check: 0-7d account_age bucket lift must remain realistic (< 20x)
    valid_age = df["account_age_days"] >= 0
    m_age_0_7 = valid_age & (df["account_age_days"] <= 7.0)
    global_fr = float(n_fraud / n_rows)
    age_0_7_fr = float(df.loc[m_age_0_7, "isFraud"].mean())
    age_0_7_lift = age_0_7_fr / global_fr
    print(f"  - account_age 0-7d subgroup    : fraud_rate={age_0_7_fr:.4%}, lift={age_0_7_lift:.2f}x")
    if age_0_7_lift >= 20.0:
        raise AssertionError(
            f"Subgroup realism check FAILED: account_age 0-7d lift={age_0_7_lift:.2f}x >= 20x"
        )

    # Save enriched Parquet
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[save] Writing enriched Parquet to {out_p}...")
    df.to_parquet(out_p, index=False, compression="snappy")

    summary = {
        "raw_rows": int(n_rows),
        "raw_fraud_count": int(n_fraud),
        "raw_fraud_rate": round(float(n_fraud / n_rows), 6),
        "raw_flagged_fraud_count": int((df["isFlaggedFraud"] == 1).sum()),
        "enriched_columns": list(df.columns),
        "num_columns": int(df.shape[1]),
        "parquet_size_mb": round(out_p.stat().st_size / 1e6, 2),
        "imperfections_injected": {
            "ip_country_missing_count": int(df["ip_country"].isna().sum()),
            "ip_distance_missing_count": int(df["ip_to_billing_distance_km"].isna().sum()),
            "browser_family_missing_count": int(df["browser_family"].isna().sum()),
            "channel_noncanonical_count": int(
                (~df["channel"].isin(["mobile_app", "web", "mobile_web"])).sum()
            ),
            "account_age_sentinel_count": int((df["account_age_days"] < 0).sum()),
            "ip_distance_sentinel_count": int(
                (df["ip_to_billing_distance_km"] < 0).fillna(False).sum()
            ),
        },
        "anti_leakage_auc_sample": auc_checks,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    sum_p = Path(summary_path)
    sum_p.parent.mkdir(parents=True, exist_ok=True)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Enriched dataset saved ({summary['parquet_size_mb']} MB) in {summary['elapsed_seconds']}s")
    return summary


if __name__ == "__main__":
    generate_enriched_dataset()
