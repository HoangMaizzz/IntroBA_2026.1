"""Module 1: synthetic e-commerce context columns for PaySim (design v2).

THE DESIGN LIVES IN THIS FILE. Edit the parameter table `P`, the text constants
PROCESS_TEXT / LIMITATIONS_TEXT, or the stage functions; every run regenerates
docs/synthetic_data_design.md and reports/synthetic_parameters.csv from them.

Pipeline (see PROCESS_TEXT):
  1. _generate_base_events     label-free: customers, devices, geography, browser, failed attempts
  2. _inject_fraud_events      THE ONLY FUNCTION THAT READS THE LABEL: adds fraud events
  3. _assemble_columns         label-free: history-derived columns (age, velocity, new device)
  4. _add_telemetry_imperfections  label-free: missing GeoIP/UA, casing drift, sentinels
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    COUNTRY_METADATA,
    DATA_VERSION,
    ENRICHED_DATA_PATH,
    FRAUD_COUNTRY_TILT,
    OUT_ROOT,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SYNTHETIC_SUMMARY_PATH,
)

DESIGN_DOC_PATH = f"{OUT_ROOT}/docs/synthetic_data_design.md"
PARAMS_CSV_PATH = f"{OUT_ROOT}/reports/synthetic_parameters.csv"
V1_BASELINE_AUC = 0.889  # synthetic-only AUC reported by the team on the v1 generator (not recomputed here)

ASSUME = "team assumption"

# ----------------------------------------------------------------------------
# PARAMETER TABLE: name -> (value, source, reason). Single source of truth.
# ----------------------------------------------------------------------------
P: Dict[str, Tuple[Any, str, str]] = {
    # --- customer layer (label-free)
    "tx_per_customer_min": (5, ASSUME, "Minimum transactions per customer"),
    "tx_per_customer_max": (30, ASSUME, "Maximum transactions per customer"),
    "known_devices_weights": ([0.6, 0.3, 0.1], ASSUME, "Share of customers with 1, 2, 3 known devices"),
    "shared_device_share": (0.06, ASSUME, "Share of known-device slots that map to a shared (household/corporate) device"),
    "shared_pool_size": (6000, ASSUME, "Number of shared devices"),
    "shared_geometric_p": (0.002, ASSUME, "Heavy-head sampling inside the shared pool"),
    "p_new_device_event": (0.07, ASSUME, "Per-transaction chance of using a one-off device not in the known list"),
    "new_account_share": (0.035, ASSUME, "Share of customers whose account is under 30 days old at first transaction"),
    "new_account_age_scale_days": (5.0, ASSUME, "Exponential scale for young account age (days)"),
    "established_age_lognorm_mean": (5.15, ASSUME, "Lognormal mean of established account age (log days)"),
    "established_age_lognorm_sigma": (1.02, ASSUME, "Lognormal sigma of established account age"),
    "age_max_days": (2500.0, ASSUME, "Cap on account age (days)"),
    "browser_probs": ([0.44, 0.24, 0.16, 0.08, 0.06, 0.02], ASSUME,
                      "Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless"),
    "browser_stickiness": (0.85, ASSUME, "Chance a transaction uses the customer's preferred browser"),
    "channel_probs": ([0.50, 0.32, 0.18], ASSUME, "mobile_app, web, mobile_web"),
    "channel_stickiness": (0.85, ASSUME, "Chance a transaction uses the customer's preferred channel"),
    "ship_country_diff": (0.06, ASSUME, "Shipping country differs from billing country"),
    "domestic_mismatch": (0.08, ASSUME, "Domestic shipping/billing address mismatch (gifts, offices)"),
    "ip_country_diff": (0.08, ASSUME, "IP country differs from billing country (VPN, travel)"),
    "ip_same_country_lognorm_mean": (3.3, ASSUME, "Lognormal mean of IP distance within the same country (log km)"),
    "ip_same_country_lognorm_sigma": (1.05, ASSUME, "Lognormal sigma of IP distance within the same country"),
    "failed_attempt_share": (0.17, ASSUME, "Transactions with at least one failed attempt in the last 24h"),
    "failed_attempt_poisson_lam": (0.85, ASSUME, "Extra failed attempts, 1 + Poisson(lam)"),
    # --- telemetry imperfections (label-free)
    "geoip_timeout_rate": (0.015, ASSUME, "GeoIP lookup timeout (ip_country and distance missing), about MCAR"),
    "ua_blocked_rate": (0.008, ASSUME, "Blocked user agent (browser_family missing)"),
    "channel_noise_rate": (0.004, ASSUME, "Casing/whitespace drift in channel"),
    "age_sentinel_rate": (0.0008, ASSUME, "account_age_days parsing error sentinel -1"),
    "dist_sentinel_rate": (0.0007, ASSUME, "ip distance parsing error sentinel -999"),
    # --- fraud events (the ONLY label-dependent part)
    "fraud_archetype_probs": ([0.40, 0.40, 0.20], ASSUME, "Account takeover, new mule account, velocity/card testing"),
    "ato_p_unknown_device": (0.15, ASSUME, "ATO: fraud transaction comes from a device outside the known list"),
    "ato_p_foreign_ip": (0.1, ASSUME, "ATO: IP country redrawn from the fraud destination tilt"),
    "mule_age_lognorm_mean": (3.5, ASSUME, "Mule account age at fraud (log days)"),
    "mule_age_lognorm_sigma": (1.05, ASSUME, "Mule account age sigma"),
    "mule_p_shipping_diff": (0.15, ASSUME, "Mule: shipping country differs from billing (drop address)"),
    "velocity_p_failed": (0.30, ASSUME, "Velocity: transaction preceded by failed attempts"),
    "velocity_failed_lam": (1.5, ASSUME, "Velocity: failed attempts are 1 + Poisson(lam)"),
    "velocity_p_unknown_device": (0.12, ASSUME, "Velocity: transaction comes from an unknown device"),
    "mule_p_unknown_device": (0.20, ASSUME, "Mule: fraud transaction comes from a device outside the known list"),
    # --- validation
    "target_auc_low": (0.70, ASSUME, "Lower end of the intended synthetic-only multivariate AUC"),
    "target_auc_high": (0.75, ASSUME, "Upper end of the intended synthetic-only multivariate AUC"),
    "max_auc_hard": (0.85, ASSUME, "Hard ceiling: generation fails above this AUC"),
    "validation_legit_sample": (491_787, ASSUME, "Legit rows in the validation sample (all fraud rows are included)"),
}

PROCESS_TEXT = """\
1. **Customer layer.** Each PaySim row is assigned to a synthetic customer. Customers have 5-30
   transactions (assignment is random and independent of the label). Each customer gets a fixed billing
   country, 1-3 known devices (some shared), a preferred browser and channel, and an account creation time.
2. **Base behaviour per transaction (label-free).** The device is one of the customer's known devices, or
   occasionally a one-off device. Shipping country, IP country, failed attempts, browser and channel are
   drawn around the customer's profile.
3. **Fraud events (the only step that reads `isFraud`).** Fraud rows get one of three archetypes that change
   behaviour: account takeover (unknown device, foreign IP), new mule account (very young account, drop
   address), velocity/card testing (failed attempts, unknown device). No column is drawn from a per-label
   distribution; the signal exists only through these events.
4. **History-derived columns (label-free).** `account_age_days`, `time_since_last_tx_hours`,
   `prior_tx_count_24h` and `is_new_device` are computed from each customer's transaction history.
   For a customer's first transaction, `time_since_last_tx_hours` is the account age in hours (capped at 2160)
   and `is_new_device` is 0.
5. **Telemetry imperfections (label-free).** Missing GeoIP and user agent, channel casing drift and
   sentinel values are injected for the cleaning module to handle.
"""

LIMITATIONS_TEXT = """\
- Synthetic customers are not linked to PaySim `nameOrig`, so balances do not match the customer's history.
- The signal strength is a generator assumption. Lifts and rules based on these columns are stress tests
  for the system, not findings about real fraud.
- A mule fraud makes its whole customer account young, so that customer's other rows also get a young age.
- Parameters are team assumptions, not sourced from industry reports, unless the table says otherwise.
"""

# ----------------------------------------------------------------------------
SYNTHETIC_COLUMNS = [
    "account_age_days", "device_id", "is_new_device", "browser_family", "channel",
    "billing_country", "shipping_country", "shipping_billing_mismatch", "ip_country",
    "ip_to_billing_distance_km", "failed_payment_attempts_24h", "prior_tx_count_24h",
    "time_since_last_tx_hours", "tx_hour_of_day", "is_night_tx",
]
DRAWN_NUMERIC = [
    "account_age_days", "is_new_device", "shipping_billing_mismatch", "ip_to_billing_distance_km",
    "failed_payment_attempts_24h", "prior_tx_count_24h", "time_since_last_tx_hours",
]
STEP_DERIVED = ["tx_hour_of_day", "is_night_tx"]
MULTI_COLS = [
    "account_age_days", "is_new_device", "shipping_billing_mismatch", "ip_to_billing_distance_km",
    "failed_payment_attempts_24h", "prior_tx_count_24h", "time_since_last_tx_hours",
    "browser_family", "channel", "billing_country", "shipping_country", "ip_country",
]
BROWSERS = np.array(["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless"], dtype=object)
CHANNELS = np.array(["mobile_app", "web", "mobile_web"], dtype=object)

SHARED_BASE = 10**9
ONE_OFF_BASE = 2 * 10**9
UNKNOWN_DEVICE_BASE = 3 * 10**9


def _pv() -> Dict[str, Any]:
    return {k: v[0] for k, v in P.items()}


def _haversine_km(lat1, lon1, lat2, lon2):
    r_earth = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return r_earth * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _device_strings(codes: np.ndarray) -> np.ndarray:
    """Deterministic hashed device ids from integer codes (splitmix64)."""
    uniq, inv = np.unique(codes, return_inverse=True)
    with np.errstate(over="ignore"):
        z = uniq.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    labels = np.array([f"DEV_{v & 0xFFFFFFFFFFFF:012X}" for v in z.tolist()], dtype=object)
    return labels[inv]


# ----------------------------------------------------------------------------
# Stage 1: base events (label-free)
# ----------------------------------------------------------------------------
def _generate_base_events(step: np.ndarray, rng: np.random.Generator, p: Dict[str, Any]) -> Dict[str, Any]:
    n = len(step)
    step = step.astype(np.int64)
    countries = np.array(list(COUNTRY_METADATA.keys()), dtype=object)
    n_c = len(countries)
    w_market = np.array([COUNTRY_METADATA[c][1] for c in countries], dtype=np.float64)
    w_market /= w_market.sum()
    w_fraud = np.array([FRAUD_COUNTRY_TILT[c] for c in countries], dtype=np.float64)
    w_fraud /= w_fraud.sum()

    # customers: exact 5-30 transactions each, random assignment of rows
    lo, hi = p["tx_per_customer_min"], p["tx_per_customer_max"]
    n_est = int(1.1 * n / ((lo + hi) / 2.0)) + 10
    sizes = rng.integers(lo, hi + 1, n_est)
    csum = np.cumsum(sizes)
    k = int(np.searchsorted(csum, n)) + 1
    cust = rng.permutation(np.repeat(np.arange(k, dtype=np.int64), sizes[:k])[:n])

    # customer attributes
    billing_c = rng.choice(n_c, size=k, p=w_market)
    n_dev = rng.choice([1, 2, 3], size=k, p=p["known_devices_weights"])
    slot = (np.arange(k, dtype=np.int64)[:, None] * 4 + np.arange(3, dtype=np.int64)[None, :])
    shared = rng.random((k, 3)) < p["shared_device_share"]
    shared_code = SHARED_BASE + np.minimum(
        p["shared_pool_size"] - 1, rng.geometric(p=p["shared_geometric_p"], size=(k, 3)) - 1)
    dev_slot_code = np.where(shared, shared_code, slot)
    pref_browser = rng.choice(len(BROWSERS), size=k, p=p["browser_probs"])
    pref_channel = rng.choice(len(CHANNELS), size=k, p=p["channel_probs"])

    first_step = pd.Series(step).groupby(cust).min().to_numpy()
    is_young = rng.random(k) < p["new_account_share"]
    age0 = np.where(
        is_young,
        np.clip(rng.exponential(p["new_account_age_scale_days"], k), 0.1, 30.0),
        np.clip(rng.lognormal(p["established_age_lognorm_mean"], p["established_age_lognorm_sigma"], k),
                1.0, p["age_max_days"]),
    )
    created_step = first_step - age0 * 24.0

    # per-transaction events
    pick = (rng.random(n) * n_dev[cust]).astype(np.int64)
    device_code = dev_slot_code[cust, pick]
    one_off = rng.random(n) < p["p_new_device_event"]
    device_code[one_off] = ONE_OFF_BASE + np.flatnonzero(one_off)

    b_stick = rng.random(n) < p["browser_stickiness"]
    browser_idx = np.where(b_stick, pref_browser[cust], rng.choice(len(BROWSERS), n, p=p["browser_probs"]))
    c_stick = rng.random(n) < p["channel_stickiness"]
    channel_idx = np.where(c_stick, pref_channel[cust], rng.choice(len(CHANNELS), n, p=p["channel_probs"]))

    billing_idx = billing_c[cust]
    ship_diff = rng.random(n) < p["ship_country_diff"]
    shipping_idx = np.where(ship_diff, rng.choice(n_c, n, p=w_market), billing_idx)
    domestic = rng.random(n) < p["domestic_mismatch"]
    ip_diff = rng.random(n) < p["ip_country_diff"]
    ip_idx = np.where(ip_diff, rng.choice(n_c, n, p=w_market), billing_idx)
    jit_same = np.clip(rng.lognormal(p["ip_same_country_lognorm_mean"], p["ip_same_country_lognorm_sigma"], n), 1.0, 450.0)
    jit_diff = np.clip(rng.normal(0.0, 180.0, n), -350.0, 350.0)

    has_fail = rng.random(n) < p["failed_attempt_share"]
    failed = np.where(has_fail, np.clip(1 + rng.poisson(p["failed_attempt_poisson_lam"], n), 1, 12), 0).astype(np.int16)

    return {
        "n_cust": k, "cust": cust, "cust_created_step": created_step,
        "device_code": device_code, "browser_idx": browser_idx, "channel_idx": channel_idx,
        "billing_idx": billing_idx, "shipping_idx": shipping_idx, "ip_idx": ip_idx,
        "domestic": domestic, "jit_same": jit_same, "jit_diff": jit_diff, "failed": failed,
        "countries": countries, "w_market": w_market, "w_fraud": w_fraud,
    }


# ----------------------------------------------------------------------------
# Stage 2: fraud events (the ONLY place the label is read)
# ----------------------------------------------------------------------------
def _inject_fraud_events(ev: Dict[str, Any], step: np.ndarray, is_fraud: np.ndarray,
                         rng: np.random.Generator, p: Dict[str, Any]) -> Dict[str, int]:
    n_c = len(ev["countries"])
    step = step.astype(np.int64)
    fidx = np.flatnonzero(is_fraud)
    arch = rng.choice(3, size=len(fidx), p=p["fraud_archetype_probs"])
    ato, mule, vel = fidx[arch == 0], fidx[arch == 1], fidx[arch == 2]

    # Account takeover: unknown device, foreign IP
    unk = ato[rng.random(len(ato)) < p["ato_p_unknown_device"]]
    ev["device_code"][unk] = UNKNOWN_DEVICE_BASE + unk
    foreign = ato[rng.random(len(ato)) < p["ato_p_foreign_ip"]]
    ev["ip_idx"][foreign] = rng.choice(n_c, size=len(foreign), p=ev["w_fraud"])

    # Velocity / card testing: failed attempts before the transaction, unknown device
    has = rng.random(len(vel)) < p["velocity_p_failed"]
    extra = np.clip(1 + rng.poisson(p["velocity_failed_lam"], len(vel)), 1, 20)
    ev["failed"][vel] = np.where(has, extra, ev["failed"][vel]).astype(np.int16)
    unk_v = vel[rng.random(len(vel)) < p["velocity_p_unknown_device"]]
    ev["device_code"][unk_v] = UNKNOWN_DEVICE_BASE + unk_v

    # New mule account: the fraud row belongs to an existing customer whose account is young.
    # The customer keeps its other rows, so there is no singleton-customer signature.
    cu = ev["cust"][mule]
    first_step = np.full(ev["n_cust"], np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_step, ev["cust"], step)
    age_days = np.clip(rng.lognormal(p["mule_age_lognorm_mean"], p["mule_age_lognorm_sigma"], len(mule)), 0.1, 1500.0)
    ev["cust_created_step"][cu] = first_step[cu] - age_days * 24.0
    ship_diff = rng.random(len(mule)) < p["mule_p_shipping_diff"]
    ev["shipping_idx"][mule] = np.where(
        ship_diff, rng.choice(n_c, len(mule), p=ev["w_fraud"]), ev["billing_idx"][mule])
    unk_m = mule[rng.random(len(mule)) < p["mule_p_unknown_device"]]
    ev["device_code"][unk_m] = UNKNOWN_DEVICE_BASE + unk_m

    return {"account_takeover": int(len(ato)), "new_mule_account": int(len(mule)), "velocity": int(len(vel))}

# ----------------------------------------------------------------------------
# Stage 3: history-derived columns (label-free)
# ----------------------------------------------------------------------------
def _assemble_columns(ev: Dict[str, Any], step: np.ndarray, p: Dict[str, Any]) -> pd.DataFrame:
    n = len(step)
    step = step.astype(np.int64)
    cust = ev["cust"].astype(np.int64)
    key = cust * 1024 + step
    order = np.argsort(key, kind="stable")
    ks, cs, ss = key[order], cust[order], step[order]

    first = np.ones(n, dtype=bool)
    first[1:] = cs[1:] != cs[:-1]
    age_days = np.clip((ss - ev["cust_created_step"][cs]) / 24.0, 0.1, p["age_max_days"])
    prev = np.zeros(n, dtype=np.int64)
    prev[1:] = ss[:-1]
    tsl = np.where(first, np.minimum(age_days * 24.0, 2160.0), np.clip(ss - prev, 0.05, 2160.0))
    lo = np.searchsorted(ks, cs * 1024 + np.maximum(ss - 24, 0), side="left")
    hi = np.searchsorted(ks, ks, side="left")
    prior = np.clip(hi - lo, 0, 30)
    dup = pd.DataFrame({"c": cs, "d": ev["device_code"][order]}).duplicated().to_numpy()
    is_new = (~dup) & (~first)

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    age_days, tsl, prior, is_new = age_days[inv], tsl[inv], prior[inv], is_new[inv]

    countries = ev["countries"]
    lats = np.array([COUNTRY_METADATA[c][2] for c in countries])
    lons = np.array([COUNTRY_METADATA[c][3] for c in countries])
    bi, si, ii = ev["billing_idx"], ev["shipping_idx"], ev["ip_idx"]
    base_dist = _haversine_km(lats[ii], lons[ii], lats[bi], lons[bi])
    jitter = np.where(ii == bi, ev["jit_same"], ev["jit_diff"])
    hour = (step % 24).astype(np.int8)

    return pd.DataFrame({
        "account_age_days": age_days.astype(np.float32),
        "device_id": pd.Series(_device_strings(ev["device_code"]), dtype="string"),
        "is_new_device": is_new.astype(np.int8),
        "browser_family": pd.Series(BROWSERS[ev["browser_idx"]], dtype="string"),
        "channel": pd.Series(CHANNELS[ev["channel_idx"]], dtype="string"),
        "billing_country": pd.Series(countries[bi], dtype="string"),
        "shipping_country": pd.Series(countries[si], dtype="string"),
        "shipping_billing_mismatch": ((si != bi) | ev["domestic"]).astype(np.int8),
        "ip_country": pd.Series(countries[ii], dtype="string"),
        "ip_to_billing_distance_km": np.clip(base_dist + jitter, 1.0, 19500.0).astype(np.float32),
        "failed_payment_attempts_24h": ev["failed"].astype(np.int16),
        "prior_tx_count_24h": prior.astype(np.int16),
        "time_since_last_tx_hours": tsl.astype(np.float32),
        "tx_hour_of_day": hour,
        "is_night_tx": ((hour >= 0) & (hour <= 5)).astype(np.int8),
    })[SYNTHETIC_COLUMNS]


# ----------------------------------------------------------------------------
# Stage 4: telemetry imperfections (label-free)
# ----------------------------------------------------------------------------
def _add_telemetry_imperfections(cols: pd.DataFrame, rng: np.random.Generator, p: Dict[str, Any]) -> None:
    n = len(cols)
    geo = rng.random(n) < p["geoip_timeout_rate"]
    cols.loc[geo, "ip_country"] = pd.NA
    cols.loc[geo, "ip_to_billing_distance_km"] = np.nan
    ua = rng.random(n) < p["ua_blocked_rate"]
    cols.loc[ua, "browser_family"] = pd.NA
    ch_idx = np.flatnonzero(rng.random(n) < p["channel_noise_rate"])
    variants = np.array(["Web", "MOBILE_APP", "mobile_web ", " Web"], dtype=object)
    cols.loc[ch_idx, "channel"] = rng.choice(variants, size=len(ch_idx))
    cols.loc[rng.random(n) < p["age_sentinel_rate"], "account_age_days"] = -1.0
    dist_s = (~geo) & (rng.random(n) < p["dist_sentinel_rate"])
    cols.loc[dist_s, "ip_to_billing_distance_km"] = -999.0


def build_synthetic_columns(step: np.ndarray, is_fraud: Optional[np.ndarray], seed: int = RANDOM_SEED,
                            p: Optional[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run stages 1-4. `is_fraud` is passed ONLY to stage 2; None skips fraud events."""
    p = p or _pv()
    ev = _generate_base_events(step, np.random.default_rng(seed), p)
    arch_counts: Dict[str, int] = {}
    if is_fraud is not None:
        arch_counts = _inject_fraud_events(ev, step, is_fraud, np.random.default_rng(seed + 1), p)
    cols = _assemble_columns(ev, step, p)
    _add_telemetry_imperfections(cols, np.random.default_rng(seed + 2), p)
    return cols, {"customers_total": int(ev["n_cust"]), "fraud_archetype_counts": arch_counts}


# ----------------------------------------------------------------------------
# Validation and design doc
# ----------------------------------------------------------------------------
def _multi_auc(s: pd.DataFrame, y: np.ndarray, seed: int) -> Tuple[float, float, float]:
    """Synthetic-only HistGradientBoosting, train step <= 340, test step > 340."""
    X = s[MULTI_COLS].copy()
    for c in ("browser_family", "channel", "billing_country", "shipping_country", "ip_country"):
        X[c] = X[c].astype("category").cat.codes
    tr = (s["step"] <= 340).to_numpy()
    model = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(X[tr], y[tr])
    prob = model.predict_proba(X[~tr])[:, 1]
    return (float(roc_auc_score(y[~tr], prob)), float(average_precision_score(y[~tr], prob)),
            float(y[~tr].mean()))
    
def _validate_leakage(df, seed, p, floor_cols: pd.DataFrame) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 10)
    is_fraud = df["isFraud"].to_numpy() == 1
    fraud_idx, legit_idx = np.flatnonzero(is_fraud), np.flatnonzero(~is_fraud)
    sample_idx = np.concatenate([fraud_idx, rng.choice(
        legit_idx, size=min(p["validation_legit_sample"], len(legit_idx)), replace=False)])
    s = df.iloc[sample_idx]
    y = s["isFraud"].to_numpy()

    single: Dict[str, Dict[str, float]] = {}
    for col in DRAWN_NUMERIC + STEP_DERIVED:
        vals = s[col].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if col in ("account_age_days", "ip_to_billing_distance_km"):
            valid &= vals >= 0
        raw = float(roc_auc_score(y[valid], vals[valid]))
        single[col] = {"raw_roc_auc": round(raw, 4), "directional_roc_auc": round(max(raw, 1.0 - raw), 4)}
        print(f"  - {col:30s}: directional_auc={single[col]['directional_roc_auc']:.4f}")
        if col in DRAWN_NUMERIC and single[col]["directional_roc_auc"] > p["max_auc_hard"]:
            raise AssertionError(f"Single-feature leakage in {col}: {single[col]['directional_roc_auc']}")

    auc, ap, hold_rate = _multi_auc(s, y, seed)

    # Floor: same columns generated with fraud events skipped (stage 2 never runs)
    s0 = pd.concat([df[["step"]].reset_index(drop=True), floor_cols.reset_index(drop=True)],
                   axis=1).iloc[sample_idx]
    floor_auc, floor_ap, _ = _multi_auc(s0, y, seed)

    multi = {
        "roc_auc": round(auc, 4), "ap_on_sample": round(ap, 4),
        "holdout_fraud_rate_on_sample": round(hold_rate, 4),
        "no_event_floor_roc_auc": round(floor_auc, 4), "no_event_floor_ap": round(floor_ap, 4),
        "event_lift_over_floor_auc": round(auc - floor_auc, 4),
        "within_target": bool(p["target_auc_low"] <= auc <= p["target_auc_high"]),
        "v1_baseline_roc_auc": V1_BASELINE_AUC,
    }
    print(f"[validate] synthetic-only multivariate AUC={auc:.4f} AP={ap:.4f} | "
          f"no-event floor AUC={floor_auc:.4f} AP={floor_ap:.4f} | "
          f"target {p['target_auc_low']}-{p['target_auc_high']}, v1 {V1_BASELINE_AUC}")
    if auc > p["max_auc_hard"]:
        raise AssertionError(f"Multivariate leakage: AUC {auc:.4f} > {p['max_auc_hard']}")
    if not multi["within_target"]:
        print("[validate] WARNING: AUC outside target range. Tune the fraud event parameters in P.")

    valid_age = df["account_age_days"] >= 0
    m = valid_age & (df["account_age_days"] <= 7.0)
    lift = float(df.loc[m, "isFraud"].mean() / df["isFraud"].mean())
    print(f"  - account_age 0-7d subgroup lift={lift:.2f}x")
    if lift >= 20.0:
        raise AssertionError(f"account_age 0-7d lift={lift:.2f}x >= 20x")
    return {"single": single, "multivariate": multi, "age_0_7d_lift": round(lift, 2)}


def _write_design_doc(summary: Dict[str, Any], doc_path: str, params_csv: str) -> None:
    rows = [{"parameter": k, "value": json.dumps(v[0]), "source": v[1], "reason": v[2]} for k, v in P.items()]
    Path(params_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(params_csv, index=False)

    table = "\n".join(f"| `{r['parameter']}` | {r['value']} | {r['source']} | {r['reason']} |" for r in rows)
    val = summary["validation"]
    multi = val["multivariate"]
    single = "\n".join(
        f"| `{c}` | {d['directional_roc_auc']} |" for c, d in val["single"].items())
    arch = summary["fraud_archetype_counts"]
    md = f"""# Synthetic Data Design

Generated by `src/data/generate_synthetic.py`. Do not edit by hand: change the parameter table or text in that file and rerun.

Data version: **{summary['data_version']}**, {summary['raw_rows']:,} rows, {summary['customers_total']:,} synthetic customers.

## 1. Why synthetic data
PaySim is a mobile-money simulator with no device, IP, address or account fields. These 15 columns give the project an e-commerce schema for the API, the UI and the feature and monitoring modules.

## 2. Generation process
{PROCESS_TEXT}
**Label use:** `isFraud` is read only by `_inject_fraud_events` (and by the validation step after generation). The base behaviour, history-derived columns and telemetry noise never see the label. Fraud events in this run: {arch}.

## 3. Parameters
| Parameter | Value | Source | Reason |
| --- | --- | --- | --- |
{table}

## 4. Leakage evidence
Synthetic-only model (HistGradientBoosting, train step <= 340, test step > 340, sample with all fraud rows):

| Metric | Value |
| --- | ---: |
| ROC-AUC | {multi['roc_auc']} |
| AP (on sample) | {multi['ap_on_sample']} |
| No-event floor ROC-AUC (customer layer only, no fraud events) | {multi['no_event_floor_roc_auc']} |
| AUC added by fraud events | {multi['event_lift_over_floor_auc']} |
| Within target {P['target_auc_low'][0]}-{P['target_auc_high'][0]} | {multi['within_target']} |
| v1 generator ROC-AUC (earlier team evaluation, not recomputed) | {multi['v1_baseline_roc_auc']} |

The floor is not label leakage. It comes from PaySim's own step structure (fraud is concentrated in some steps, which changes customer activity density). The generator never reads `isFraud` for those columns.

Single-feature directional ROC-AUC (`tx_hour_of_day` and `is_night_tx` come from PaySim `step`, not from the generator):

| Feature | AUC |
| --- | ---: |
{single}

Account age 0-7 days subgroup lift: {val['age_0_7d_lift']}x.

## 4b. Limitations
{LIMITATIONS_TEXT}"""
    Path(doc_path).parent.mkdir(parents=True, exist_ok=True)
    Path(doc_path).write_text(md, encoding="utf-8")
    print(f"[doc] Wrote {doc_path} and {params_csv}")


# ----------------------------------------------------------------------------
def generate_enriched_dataset(
    raw_path: str = RAW_DATA_PATH,
    out_path: str = ENRICHED_DATA_PATH,
    summary_path: str = SYNTHETIC_SUMMARY_PATH,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    t0 = time.time()
    p = _pv()
    dtypes = {
        "step": "int32", "type": "string", "amount": "float64", "nameOrig": "string",
        "oldbalanceOrg": "float64", "newbalanceOrig": "float64", "nameDest": "string",
        "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8", "isFlaggedFraud": "int8",
    }
    print(f"[load] Reading raw PaySim CSV from {raw_path}...")
    df = pd.read_csv(raw_path, dtype=dtypes)
    n_rows = len(df)
    n_fraud = int((df["isFraud"] == 1).sum())
    print(f"[load] {n_rows:,} rows, {n_fraud:,} frauds")

    step_arr, fraud_arr = df["step"].to_numpy(), df["isFraud"].to_numpy() == 1
    cols, info = build_synthetic_columns(step_arr, fraud_arr, seed, p)
    floor_cols, _ = build_synthetic_columns(step_arr, None, seed, p)  # no fraud events
    df = pd.concat([df, cols], axis=1)
    del cols

    print("[validate] Leakage checks...")
    validation = _validate_leakage(df, seed, p, floor_cols)
    del floor_cols

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[save] Writing enriched Parquet to {out_p}...")
    df.to_parquet(out_p, index=False, compression="snappy")

    summary = {
        "data_version": DATA_VERSION,
        "generator": "v2 customer-layer + fraud events",
        "generation_uses_label_in": "_inject_fraud_events only",
        "raw_rows": int(n_rows),
        "raw_fraud_count": n_fraud,
        "raw_fraud_rate": round(n_fraud / n_rows, 6),
        "raw_flagged_fraud_count": int((df["isFlaggedFraud"] == 1).sum()),
        "enriched_columns": list(df.columns),
        "num_columns": int(df.shape[1]),
        "parquet_size_mb": round(out_p.stat().st_size / 1e6, 2),
        "customers_total": info["customers_total"],
        "fraud_archetype_counts": info["fraud_archetype_counts"],
        "imperfections_injected": {
            "ip_country_missing_count": int(df["ip_country"].isna().sum()),
            "ip_distance_missing_count": int(df["ip_to_billing_distance_km"].isna().sum()),
            "browser_family_missing_count": int(df["browser_family"].isna().sum()),
            "channel_noncanonical_count": int((~df["channel"].isin(list(CHANNELS))).sum()),
            "account_age_sentinel_count": int((df["account_age_days"] < 0).sum()),
            "ip_distance_sentinel_count": int((df["ip_to_billing_distance_km"] < 0).fillna(False).sum()),
        },
        "anti_leakage_auc_sample": validation["single"],
        "synthetic_only_multivariate": validation["multivariate"],
        "validation": validation,
        "parameters": {k: v[0] for k, v in P.items()},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_design_doc(summary, DESIGN_DOC_PATH, PARAMS_CSV_PATH)
    print(f"[done] Enriched dataset saved ({summary['parquet_size_mb']} MB) in {summary['elapsed_seconds']}s")
    return summary


if __name__ == "__main__":
    generate_enriched_dataset()