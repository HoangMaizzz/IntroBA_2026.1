"""Module 7 (Part 1): Deterministic Production Stream Simulator (Steady -> Prior Shift -> Drift)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import COUNTRY_METADATA, FRAUD_COUNTRY_TILT, RANDOM_SEED


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    return r * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _generate_batch(
    n_rows: int,
    regime: str,
    seed: int,
    step_start: int,
) -> pd.DataFrame:
    """Generate a synthetic production batch faithful to PaySim + Module 1 contextual distributions."""
    rng = np.random.default_rng(seed)

    if regime == "steady":
        fraud_rate = 0.0045
        type_probs_legit = [0.34, 0.22, 0.35, 0.084, 0.006]  # PAYMENT, CASH_IN, CASH_OUT, TRANSFER, DEBIT
        amt_shift = 0.0
        cross_border_mult = 1.0
        mobile_web_p = 0.18
        concept_drift = False
    elif regime == "prior_shift":
        fraud_rate = 0.045
        type_probs_legit = [0.16, 0.08, 0.52, 0.234, 0.006]
        amt_shift = 0.20
        cross_border_mult = 1.25
        mobile_web_p = 0.24
        concept_drift = False
    elif regime == "covariate_concept_drift":
        fraud_rate = 0.018
        type_probs_legit = [0.24, 0.12, 0.44, 0.194, 0.006]
        amt_shift = 0.75
        cross_border_mult = 3.2
        mobile_web_p = 0.56
        concept_drift = True
    else:
        raise ValueError(f"Unknown regime: {regime}")

    y = (rng.random(n_rows) < fraud_rate).astype(np.int8)
    fraud_idx = np.flatnonzero(y == 1)
    legit_idx = np.flatnonzero(y == 0)
    nf, nl = len(fraud_idx), len(legit_idx)

    types_arr = np.array(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], dtype=object)
    tx_type = np.empty(n_rows, dtype=object)
    tx_type[legit_idx] = rng.choice(types_arr, size=nl, p=type_probs_legit)
    tx_type[fraud_idx] = rng.choice(np.array(["TRANSFER", "CASH_OUT"], dtype=object), size=nf, p=[0.50, 0.50])

    amount = np.empty(n_rows, dtype=np.float64)
    oldbalance_org = np.zeros(n_rows, dtype=np.float64)
    oldbalance_dest = np.zeros(n_rows, dtype=np.float64)

    # Realistic PaySim per-type legit financial distributions
    for t_name, mu_amt, sig_amt, p_zero_org, mu_org, sig_org, p_zero_dest, mu_dest, sig_dest in [
        ("PAYMENT",  9.0,  0.95, 0.36, 10.6, 1.4, 1.00, 0.0,  1.0),
        ("CASH_IN",  11.8, 0.90, 0.05, 14.5, 1.5, 0.04, 13.5, 1.3),
        ("CASH_OUT", 11.7, 0.95, 0.42, 10.2, 1.4, 0.06, 13.4, 1.4),
        ("TRANSFER", 12.8, 1.05, 0.50, 10.3, 1.4, 0.05, 13.8, 1.4),
        ("DEBIT",    8.3,  1.00, 0.25, 10.5, 1.5, 0.08, 12.5, 1.3),
    ]:
        mask = (y == 0) & (tx_type == t_name)
        m_cnt = int(mask.sum())
        if m_cnt == 0:
            continue
        amount[mask] = np.clip(rng.lognormal(mean=mu_amt + amt_shift, sigma=sig_amt, size=m_cnt), 5.0, 2.5e7)
        has_org = rng.random(m_cnt) >= p_zero_org
        orgs = np.zeros(m_cnt, dtype=np.float64)
        orgs[has_org] = np.clip(rng.lognormal(mean=mu_org, sigma=sig_org, size=int(has_org.sum())), 10.0, 4.0e7)
        oldbalance_org[mask] = orgs

        if p_zero_dest < 1.0:
            has_dest = rng.random(m_cnt) >= p_zero_dest
            dests = np.zeros(m_cnt, dtype=np.float64)
            dests[has_dest] = np.clip(rng.lognormal(mean=mu_dest, sigma=sig_dest, size=int(has_dest.sum())), 10.0, 5.0e7)
            oldbalance_dest[mask] = dests

    # Fraud financial distributions
    if not concept_drift:
        amount[fraud_idx] = np.clip(rng.lognormal(mean=12.9 + amt_shift, sigma=1.30, size=nf), 500.0, 1.0e7)
        oldbalance_org[fraud_idx] = amount[fraud_idx] * rng.uniform(0.95, 1.15, size=nf)
        f_has_dest = (tx_type[fraud_idx] == "CASH_OUT") & (rng.random(nf) < 0.50)
        f_dest = np.zeros(nf, dtype=np.float64)
        f_dest[f_has_dest] = np.clip(rng.lognormal(mean=12.2, sigma=1.5, size=int(f_has_dest.sum())), 100.0, 2.0e7)
        oldbalance_dest[fraud_idx] = f_dest
    else:
        # Concept drift: smaller split amounts + diverse established balances
        amount[fraud_idx] = np.clip(rng.lognormal(mean=10.3, sigma=0.90, size=nf), 400.0, 3.5e5)
        oldbalance_org[fraud_idx] = amount[fraud_idx] * rng.uniform(0.2, 0.7, size=nf)
        oldbalance_dest[fraud_idx] = np.clip(rng.lognormal(mean=13.5, sigma=1.2, size=nf), 1000.0, 3.0e7)

    # Account age
    account_age = np.empty(n_rows, dtype=np.float32)
    l_new = rng.random(nl) < 0.035
    l_age = np.empty(nl, dtype=np.float32)
    l_age[l_new] = np.clip(rng.exponential(scale=5.0, size=int(l_new.sum())), 0.2, 30.0)
    l_age[~l_new] = np.clip(rng.lognormal(mean=5.15, sigma=1.02, size=nl - int(l_new.sum())), 1.0, 2500.0)
    account_age[legit_idx] = l_age
    if not concept_drift:
        account_age[fraud_idx] = np.clip(rng.lognormal(mean=3.2, sigma=1.35, size=nf), 0.2, 2000.0)
    else:
        account_age[fraud_idx] = np.clip(rng.lognormal(mean=5.3, sigma=0.95, size=nf), 30.0, 2200.0)

    is_new_device = np.zeros(n_rows, dtype=np.int8)
    is_new_device[legit_idx] = (rng.random(nl) < (0.14 if not concept_drift else 0.24)).astype(np.int8)
    is_new_device[fraud_idx] = (rng.random(nf) < (0.50 if not concept_drift else 0.22)).astype(np.int8)

    channels = np.array(["mobile_app", "web", "mobile_web"], dtype=object)
    rem_p = (1.0 - mobile_web_p)
    ch_legit_p = [rem_p * 0.61, rem_p * 0.39, mobile_web_p]
    ch_fraud_p = [0.22, 0.38, 0.40] if not concept_drift else [0.15, 0.25, 0.60]
    channel = np.empty(n_rows, dtype=object)
    channel[legit_idx] = rng.choice(channels, size=nl, p=ch_legit_p)
    channel[fraud_idx] = rng.choice(channels, size=nf, p=ch_fraud_p)

    browsers = np.array(["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless"], dtype=object)
    browser = np.empty(n_rows, dtype=object)
    browser[legit_idx] = rng.choice(browsers, size=nl, p=[0.44, 0.24, 0.16, 0.08, 0.06, 0.02])
    browser[fraud_idx] = rng.choice(browsers, size=nf, p=[0.35, 0.15, 0.23, 0.07, 0.07, 0.13])

    countries = np.array(list(COUNTRY_METADATA.keys()), dtype=object)
    cw_l = np.array([COUNTRY_METADATA[c][1] for c in countries], dtype=np.float64)
    cw_l /= cw_l.sum()
    cw_f = np.array([FRAUD_COUNTRY_TILT[c] for c in countries], dtype=np.float64)
    cw_f /= cw_f.sum()
    lats = np.array([COUNTRY_METADATA[c][2] for c in countries], dtype=np.float64)
    lons = np.array([COUNTRY_METADATA[c][3] for c in countries], dtype=np.float64)

    bill_idx = rng.choice(len(countries), size=n_rows, p=cw_l)
    ship_idx = bill_idx.copy()
    l_sd = rng.random(nl) < (0.06 * cross_border_mult)
    f_sd = rng.random(nf) < 0.30
    ship_idx[legit_idx[l_sd]] = rng.choice(len(countries), size=int(l_sd.sum()), p=cw_l)
    ship_idx[fraud_idx[f_sd]] = rng.choice(len(countries), size=int(f_sd.sum()), p=cw_f)

    dom_mm = np.zeros(n_rows, dtype=bool)
    dom_mm[legit_idx] = rng.random(nl) < 0.08
    dom_mm[fraud_idx] = rng.random(nf) < (0.26 if not concept_drift else 0.12)
    ship_mm = ((ship_idx != bill_idx) | dom_mm).astype(np.int8)

    ip_idx = bill_idx.copy()
    l_id = rng.random(nl) < min(0.45, 0.08 * cross_border_mult)
    f_id = rng.random(nf) < (0.38 if not concept_drift else 0.55)
    ip_idx[legit_idx[l_id]] = rng.choice(len(countries), size=int(l_id.sum()), p=cw_l)
    ip_idx[fraud_idx[f_id]] = rng.choice(len(countries), size=int(f_id.sum()), p=cw_f)

    base_dist = _haversine_km(lats[ip_idx], lons[ip_idx], lats[bill_idx], lons[bill_idx])
    same_ip = ip_idx == bill_idx
    jitter = np.where(
        same_ip,
        np.clip(rng.lognormal(mean=3.3 + (0.6 if concept_drift else 0.0), sigma=1.05, size=n_rows), 1.0, 450.0),
        np.clip(rng.normal(0.0, 180.0, size=n_rows), -350.0, 350.0),
    )
    ip_dist = np.clip(base_dist + jitter, 1.0, 19500.0).astype(np.float32)

    failed_24h = np.zeros(n_rows, dtype=np.int16)
    l_hf = rng.random(nl) < (0.17 if not concept_drift else 0.34)
    l_f = np.zeros(nl, dtype=np.int16)
    l_f[l_hf] = np.clip(1 + rng.poisson(0.85 if not concept_drift else 1.8, size=int(l_hf.sum())), 1, 15)
    failed_24h[legit_idx] = l_f

    f_hf = rng.random(nf) < 0.52
    f_f = np.zeros(nf, dtype=np.int16)
    f_f[f_hf] = np.clip(1 + rng.poisson(2.1, size=int(f_hf.sum())), 1, 20)
    failed_24h[fraud_idx] = f_f

    prior_24h = np.zeros(n_rows, dtype=np.int16)
    prior_24h[legit_idx] = np.clip(rng.poisson(0.55 if not concept_drift else 1.4, size=nl), 0, 25)
    prior_24h[fraud_idx] = np.clip(rng.poisson(1.8, size=nf), 0, 30)

    tsl = np.empty(n_rows, dtype=np.float32)
    tsl[legit_idx] = np.clip(rng.lognormal(mean=3.5, sigma=1.4, size=nl), 0.05, 2160.0)
    tsl[fraud_idx] = np.clip(rng.lognormal(mean=2.0, sigma=1.4, size=nf), 0.02, 1440.0)

    tx_hour = np.empty(n_rows, dtype=np.int8)
    tx_hour[legit_idx] = rng.integers(9, 23, size=nl, dtype=np.int8)
    tx_hour[fraud_idx] = (
        rng.integers(0, 24, size=nf, dtype=np.int8)
        if not concept_drift
        else rng.integers(10, 21, size=nf, dtype=np.int8)
    )

    dest_prefix = np.where(tx_type == "PAYMENT", "M", "C")
    dest_ids = [f"{p}{rng.integers(1000000, 9999999)}" for p in dest_prefix]

    return pd.DataFrame({
        "step": rng.integers(step_start, step_start + 24, size=n_rows, dtype=np.int32),
        "type": tx_type,
        "amount": np.round(amount, 2),
        "oldbalanceOrg": np.round(oldbalance_org, 2),
        "oldbalanceDest": np.round(oldbalance_dest, 2),
        "account_age_days": account_age,
        "is_new_device": is_new_device,
        "browser_family": browser,
        "channel": channel,
        "billing_country": countries[bill_idx],
        "shipping_country": countries[ship_idx],
        "shipping_billing_mismatch": ship_mm,
        "ip_country": countries[ip_idx],
        "ip_to_billing_distance_km": ip_dist,
        "failed_payment_attempts_24h": failed_24h,
        "prior_tx_count_24h": prior_24h,
        "time_since_last_tx_hours": tsl,
        "tx_hour_of_day": tx_hour,
        "nameDest": dest_ids,
        "dev_hist_tx_count": rng.poisson(5.0, size=n_rows).astype(np.float32),
        "dev_hist_amount_mean": np.where(rng.random(n_rows) < 0.90, np.clip(rng.lognormal(11.73, 0.85, size=n_rows), 500.0, 2.0e7), 0.0).astype(np.float32),
        "dev_tx_prev_step": rng.poisson(0.2, size=n_rows).astype(np.float32),
        "dest_hist_tx_count": np.where(tx_type == "PAYMENT", 0.0, rng.poisson(2.0, size=n_rows)).astype(np.float32),
        "dest_hist_amount_mean": np.where(tx_type == "PAYMENT", 0.0, np.where(rng.random(n_rows) < 0.75, np.clip(rng.lognormal(11.50, 1.10, size=n_rows), 500.0, 2.5e7), 0.0)).astype(np.float32),
        "isFraud": y,
    })


def generate_monitoring_stream(
    seed: int = RANDOM_SEED,
    ref_rows: int = 20_000,
    window_rows: int = 5_000,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Build Reference dataset + 10 chronological production windows across 3 regimes."""
    ref_df = _generate_batch(ref_rows, regime="steady", seed=seed, step_start=100)
    specs = [
        ("W01", "Steady State", "steady", 401),
        ("W02", "Steady State", "steady", 425),
        ("W03", "Steady State", "steady", 449),
        ("W04", "Steady State", "steady", 473),
        ("W05", "Steady State", "steady", 497),
        ("W06", "Regime Shift (Prior Shift)", "prior_shift", 521),
        ("W07", "Regime Shift (Prior Shift)", "prior_shift", 545),
        ("W08", "Regime Shift (Prior Shift)", "prior_shift", 569),
        ("W09", "Covariate + Concept Drift", "covariate_concept_drift", 593),
        ("W10", "Covariate + Concept Drift", "covariate_concept_drift", 617),
    ]
    windows = []
    for idx, (wid, label, reg, st) in enumerate(specs, start=1):
        wdf = _generate_batch(window_rows, regime=reg, seed=seed + idx * 101, step_start=st)
        windows.append({
            "window_id": wid,
            "regime": label,
            "regime_key": reg,
            "df": wdf,
        })
    return ref_df, windows
