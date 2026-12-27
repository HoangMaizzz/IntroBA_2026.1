"""Module 1: synthetic e-commerce context columns for PaySim (design v3).

THE DESIGN LIVES IN THIS FILE. Edit the parameter table `P`, the text constants
PROCESS_TEXT / LIMITATIONS_TEXT, or the stage functions. Every run regenerates
docs/synthetic_data_design.md and reports/synthetic_parameters.csv from them.

Pipeline (see PROCESS_TEXT):
  1. _generate_base_events     label-free: sessions, customers, devices, geography, declines
  2. _inject_fraud_events      THE ONLY FUNCTION THAT READS THE LABEL: turns fraud rows into attacks
  3. _assemble_columns         label-free: history columns (age, velocity, new device)
  4. _add_telemetry_imperfections  label-free: missing GeoIP and user agent, casing drift, sentinels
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
    OUT_ROOT,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SYNTHETIC_SUMMARY_PATH,
)

DESIGN_DOC_PATH = f"{OUT_ROOT}/docs/synthetic_data_design.md"
PARAMS_CSV_PATH = f"{OUT_ROOT}/reports/synthetic_parameters.csv"

ASSUME = "team assumption"
# Published figures the parameters are anchored to. An anchor says where the size of a
# parameter comes from. It does not mean that the source measured this platform.
SOURCES: Dict[str, Tuple[str, str]] = {
    "ECB-EBA 2025": (
        "https://www.ecb.europa.eu/press/intro/publications/pdf/ecb.ebaecb202512.en.pdf",
        "Remote card fraud by value in 2024: stolen card details over 56%, other orders placed by the fraudster 18%, "
        "manipulated payer about 9%. About 70% of card fraud is cross-border. About 80% of card payments are domestic."),
    "CMSPI via PaymentsJournal": (
        "https://www.paymentsjournal.com/excessive-online-credit-card-rejections-during-pandemic-mean-frustration-for-consumers-missed-sales-for-retailers/",
        "85% of online card payments are approved, against 97% in stores."),
    "StatCounter Nov 2026": (
        "https://gs.statcounter.com/browser-market-share/all/worldwide",
        "Chrome 69.6%, Safari 16.2%, Edge 5.0%, Firefox 2.5% of page views worldwide."),
    "Statista via Capital One Shopping": (
        "https://capitaloneshopping.com/research/mobile-ecommerce-statistics/",
        "Mobile share of e-commerce revenue: 54% in 2023."),
    "Incognia": (
        "https://www.incognia.com/the-signal-finserv-newsletter/your-signals-might-have-a-quality-problem",
        "Most people use two, maybe three devices. Over 100 million new devices are set up in the US every year. "
        "One bank found over 2,900 linked accounts on 28 devices."),
}

# ----------------------------------------------------------------------------
# PARAMETER TABLE: name -> (value, source, reason). Single source of truth.
# ----------------------------------------------------------------------------
P: Dict[str, Tuple[Any, str, str]] = {
    # --- customers and sessions (label-free)
    "session_size_probs": ([0.88, 0.09, 0.03], ASSUME, "Share of sessions with 1, 2, 3 payments in the same hour"),
    "sessions_lognorm_mean": (2.1, ASSUME, "Lognormal mean of sessions per customer in 31 days (log), median about 8"),
    "sessions_lognorm_sigma": (0.8, ASSUME, "Lognormal sigma, so a few customers are very active"),
    "sessions_max": (90, ASSUME, "Cap on sessions per customer, about 3 a day"),
    "spend_consistency": (0.6, ASSUME, "Correlation between a customer's usual spending level and the size of each payment"),
    "new_account_share": (0.05, ASSUME, "Share of customers whose account is under 30 days old at their first payment"),
    "new_account_age_scale_days": (10.0, ASSUME, "Exponential scale for the age of a young account (days)"),
    "established_age_lognorm_mean": (5.6, ASSUME, "Lognormal mean of established account age (log days), median about 9 months"),
    "established_age_lognorm_sigma": (1.0, ASSUME, "Lognormal sigma of established account age"),
    "age_max_days": (2500.0, ASSUME, "Cap on account age (days)"),
    # --- devices, channel, browser (label-free)
    "known_devices_weights": ([0.35, 0.45, 0.20], "Incognia", "Share of customers with 1, 2, 3 devices (two, maybe three)"),
    "primary_device_use": (0.80, ASSUME, "Chance that a session uses the main device"),
    "device_replaced_share": (0.026, "Incognia", "Customers who switch to a new main device in the month: 100M a year over about 330M people, divided by 12"),
    "shared_device_share": (0.05, ASSUME, "Share of device slots shared with other customers of the same country (household, office)"),
    "shared_customers_per_device": (2.5, ASSUME, "Average customers on a shared device"),
    "one_off_device_rate": (0.04, ASSUME, "Sessions from a device id never seen again (guest checkout, cleared cookies)"),
    "mobile_share": (0.56, "Statista via Capital One Shopping", "Share of devices that are phones or tablets"),
    "app_share_on_mobile": (0.65, ASSUME, "Share of mobile sessions made in the app rather than the mobile site"),
    "mobile_browser_probs": ([0.70, 0.26, 0.0, 0.0, 0.0, 0.04], "StatCounter Nov 2026",
                             "Browser on the mobile site: Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless"),
    "desktop_browser_probs": ([0.70, 0.08, 0.0, 0.12, 0.06, 0.04], "StatCounter Nov 2026",
                              "Browser on desktop web, same order. The all-device shares are split by platform by assumption"),
    # --- geography (label-free)
    "ship_country_diff": (0.03, ASSUME, "Sessions that ship to another country"),
    "domestic_mismatch": (0.09, ASSUME, "Sessions with a different domestic shipping address (gifts, offices)"),
    "traveller_share": (0.05, ASSUME, "Customers who spend 3 to 10 days of the month in another country"),
    "vpn_session_rate": (0.04, ASSUME, "Sessions whose IP country is redrawn because of a VPN"),
    "ip_home_lognorm_mean": (3.3, ASSUME, "Lognormal mean of a customer's usual IP distance (log km), median about 27 km"),
    "ip_home_lognorm_sigma": (0.9, ASSUME, "Lognormal sigma between customers"),
    "ip_session_lognorm_sigma": (0.5, ASSUME, "Lognormal sigma between sessions of one customer"),
    # --- declines (label-free)
    "decline_rate": (0.15, "CMSPI via PaymentsJournal", "Chance that one payment attempt fails. Failures before a success are geometric"),
    # --- telemetry imperfections (label-free)
    "geoip_timeout_app": (0.020, ASSUME, "GeoIP lookup missing in the app (carrier networks)"),
    "geoip_timeout_web": (0.010, ASSUME, "GeoIP lookup missing on web and mobile web"),
    "ua_blocked_rate": (0.015, ASSUME, "Blocked user agent on web and mobile web. The app always sends one"),
    "channel_noise_rate": (0.004, ASSUME, "Casing and whitespace drift in channel"),
    "age_sentinel_rate": (0.0008, ASSUME, "account_age_days parsing error, sentinel -1"),
    "dist_sentinel_rate": (0.0007, ASSUME, "IP distance parsing error, sentinel -999"),
    # --- fraud events (the ONLY label-dependent part)
    "fraud_archetype_probs": ([0.60, 0.25, 0.15], "ECB-EBA 2025",
                              "Stolen credentials, mule account, manipulated payer. Rounded from the ECB split, with the mule share assumed"),
    "ato_p_attacker_device": (0.75, ASSUME, "Stolen credentials: the attack comes from the attacker's device. The rest hijack the customer's own device"),
    "ato_p_foreign_ip": (0.40, "ECB-EBA 2025", "Stolen credentials: IP country redrawn. Set below the 70% cross-border share because attackers also use local proxies"),
    "ato_p_failed": (0.35, ASSUME, "Stolen credentials: failed attempts before the payment"),
    "ato_failed_lam": (1.5, ASSUME, "Stolen credentials: 1 + Poisson(lam) failed attempts"),
    "ato_p_drop_address": (0.25, ASSUME, "Stolen credentials: goods go to a different address"),
    "mule_age_lognorm_mean": (3.0, ASSUME, "Mule account: age at its first payment (log days), median about 20 days"),
    "mule_age_lognorm_sigma": (1.0, ASSUME, "Mule account: age sigma"),
    "mule_p_attacker_device": (0.60, ASSUME, "Mule account: operated from a device of the fraud ring"),
    "mule_p_drop_address": (0.30, ASSUME, "Mule account: goods go to a different address"),
    "ring_device_share": (0.50, "Incognia", "Attacker sessions that reuse a ring device. Set far below the 28 devices for 2,900 accounts in the source"),
    "ring_devices": (300, ASSUME, "Number of ring devices in the month, about 6 attacked accounts each"),
    "ring_active_hours": (240, ASSUME, "Hours that a ring device stays in use before it is replaced"),
    "attacker_headless": (0.15, ASSUME, "Attacker devices that report an unusual or automated browser"),
    # --- validation
    "max_single_auc": (0.80, ASSUME, "Generation fails if one drawn column alone ranks fraud better than this ROC-AUC"),
    "max_group_lift": (20.0, ASSUME, "Generation fails if accounts under 7 days old have a higher fraud lift than this"),
    "validation_legit_sample": (491_787, ASSUME, "Legitimate rows in the validation sample (all fraud rows are included)"),
}
FRAUD_STRENGTH = ("ato_p_attacker_device", "ato_p_foreign_ip", "ato_p_failed", "ato_p_drop_address",
                  "mule_p_attacker_device", "mule_p_drop_address")
SCENARIOS = {"weak": 0.5, "base": 1.0, "strong": 1.3}

PROCESS_TEXT = """\
1. **Sessions and customers.** Payments of the same hour are grouped into sessions of 1 to 3 payments. Each session goes to a
   synthetic customer. Customers differ in how often they pay and in how much they usually spend, so a customer's amounts are similar.
2. **Customer profile (label-free).** Every customer has a billing country, a usual IP distance, an account creation time and 1 to 3
   devices. A device is a phone or a computer, and that decides the channel and the browser. Some customers share a device, switch
   to a new phone, travel or use a VPN. These honest customers look unusual too, so an unusual signal is not proof of fraud.
3. **Fraud attacks (the only step that reads `isFraud`).** In PaySim, 97% of frauds form clean pairs: a TRANSFER empties the account and a
   CASH_OUT of the same amount follows in the same hour. Each pair is one attack on one customer. An attack has one of three types.
   - *Stolen credentials*: the attacker pays from the account of an existing customer, usually from another device.
   - *Mule account*: the ring uses a young account that it controls.
   - *Manipulated payer*: the customer is tricked into paying. Device, IP and address stay normal, so these signals cannot find it.
   Some attackers reuse the same ring device on several accounts for up to ten days.
4. **History columns (label-free).** Account age, time since the last payment, payment counts and `is_new_device` are computed from
   the customer's own payments, in order. They are never drawn.
5. **Telemetry errors (label-free).** Missing GeoIP and user agent depend on the channel. Casing drift and sentinel values are left
   for the cleaning module.
"""

LIMITATIONS_TEXT = """\
- PaySim has almost no repeat senders, so customers are synthetic and their balances do not follow from their earlier payments.
- The strength of the fraud signals is an assumption. Lifts on these columns test the system. They are not findings about real fraud.
- The payments of a mule account before the attack are legitimate rows of a young account.
- Attackers use the same country weights as customers. The country itself therefore carries no fraud signal, only a mismatch does.
- Amounts, balances, hours and labels come from PaySim and are not changed.
"""

# ----------------------------------------------------------------------------
SYNTHETIC_COLUMNS = [
    "customer_id", "account_age_days", "device_id", "is_new_device", "device_age_hours", "browser_family", "channel",
    "billing_country", "shipping_country", "shipping_billing_mismatch", "ip_country",
    "ip_to_billing_distance_km", "failed_payment_attempts_24h", "prior_tx_count_1h", "prior_tx_count_24h",
    "time_since_last_tx_hours", "is_first_customer_tx", "tx_hour_of_day", "is_night_tx",
]
DRAWN_NUMERIC = [
    "account_age_days", "is_new_device", "device_age_hours", "shipping_billing_mismatch", "ip_to_billing_distance_km",
    "failed_payment_attempts_24h", "prior_tx_count_1h", "prior_tx_count_24h", "time_since_last_tx_hours",
]
STEP_DERIVED = ["tx_hour_of_day", "is_night_tx"]
MULTI_COLS = [
    "account_age_days", "is_new_device", "device_age_hours", "shipping_billing_mismatch", "ip_to_billing_distance_km",
    "failed_payment_attempts_24h", "prior_tx_count_1h", "prior_tx_count_24h", "time_since_last_tx_hours",
    "browser_family", "channel", "billing_country", "shipping_country", "ip_country",
]
BROWSERS = np.array(["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless"], dtype=object)
CHANNELS = np.array(["mobile_app", "web", "mobile_web"], dtype=object)
APP, WEB, MOBILE_WEB = range(3)
WEBVIEW, HEADLESS = 2, 5
LAST_STEP = 743

SHARED_BASE = 10**9
ONE_OFF_BASE = 2 * 10**9
ATTACKER_BASE = 3 * 10**9
RING_BASE = 4 * 10**9


def _pv() -> Dict[str, Any]:
    return {k: v[0] for k, v in P.items()}


def _scaled(factor: float) -> Dict[str, Any]:
    """Parameters with every fraud signal probability multiplied by `factor`, at most 0.95."""
    p = _pv()
    p.update({name: min(0.95, p[name] * factor) for name in FRAUD_STRENGTH})
    return p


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
def _sessions(step: np.ndarray, rng: np.random.Generator, p: Dict[str, Any]) -> np.ndarray:
    """Group payments of the same hour into short sessions. Returns a session number per row."""
    n = len(step)
    order = np.lexsort((rng.random(n), step))
    sizes = rng.choice([1, 2, 3], size=n, p=p["session_size_probs"])
    starts = np.zeros(n, dtype=bool)
    ends = np.cumsum(sizes)
    starts[np.concatenate([[0], ends[ends < n]])] = True
    sorted_step = step[order]
    starts[1:] |= sorted_step[1:] != sorted_step[:-1]
    session = np.empty(n, dtype=np.int64)
    session[order] = np.cumsum(starts) - 1
    return session


def _customers(n_sessions: int, rng: np.random.Generator, p: Dict[str, Any]) -> Dict[str, Any]:
    """Draw customer profiles until they cover all sessions."""
    counts = []
    total = 0
    while total < n_sessions:
        draw = 1 + np.floor(rng.lognormal(p["sessions_lognorm_mean"], p["sessions_lognorm_sigma"], n_sessions // 10 + 10))
        counts.append(np.minimum(draw, p["sessions_max"]).astype(np.int64))
        total += int(counts[-1].sum())
    counts = np.concatenate(counts)
    k = int(np.searchsorted(np.cumsum(counts), n_sessions)) + 1
    counts = counts[:k]

    countries = np.array(list(COUNTRY_METADATA.keys()), dtype=object)
    weights = np.array([COUNTRY_METADATA[c][1] for c in countries], dtype=np.float64)
    weights /= weights.sum()
    billing = rng.choice(len(countries), size=k, p=weights)

    # Slots 0-2 are the customer's devices, slot 3 is a replacement for the main device.
    code = np.arange(k, dtype=np.int64)[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]
    per_country = np.maximum(1, k * 4 * p["shared_device_share"] * weights / p["shared_customers_per_device"]).astype(np.int64)
    pool_start = np.concatenate([[0], np.cumsum(per_country)[:-1]])
    pool_id = pool_start[billing][:, None] + (rng.random((k, 4)) * per_country[billing][:, None]).astype(np.int64)
    shared = rng.random((k, 4)) < p["shared_device_share"]
    code = np.where(shared, SHARED_BASE + pool_id, code)
    pool_mobile = rng.random(int(per_country.sum())) < p["mobile_share"]
    pool_browser = _device_browser(pool_mobile, rng, p)
    mobile = rng.random((k, 4)) < p["mobile_share"]
    browser = _device_browser(mobile.ravel(), rng, p).reshape(k, 4)
    mobile, browser = np.where(shared, pool_mobile[pool_id], mobile), np.where(shared, pool_browser[pool_id], browser)

    travels = rng.random(k) < p["traveller_share"]
    trip_start = rng.integers(1, LAST_STEP, k)
    trip_end = np.where(travels, trip_start + rng.integers(72, 241, k), 0)
    replaced = np.where(rng.random(k) < p["device_replaced_share"], rng.integers(1, LAST_STEP, k), LAST_STEP + 1)
    return {
        "n_cust": k, "sessions": counts, "spend": rng.standard_normal(k),
        "billing": billing, "n_dev": rng.choice([1, 2, 3], size=k, p=p["known_devices_weights"]),
        "dev_code": code, "dev_mobile": mobile, "dev_browser": browser, "replaced_step": replaced,
        "trip_start": trip_start, "trip_end": trip_end, "trip_country": rng.choice(len(countries), size=k, p=weights),
        "home_km": rng.lognormal(p["ip_home_lognorm_mean"], p["ip_home_lognorm_sigma"], k),
        "countries": countries, "weights": weights,
    }


def _device_browser(mobile: np.ndarray, rng: np.random.Generator, p: Dict[str, Any]) -> np.ndarray:
    n = len(mobile)
    return np.where(mobile, rng.choice(6, n, p=p["mobile_browser_probs"]), rng.choice(6, n, p=p["desktop_browser_probs"]))


def _declines(n: int, rng: np.random.Generator, p: Dict[str, Any]) -> np.ndarray:
    return np.minimum(rng.geometric(1.0 - p["decline_rate"], n) - 1, 12).astype(np.int16)


def _own_behaviour(cu: Dict[str, Any], cust: np.ndarray, step: np.ndarray, code_offset: int,
                   rng: np.random.Generator, p: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """How a customer behaves in a session: own device, usual place, occasional trip, VPN or gift."""
    n = len(cust)
    spare = cu["n_dev"][cust] - 1
    slot = np.where((spare > 0) & (rng.random(n) >= p["primary_device_use"]),
                    1 + (rng.random(n) * spare).astype(np.int64), 0)
    slot = np.where((slot == 0) & (step >= cu["replaced_step"][cust]), 3, slot)
    code, mobile, browser = (cu[name][cust, slot] for name in ("dev_code", "dev_mobile", "dev_browser"))
    one_off = rng.random(n) < p["one_off_device_rate"]
    code = np.where(one_off, ONE_OFF_BASE + code_offset + np.arange(n), code)
    channel, browser = _channel(mobile, browser, rng, p)

    billing = cu["billing"][cust]
    travelling = (step >= cu["trip_start"][cust]) & (step < cu["trip_end"][cust])
    ip = np.where(travelling, cu["trip_country"][cust], billing)
    vpn = rng.random(n) < p["vpn_session_rate"]
    ip = np.where(vpn, rng.choice(len(cu["weights"]), n, p=cu["weights"]), ip)
    ships_abroad = rng.random(n) < p["ship_country_diff"]
    shipping = np.where(ships_abroad, rng.choice(len(cu["weights"]), n, p=cu["weights"]), billing)
    return {
        "device_code": code, "channel": channel, "browser": browser, "billing": billing, "ip": ip,
        "shipping": shipping, "domestic": rng.random(n) < p["domestic_mismatch"],
        "local_km": cu["home_km"][cust] * rng.lognormal(0.0, p["ip_session_lognorm_sigma"], n),
        "far_km": np.clip(rng.normal(0.0, 180.0, n), -350.0, 350.0),
        "failed": _declines(n, rng, p),
    }


def _channel(mobile: np.ndarray, browser: np.ndarray, rng: np.random.Generator, p: Dict[str, Any]):
    in_app = mobile & (rng.random(len(mobile)) < p["app_share_on_mobile"])
    channel = np.where(in_app, APP, np.where(mobile, MOBILE_WEB, WEB))
    return channel, np.where(in_app, WEBVIEW, browser)


def _generate_base_events(step: np.ndarray, amount: np.ndarray, rng: np.random.Generator,
                          p: Dict[str, Any]) -> Dict[str, Any]:
    step = step.astype(np.int64)
    session = _sessions(step, rng, p)
    first_row = np.unique(session, return_index=True)[1]
    n_sessions = len(first_row)
    cu = _customers(n_sessions, rng, p)

    # Match sessions to customers by spending level: rank both sides, with noise on the session side.
    size = pd.Series(amount[first_row]).rank(method="first").to_numpy() / (n_sessions + 1)
    size = np.sqrt(12.0) * (size - 0.5)
    rho = p["spend_consistency"]
    level = rho * size + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_sessions)
    by_spend = np.argsort(cu["spend"], kind="stable")
    slots = np.repeat(by_spend, cu["sessions"][by_spend])
    slots = slots[np.sort(rng.permutation(len(slots))[:n_sessions])]
    cust_of_session = np.empty(n_sessions, dtype=np.int64)
    cust_of_session[np.argsort(level, kind="stable")] = slots

    own = _own_behaviour(cu, cust_of_session, step[first_row], 0, rng, p)
    ev = {name: values[session] for name, values in own.items()}
    ev["cust"] = cust_of_session[session]

    first_step = np.full(cu["n_cust"], LAST_STEP, dtype=np.int64)
    np.minimum.at(first_step, ev["cust"], step)
    k = cu["n_cust"]
    young = np.clip(rng.exponential(p["new_account_age_scale_days"], k), 0.1, 30.0)
    old = np.clip(rng.lognormal(p["established_age_lognorm_mean"], p["established_age_lognorm_sigma"], k), 1.0, p["age_max_days"])
    age0 = np.where(rng.random(k) < p["new_account_share"], young, old)
    ev.update(customers=cu, first_step=first_step, created_step=first_step - age0 * 24.0,
              payments=np.bincount(ev["cust"], minlength=k))
    return ev


# ----------------------------------------------------------------------------
# Stage 2: fraud attacks (the ONLY place the label is read)
# ----------------------------------------------------------------------------
def _attack_ids(step: np.ndarray, amount: np.ndarray, tx_type: np.ndarray) -> np.ndarray:
    """Pair the TRANSFER and the CASH_OUT of the same hour and amount into one attack."""
    rows = pd.DataFrame({"step": step, "amount": amount, "type": tx_type})
    rows["copy"] = rows.groupby(["step", "amount", "type"]).cumcount()
    return rows.groupby(["step", "amount", "copy"]).ngroup().to_numpy()


def _pick_customers(allowed: np.ndarray, first_step: np.ndarray, step: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick one allowed customer per attack who has already paid before it, if there is one."""
    chosen = rng.choice(allowed, size=len(step))
    for _ in range(200):
        late = first_step[chosen] >= step
        if not late.any():
            break
        chosen[late] = rng.choice(allowed, size=int(late.sum()))
    return chosen


def _inject_fraud_events(ev: Dict[str, Any], step: np.ndarray, amount: np.ndarray, tx_type: np.ndarray,
                         is_fraud: np.ndarray, rng: np.random.Generator, p: Dict[str, Any]) -> Dict[str, int]:
    rows = np.flatnonzero(is_fraud)
    attack = _attack_ids(step[rows], amount[rows], tx_type[rows])
    first = np.unique(attack, return_index=True)[1]
    n = len(first)
    when = step[rows][first].astype(np.int64)
    cu = ev["customers"]
    kind = rng.choice(3, size=n, p=p["fraud_archetype_probs"])
    stolen, mule = kind == 0, kind == 1

    paying = np.flatnonzero(ev["payments"] > 0)
    quiet = np.flatnonzero((ev["payments"] > 0) & (ev["payments"] <= 6))
    cust = _pick_customers(paying, ev["first_step"], when, rng)
    if len(quiet):
        cust = np.where(mule, _pick_customers(quiet, ev["first_step"], when, rng), cust)
    age = np.clip(rng.lognormal(p["mule_age_lognorm_mean"], p["mule_age_lognorm_sigma"], n), 0.1, 1500.0)
    ev["created_step"][cust[mule]] = np.minimum(ev["first_step"][cust[mule]], when[mule]) - age[mule] * 24.0

    # Start from the customer's own behaviour. A manipulated payer keeps all of it.
    own = _own_behaviour(cu, cust, when, len(step), rng, p)
    foreign_device = (stolen & (rng.random(n) < p["ato_p_attacker_device"])) | (mule & (rng.random(n) < p["mule_p_attacker_device"]))
    starts = rng.integers(1 - p["ring_active_hours"], LAST_STEP, p["ring_devices"])
    ring = _pick_ring_device(starts, when, p["ring_active_hours"], rng)
    use_ring = (rng.random(n) < p["ring_device_share"]) & (ring >= 0)
    ring_mobile = rng.random(p["ring_devices"]) < 0.5
    ring_browser = _device_browser(ring_mobile, rng, p)
    mobile = np.where(use_ring, ring_mobile[ring], rng.random(n) < 0.5)
    browser = np.where(use_ring, ring_browser[ring], _device_browser(mobile, rng, p))
    channel, browser = _channel(mobile, browser, rng, p)
    headless = (rng.random(n) < p["attacker_headless"]) & (channel != APP)
    browser = np.where(headless, HEADLESS, browser)
    code = np.where(use_ring, RING_BASE + ring, ATTACKER_BASE + np.arange(n))
    for name, value in (("device_code", code), ("channel", channel), ("browser", browser)):
        own[name] = np.where(foreign_device, value, own[name])

    abroad = stolen & (rng.random(n) < p["ato_p_foreign_ip"])
    own["ip"] = np.where(abroad, rng.choice(len(cu["weights"]), n, p=cu["weights"]), own["ip"])
    failed = stolen & (rng.random(n) < p["ato_p_failed"])
    own["failed"] = np.where(failed, np.minimum(1 + rng.poisson(p["ato_failed_lam"], n), 12), own["failed"]).astype(np.int16)
    drop = (stolen & (rng.random(n) < p["ato_p_drop_address"])) | (mule & (rng.random(n) < p["mule_p_drop_address"]))
    own["domestic"] = own["domestic"] | drop

    index = np.searchsorted(np.arange(n), attack)
    for name, values in own.items():
        ev[name][rows] = values[index]
    ev["cust"][rows] = cust[index]
    counts = {"attacks": n, "stolen_credentials": int(stolen.sum()), "mule_account": int(mule.sum()),
              "manipulated_payer": int((kind == 2).sum()), "attacker_device": int(foreign_device.sum()),
              "ring_device": int((foreign_device & use_ring).sum())}
    return counts


def _pick_ring_device(starts: np.ndarray, when: np.ndarray, active: int, rng: np.random.Generator) -> np.ndarray:
    """A random ring device in use at the time of each attack, or -1."""
    ring = np.full(len(when), -1, dtype=np.int64)
    for hour in np.unique(when):
        live = np.flatnonzero((starts <= hour) & (hour < starts + active))
        if len(live):
            here = when == hour
            ring[here] = rng.choice(live, size=int(here.sum()))
    return ring


# ----------------------------------------------------------------------------
# Stage 3: history-derived columns (label-free)
# ----------------------------------------------------------------------------
def _assemble_columns(ev: Dict[str, Any], step: np.ndarray, p: Dict[str, Any]) -> pd.DataFrame:
    n = len(step)
    step = step.astype(np.int64)
    cust = ev["cust"].astype(np.int64)
    key = cust * 1024 + step
    order = np.argsort(key, kind="stable")  # within one hour, the PaySim row order is the order of payments
    ks, cs, ss = key[order], cust[order], step[order]
    position = np.arange(n)

    first = np.ones(n, dtype=bool)
    first[1:] = cs[1:] != cs[:-1]
    first_step = np.maximum.accumulate(np.where(first, position, 0))
    created = np.minimum(ev["created_step"][cs], ss[first_step])
    age_days = np.clip((ss - created) / 24.0, 0.1, p["age_max_days"])
    prev = np.zeros(n, dtype=np.int64)
    prev[1:] = ss[:-1]
    since = np.where(first, np.minimum(age_days * 24.0, 2160.0), np.clip(ss - prev, 0.25, 2160.0))
    prior_1h = position - np.searchsorted(ks, cs * 1024 + np.maximum(ss - 1, 0), side="left")
    prior_24h = position - np.searchsorted(ks, cs * 1024 + np.maximum(ss - 24, 0), side="left")
    use = pd.DataFrame({"c": cs, "d": ev["device_code"][order], "s": ss})
    seen = use.duplicated(["c", "d"]).to_numpy()
    device_age = ss - use.groupby(["c", "d"], sort=False)["s"].transform("first").to_numpy()
    del use

    inv = np.empty(n, dtype=np.int64)
    inv[order] = position
    cu = ev["customers"]
    countries = cu["countries"]
    lats = np.array([COUNTRY_METADATA[c][2] for c in countries])
    lons = np.array([COUNTRY_METADATA[c][3] for c in countries])
    bi, si, ii = ev["billing"], ev["shipping"], ev["ip"]
    far = _haversine_km(lats[ii], lons[ii], lats[bi], lons[bi]) + ev["far_km"]
    local_cap = np.where(countries[bi] == "SG", 40.0, 450.0)
    distance = np.where(ii == bi, np.minimum(ev["local_km"], local_cap), far)
    hour = (step % 24).astype(np.int8)

    return pd.DataFrame({
        "customer_id": pd.Series(cust, dtype="int64").map("CUS_{:07d}".format).astype("string"),
        "account_age_days": age_days[inv].astype(np.float32),
        "device_id": pd.Series(_device_strings(ev["device_code"]), dtype="string"),
        "is_new_device": ((~seen) & (~first))[inv].astype(np.int8),
        "device_age_hours": device_age[inv].astype(np.float32),
        "browser_family": pd.Series(BROWSERS[ev["browser"]], dtype="string"),
        "channel": pd.Series(CHANNELS[ev["channel"]], dtype="string"),
        "billing_country": pd.Series(countries[bi], dtype="string"),
        "shipping_country": pd.Series(countries[si], dtype="string"),
        "shipping_billing_mismatch": ((si != bi) | ev["domestic"]).astype(np.int8),
        "ip_country": pd.Series(countries[ii], dtype="string"),
        "ip_to_billing_distance_km": np.clip(distance, 1.0, 19500.0).astype(np.float32),
        "failed_payment_attempts_24h": ev["failed"].astype(np.int16),
        "prior_tx_count_1h": np.minimum(prior_1h, 30)[inv].astype(np.int16),
        "prior_tx_count_24h": np.minimum(prior_24h, 60)[inv].astype(np.int16),
        "time_since_last_tx_hours": since[inv].astype(np.float32),
        "is_first_customer_tx": first[inv].astype(np.int8),
        "tx_hour_of_day": hour,
        "is_night_tx": ((hour >= 0) & (hour <= 5)).astype(np.int8),
    })[SYNTHETIC_COLUMNS]


# ----------------------------------------------------------------------------
# Stage 4: telemetry imperfections (label-free)
# ----------------------------------------------------------------------------
def _add_telemetry_imperfections(cols: pd.DataFrame, rng: np.random.Generator, p: Dict[str, Any]) -> None:
    n = len(cols)
    in_app = (cols["channel"] == "mobile_app").to_numpy(dtype=bool)
    geo = rng.random(n) < np.where(in_app, p["geoip_timeout_app"], p["geoip_timeout_web"])
    cols.loc[geo, "ip_country"] = pd.NA
    cols.loc[geo, "ip_to_billing_distance_km"] = np.nan
    ua = (~in_app) & (rng.random(n) < p["ua_blocked_rate"])
    cols.loc[ua, "browser_family"] = pd.NA
    noisy = np.flatnonzero(rng.random(n) < p["channel_noise_rate"])
    clean = cols["channel"].to_numpy(dtype=object)[noisy]
    style = rng.integers(0, 3, len(noisy))
    cols.iloc[noisy, cols.columns.get_loc("channel")] = [
        (c.upper(), f"{c} ", f" {c.capitalize()}")[s] for c, s in zip(clean, style)]
    cols.loc[rng.random(n) < p["age_sentinel_rate"], "account_age_days"] = -1.0
    dist_s = (~geo) & (rng.random(n) < p["dist_sentinel_rate"])
    cols.loc[dist_s, "ip_to_billing_distance_km"] = -999.0


def build_synthetic_columns(step: np.ndarray, amount: np.ndarray, tx_type: np.ndarray, is_fraud: Optional[np.ndarray],
                            seed: int = RANDOM_SEED, p: Optional[Dict[str, Any]] = None,
                            ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run stages 1-4. `is_fraud` is passed ONLY to stage 2; None skips the attacks."""
    p = p or _pv()
    ev = _generate_base_events(step, amount, np.random.default_rng(seed), p)
    counts: Dict[str, int] = {}
    if is_fraud is not None:
        counts = _inject_fraud_events(ev, step, amount, tx_type, is_fraud, np.random.default_rng(seed + 1), p)
    customers = int((ev["payments"] > 0).sum())
    cols = _assemble_columns(ev, step, p)
    _add_telemetry_imperfections(cols, np.random.default_rng(seed + 2), p)
    return cols, {"customers_total": customers, "fraud_archetype_counts": counts}


# ----------------------------------------------------------------------------
# Validation and design doc
# ----------------------------------------------------------------------------
def _multi_auc(s: pd.DataFrame, y: np.ndarray, seed: int) -> Dict[str, float]:
    """Context columns only (no amount, balance, type or hour), train step <= 340, test step > 340."""
    X = s[MULTI_COLS].copy()
    for c in ("browser_family", "channel", "billing_country", "shipping_country", "ip_country"):
        X[c] = X[c].astype("category").cat.codes
    tr = (s["step"] <= 340).to_numpy()
    model = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(X[tr], y[tr])
    prob = model.predict_proba(X[~tr])[:, 1]
    return {"roc_auc": round(float(roc_auc_score(y[~tr], prob)), 4),
            "ap_on_sample": round(float(average_precision_score(y[~tr], prob)), 4),
            "holdout_fraud_rate_on_sample": round(float(y[~tr].mean()), 4)}


def _validate_leakage(df: pd.DataFrame, seed: int, p: Dict[str, Any], alternatives: Dict[str, pd.DataFrame],
                      sample_idx: np.ndarray) -> Dict[str, Any]:
    """Check single columns, then the context columns together under each strength scenario."""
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
        if col in DRAWN_NUMERIC and single[col]["directional_roc_auc"] > p["max_single_auc"]:
            raise AssertionError(f"Single-feature leakage in {col}: {single[col]['directional_roc_auc']}")

    scenarios = {"base": _multi_auc(s, y, seed)}
    for name, cols in alternatives.items():
        frame = pd.concat([s[["step"]].reset_index(drop=True), cols.reset_index(drop=True)], axis=1)
        scenarios[name] = _multi_auc(frame, y, seed)
    for name, result in scenarios.items():
        print(f"[validate] {name:9s} context-only ROC-AUC={result['roc_auc']:.4f} AP={result['ap_on_sample']:.4f}")
    base, floor = scenarios["base"], scenarios["no_attacks"]
    multi = {**base, "no_event_floor_roc_auc": floor["roc_auc"], "no_event_floor_ap": floor["ap_on_sample"],
             "event_lift_over_floor_auc": round(base["roc_auc"] - floor["roc_auc"], 4), "scenarios": scenarios}

    young = (df["account_age_days"] >= 0) & (df["account_age_days"] <= 7.0)
    lift = float(df.loc[young, "isFraud"].mean() / df["isFraud"].mean())
    print(f"  - account_age 0-7d subgroup lift={lift:.2f}x")
    if lift >= p["max_group_lift"]:
        raise AssertionError(f"account_age 0-7d lift={lift:.2f}x")
    return {"single": single, "multivariate": multi, "age_0_7d_lift": round(lift, 2)}


def _write_design_doc(summary: Dict[str, Any], doc_path: str, params_csv: str) -> None:
    rows = [{"parameter": k, "value": json.dumps(v[0]), "source": v[1], "reason": v[2]} for k, v in P.items()]
    Path(params_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(params_csv, index=False)

    table = "\n".join(f"| `{r['parameter']}` | {r['value']} | {r['source']} | {r['reason']} |" for r in rows)
    sources = "\n".join(f"- [{name}]({url}). {fact}" for name, (url, fact) in SOURCES.items())
    val = summary["validation"]
    scenarios = val["multivariate"]["scenarios"]
    names = {"no_attacks": "No attacks (stage 2 skipped)", "weak": f"Weak, signals x {SCENARIOS['weak']}",
             "base": "Base, used in the project", "strong": f"Strong, signals x {SCENARIOS['strong']}"}
    strength = "\n".join(f"| {label} | {scenarios[key]['roc_auc']:.3f} | {scenarios[key]['ap_on_sample']:.3f} |"
                         for key, label in names.items())
    single = "\n".join(f"| `{c}` | {d['directional_roc_auc']:.3f} |" for c, d in val["single"].items())
    n = summary["fraud_archetype_counts"]
    md = f"""# Synthetic Data Design

Generated by `src/data/generate_synthetic.py`. Do not edit by hand. Change the parameter table or the text in that file and run it again.

Data version **{summary['data_version']}**: {summary['raw_rows']:,} payments, {summary['customers_total']:,} synthetic customers, {n['attacks']:,} attacks.

## 1. Why synthetic data
PaySim is a mobile-money simulator. It has amounts, balances and fraud labels, but no device, IP address, shipping address or account history. The generator adds {len(SYNTHETIC_COLUMNS)} columns that an e-commerce platform would see at checkout.

## 2. How the data is generated
{PROCESS_TEXT}
In this run: {n['stolen_credentials']:,} attacks with stolen credentials, {n['mule_account']:,} through mule accounts and {n['manipulated_payer']:,} with a manipulated payer. {n['attacker_device']:,} attacks came from a device of the attacker, and {n['ring_device']:,} of those reused a ring device.

**Use of the label.** Only `_inject_fraud_events` reads `isFraud`, and the validation step reads it after generation. A test checks this.

## 3. What the parameters are based on
{sources}

All other values are team assumptions and are marked as such. The parameters were set before any model was trained on this version and were not tuned to a score.

| Parameter | Value | Source | Reason |
| --- | --- | --- | --- |
{table}

## 4. Checks
**How strong are the synthetic signals?** A gradient boosting model sees only the synthetic columns, without amount, balance, type or hour. It trains on steps up to 340 and is tested on later steps, on a sample with all frauds and {P['validation_legit_sample'][0]:,} legitimate payments.

| Scenario | ROC-AUC | Average precision |
| --- | ---: | ---: |
{strength}

The first row is not leakage. Fraud in PaySim is spread evenly over the day while normal traffic drops at night, so even label-free activity columns carry a little information.

**Does one column give the answer away?** Generation stops if a drawn column alone goes above {P['max_single_auc'][0]}. `tx_hour_of_day` and `is_night_tx` come from the PaySim clock.

| Column | ROC-AUC alone |
| --- | ---: |
{single}

Accounts of at most 7 days have {val['age_0_7d_lift']} times the average fraud rate. Generation stops at {P['max_group_lift'][0]:g} times.

## 5. Limits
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

    step, amount, tx_type = df["step"].to_numpy(), df["amount"].to_numpy(), df["type"].to_numpy(dtype=object)
    is_fraud = df["isFraud"].to_numpy() == 1
    legit = np.random.default_rng(seed + 10).choice(
        np.flatnonzero(~is_fraud), size=min(p["validation_legit_sample"], n_rows - n_fraud), replace=False)
    sample_idx = np.concatenate([np.flatnonzero(is_fraud), legit])

    # Same seed with no attacks, weaker signals and stronger signals, kept only for the validation sample
    alternatives = {}
    for name in ("no_attacks", "weak", "strong"):
        params = _scaled(SCENARIOS.get(name, 1.0))
        other, _ = build_synthetic_columns(step, amount, tx_type, None if name == "no_attacks" else is_fraud, seed, params)
        alternatives[name] = other.iloc[sample_idx][MULTI_COLS]
        del other
    cols, info = build_synthetic_columns(step, amount, tx_type, is_fraud, seed, p)
    df = pd.concat([df, cols], axis=1)
    del cols

    print("[validate] Leakage checks...")
    validation = _validate_leakage(df, seed, p, alternatives, sample_idx)
    del alternatives

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[save] Writing enriched Parquet to {out_p}...")
    df.to_parquet(out_p, index=False, compression="snappy")

    summary = {
        "data_version": DATA_VERSION,
        "generator": "v3 sessions, customers and paired attacks",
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
