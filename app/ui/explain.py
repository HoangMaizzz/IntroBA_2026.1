"""Presentation helpers for the analyst console.

Translate model outputs (SHAP feature names, calibrated probabilities, timestamps) into the language a
fraud analyst actually works with: plain-English reasons, a priority tier, queue age vs. SLA.
Pure functions (no Streamlit / network) so they can be unit-tested.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# Assumed operating parameters of the (simulated) review team. Shown in the UI as assumptions.
SLA_HOURS = 4.0
PRIORITY_BANDS: List[Tuple[float, str]] = [
    (100_000.0, "P1 · Critical"),
    (10_000.0, "P2 · High"),
    (1_000.0, "P3 · Medium"),
    (0.0, "P4 · Low"),
]

MODEL_LABELS = {
    "xgb": "XGBoost (champion)",
    "dl_tabular_resnet_focal": "TabularResNet (deep learning)",
    "gbdt_dl_blend": "Hybrid blend (80% XGB + 20% DL)",
}

# SHAP feature name -> reasoning group (several engineered features describe the same real-world signal)
FEATURE_GROUP: Dict[str, str] = {
    "type": "type", "is_high_risk_type": "type",
    "oldbalanceOrg": "balance", "is_zero_oldbalance_org": "balance",
    "amount": "amount", "is_extreme_amount": "amount", "is_zero_amount": "amount",
    "is_new_device": "device", "dev_hist_tx_count": "device", "dev_hist_amount_mean": "device",
    "dev_amount_ratio_to_hist": "device", "dev_tx_prev_step": "device",
    "new_device_x_shipping_mismatch": "device_ship",
    "account_age_days": "age", "is_missing_age_sentinel": "age", "ip_mismatch_div_account_age": "ip_young",
    "ip_billing_mismatch": "geo_ip", "ip_country": "geo_ip", "ip_to_billing_distance_km": "geo_ip",
    "is_missing_geoip": "geo_ip",
    "shipping_billing_mismatch": "geo_ship", "shipping_country_mismatch": "geo_ship",
    "shipping_country": "geo_ship", "billing_country": "geo_ship",
    "failed_payment_attempts_24h": "failed", "failed_attempts_x_log_amount": "failed",
    "prior_tx_count_24h": "velocity", "velocity_burst_score": "velocity", "time_since_last_tx_hours": "velocity",
    "tx_hour_of_day": "hour", "is_night_tx": "hour", "hour_sin": "hour", "hour_cos": "hour",
    "channel": "channel", "browser_family": "channel", "is_missing_browser": "channel",
    "oldbalanceDest": "dest", "is_zero_oldbalance_dest": "dest", "dest_hist_tx_count": "dest",
    "dest_hist_amount_mean": "dest", "dest_is_new_counterparty": "dest", "is_merchant_dest": "dest",
}


def usd(v: float) -> str:
    return f"${v:,.0f}"


def fmt_prob(p: float) -> str:
    """Human-readable probability (analysts do not read 0.00034 – they read 0.03%)."""
    if p >= 0.995:
        return ">99%"
    if p >= 0.01:
        return f"{p * 100:.1f}%"
    if p >= 0.0001:
        return f"{p * 100:.2f}%"
    return "<0.01%"


def fmt_thr(p: float) -> str:
    """Threshold formatting: keep enough precision so 0.0079% does not collapse to '<0.01%'."""
    pct = p * 100.0
    if pct >= 10:
        return f"{pct:.0f}%"
    if pct >= 1:
        return f"{pct:.1f}%"
    return f"{pct:.4f}%"


def priority_for(expected_loss: float, decision: str) -> str:
    if decision == "AUTO_BLOCK":
        return "BLOCKED"
    if decision == "AUTO_APPROVE":
        return "—"
    for floor, label in PRIORITY_BANDS:
        if expected_loss >= floor:
            return label
    return PRIORITY_BANDS[-1][1]


def age_minutes(created_at_iso: str, now: Optional[datetime] = None) -> float:
    created = datetime.fromisoformat(created_at_iso)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - created).total_seconds() / 60.0)


def fmt_age(minutes: float) -> str:
    h, m = divmod(int(round(minutes)), 60)
    return f"{h}h {m:02d}m" if h else f"{m}m"


def sla_label(minutes: float) -> str:
    if minutes >= SLA_HOURS * 60:
        return "🔴 SLA breached"
    if minutes >= SLA_HOURS * 60 * 0.75:
        return "🟠 SLA at risk"
    return "🟢 Within SLA"


def _num(payload: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = payload.get(key, default)
        return float(default if v is None else v)
    except (TypeError, ValueError):
        return default


def _describe(group: str, payload: Dict[str, Any], up: bool) -> Tuple[str, str]:
    """Return (long sentence, short tag) for one reasoning group, using the transaction's own values."""
    tx_type = str(payload.get("type", "?"))
    amount = _num(payload, "amount")
    old_org = _num(payload, "oldbalanceOrg")
    old_dest = _num(payload, "oldbalanceDest")
    age = _num(payload, "account_age_days", 180.0)
    bill = str(payload.get("billing_country", "?"))
    ship = str(payload.get("shipping_country", "?"))
    ip_c = str(payload.get("ip_country", "?"))
    dist = _num(payload, "ip_to_billing_distance_km")
    failed = int(_num(payload, "failed_payment_attempts_24h"))
    prior = int(_num(payload, "prior_tx_count_24h"))
    tsl = _num(payload, "time_since_last_tx_hours", 24.0)
    hour = int(_num(payload, "tx_hour_of_day", 12))
    channel = str(payload.get("channel", "?"))
    browser = str(payload.get("browser_family", "?"))

    # Wording rule: a sentence is only value-specific when the transaction's own values support it
    # (e.g. "large amount" only if the amount is large). Otherwise fall back to a neutral model-based phrase,
    # because tree models are non-monotonic and a SHAP sign alone does not prove a value is "high" or "low".
    def generic(label: str) -> Tuple[str, str]:
        return (
            (f"{label} raises the score for this profile", label)
            if up else (f"{label} is not a risk driver here", label)
        )

    if group == "type":
        if tx_type in ("TRANSFER", "CASH_OUT") and up:
            return (f"{tx_type} is a transaction type that carries most historical fraud", "High-fraud type")
        if tx_type in ("PAYMENT", "CASH_IN", "DEBIT") and not up:
            return (f"{tx_type} is a low-fraud transaction type", "Low-fraud type")
        return generic(f"Transaction type ({tx_type})")
    if group == "balance":
        ratio = amount / old_org if old_org > 0 else 0.0
        if up and ratio >= 0.9:
            return (f"Moves {min(ratio, 9.99):.0%} of the sender's balance ({usd(amount)} of {usd(old_org)}) — account-drain pattern", "Balance drain")
        if up and old_org == 0:
            return ("Sender balance is reported as zero", "Zero sender balance")
        if not up and old_org >= 1.5 * amount > 0:
            return (f"Sender balance ({usd(old_org)}) comfortably covers the amount", "Healthy balance")
        return generic(f"Sender balance ({usd(old_org)})")
    if group == "amount":
        if up and amount >= 100_000:
            return (f"Large amount ({usd(amount)})", "Large amount")
        if not up and amount < 10_000:
            return (f"Modest amount ({usd(amount)})", "Modest amount")
        return generic(f"Amount ({usd(amount)})")
    if group == "device":
        if up and int(_num(payload, "is_new_device")) == 1:
            return ("First time this device is seen on the account", "New device")
        if not up and int(_num(payload, "is_new_device")) == 0 and _num(payload, "dev_hist_tx_count") > 0:
            return ("Familiar device with a normal history", "Known device")
        return generic("Device history")
    if group == "device_ship":
        if up:
            return ("New device combined with a shipping/billing mismatch", "New device + address mismatch")
        return generic("New-device / address combination")
    if group == "age":
        if up and age < 90:
            return (f"Account is only {age:.0f} days old", "Young account")
        if not up and age >= 90:
            return (f"Established account ({age:.0f} days old)", "Established account")
        return generic(f"Account age ({age:.0f} days)")
    if group == "ip_young":
        if up:
            return (f"IP country ({ip_c}) differs from billing ({bill}) on an account only {age:.0f} days old", "Foreign IP, young account")
        return generic("IP vs. account-age pattern")
    if group == "geo_ip":
        if up and (ip_c != bill or dist >= 500):
            return (f"IP is in {ip_c}, {dist:,.0f} km from the billing address ({bill})", "IP far from billing")
        if not up and ip_c == bill:
            return ("IP location is consistent with the billing address", "IP consistent")
        return generic("IP location")
    if group == "geo_ship":
        if up and ship != bill:
            return (f"Shipping country ({ship}) differs from billing ({bill})", "Ship ≠ bill country")
        if not up and ship == bill:
            return ("Shipping and billing addresses match", "Addresses match")
        return generic("Shipping / billing countries")
    if group == "failed":
        if up and failed >= 1:
            return (f"{failed} failed payment attempt(s) in the last 24h", "Failed attempts")
        if not up and failed == 0:
            return ("No recent failed payment attempts", "No failed attempts")
        return generic("Failed attempts")
    if group == "velocity":
        if up and (prior >= 2 or tsl < 2.0):
            return (f"{prior} other transaction(s) in 24h, the last one {tsl:.1f}h ago — burst pattern", "Velocity burst")
        if not up and prior <= 1 and tsl >= 6.0:
            return ("Normal transaction pace for this account", "Normal pace")
        return generic("Transaction velocity")
    if group == "hour":
        if up and (hour <= 5 or hour >= 23):
            return (f"Initiated at {hour:02d}:00, an unusual hour", "Odd hour")
        if not up and 8 <= hour <= 22:
            return (f"Initiated at {hour:02d}:00, within usual hours", "Usual hours")
        return generic(f"Time of day ({hour:02d}:00)")
    if group == "channel":
        return generic(f"Channel/browser ({channel}, {browser})")
    if group == "dest":
        if up and old_dest == 0:
            return ("Recipient account was empty before this transfer", "Empty recipient")
        if not up and old_dest > 0:
            return ("Recipient looks like an established account", "Established recipient")
        return generic("Recipient profile")
    return (group.replace("_", " "), group.replace("_", " "))


def humanize_factors(
    factors: List[Dict[str, Any]], payload: Dict[str, Any]
) -> Dict[str, List[Dict[str, Any]]]:
    """Group the model's top SHAP drivers into plain-English reasons.

    Returns {"up": [...risk-increasing reasons...], "down": [...reassuring reasons...]}; each reason has
    `text`, `short` and `impact` (summed SHAP log-odds of the features folded into that reason).
    """
    grouped: "OrderedDict[str, float]" = OrderedDict()
    for f in factors:
        g = FEATURE_GROUP.get(f["feature"], f["feature"])
        grouped[g] = grouped.get(g, 0.0) + float(f["shap_value"])

    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []
    for g, impact in sorted(grouped.items(), key=lambda kv: -abs(kv[1])):
        is_up = impact >= 0
        text, short = _describe(g, payload, is_up)
        (up if is_up else down).append({"group": g, "text": text, "short": short, "impact": round(impact, 3)})
    return {"up": up, "down": down}


def model_agreement(
    comparison_scores: Dict[str, float], thresholds: Dict[str, Dict[str, float]]
) -> List[Dict[str, Any]]:
    """Per-model verdict: would this model on its own send the case to a human (score >= its tau_review)?"""
    rows = []
    for key, score in comparison_scores.items():
        tau = float(thresholds.get(key, {}).get("tau_review", 0.0))
        blk = float(thresholds.get(key, {}).get("tau_block", 1.0))
        verdict = "Block" if score >= blk else ("Review" if score >= tau else "Approve")
        rows.append({
            "key": key,
            "model": MODEL_LABELS.get(key, key),
            "score": float(score),
            "verdict": verdict,
            "escalates": verdict != "Approve",
        })
    return rows
