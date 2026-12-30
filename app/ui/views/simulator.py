"""Try a payment: change any detail and the deployed model scores it again."""

from __future__ import annotations

import json
from html import escape
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any, Dict

import requests
import streamlit as st

from app.ui import components
from app.ui.client import api_get, api_post
from app.ui.explain import fmt_prob, humanize_factors, usd
from app.ui.theme import DECISIONS, signal_bars
from app.ui.views.review import models_table
from app.ui.views.shell import go, header, open_case, scoring_model

SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "Usual purchase on the phone app": {
        "type": "PAYMENT", "amount": 1850.0, "oldbalanceOrg": 42000.0, "oldbalanceDest": 0.0,
        "account_age_days": 420.0, "is_new_device": 0, "browser_family": "MobileWebView", "channel": "mobile_app",
        "billing_country": "US", "shipping_country": "US", "ip_country": "US",
        "ip_to_billing_distance_km": 18.0, "failed_payment_attempts_24h": 0, "prior_tx_count_24h": 0,
        "prior_tx_count_1h": 0, "time_since_last_tx_hours": 72.0, "tx_hour_of_day": 15, "nameDest": "M55443322",
        "dev_hist_tx_count": 14.0, "dev_hist_amount_mean": 1650.0, "device_age_hours": 400.0,
        "dev_other_customers": 0, "cust_hist_tx_count": 16, "cust_hist_amount_mean": 1700.0,
    },
    "Stolen login empties the account": {
        "type": "TRANSFER", "amount": 1450000.0, "oldbalanceOrg": 1450000.0, "oldbalanceDest": 0.0,
        "account_age_days": 610.0, "is_new_device": 1, "browser_family": "Chrome", "channel": "web",
        "billing_country": "US", "shipping_country": "US", "ip_country": "DE",
        "ip_to_billing_distance_km": 7600.0, "failed_payment_attempts_24h": 3, "prior_tx_count_24h": 1,
        "prior_tx_count_1h": 1, "time_since_last_tx_hours": 0.4, "tx_hour_of_day": 3, "nameDest": "C99887766",
        "dev_hist_tx_count": 0.0, "dev_hist_amount_mean": 0.0, "device_age_hours": 0.0,
        "dev_other_customers": 1, "cust_hist_tx_count": 11, "cust_hist_amount_mean": 96000.0,
    },
    "Mule account cashes out": {
        "type": "CASH_OUT", "amount": 620000.0, "oldbalanceOrg": 620000.0, "oldbalanceDest": 12000.0,
        "account_age_days": 12.0, "is_new_device": 0, "browser_family": "Chrome", "channel": "mobile_web",
        "billing_country": "GB", "shipping_country": "GB", "ip_country": "GB",
        "ip_to_billing_distance_km": 40.0, "failed_payment_attempts_24h": 0, "prior_tx_count_24h": 2,
        "prior_tx_count_1h": 1, "time_since_last_tx_hours": 0.3, "tx_hour_of_day": 13, "nameDest": "C44556677",
        "dev_hist_tx_count": 3.0, "dev_hist_amount_mean": 45000.0, "device_age_hours": 160.0,
        "dev_other_customers": 2, "cust_hist_tx_count": 2, "cust_hist_amount_mean": 52000.0,
    },
    "Honest customer travelling": {
        "type": "TRANSFER", "amount": 180000.0, "oldbalanceOrg": 515000.0, "oldbalanceDest": 240000.0,
        "account_age_days": 900.0, "is_new_device": 0, "browser_family": "Safari", "channel": "mobile_web",
        "billing_country": "VN", "shipping_country": "VN", "ip_country": "SG",
        "ip_to_billing_distance_km": 1100.0, "failed_payment_attempts_24h": 0, "prior_tx_count_24h": 1,
        "prior_tx_count_1h": 0, "time_since_last_tx_hours": 4.0, "tx_hour_of_day": 11, "nameDest": "C11223344",
        "dev_hist_tx_count": 9.0, "dev_hist_amount_mean": 150000.0, "device_age_hours": 380.0,
        "dev_other_customers": 0, "cust_hist_tx_count": 9, "cust_hist_amount_mean": 150000.0,
    },
}
CARDS = {
    "Usual purchase on the phone app": "Known customer, known device, small amount",
    "Stolen login empties the account": "New device abroad moves the whole balance at 3 am",
    "Mule account cashes out": "A 12-day-old account withdraws everything",
    "Honest customer travelling": "Good customer pays from another country",
}
REAL = {"Approved": "AUTO_APPROVE", "Held for review": "MANUAL_REVIEW", "Blocked": "AUTO_BLOCK"}
COUNTRIES = {  # rough centres (latitude, longitude), used for the IP distance
    "US": (39, -98), "GB": (52.5, -1.5), "DE": (51.2, 10.3), "FR": (46.8, 2.4), "CA": (56, -106), "AU": (-25, 134),
    "VN": (16, 106.5), "SG": (1.35, 103.8), "JP": (36.5, 138.5), "BR": (-10, -52), "MX": (23.5, -102),
    "IN": (22, 79), "NG": (9.5, 8), "RU": (61, 95), "ID": (-1, 113.5),
}
TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
CHANNELS = ["mobile_app", "web", "mobile_web"]
BROWSERS = ["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless", "Unknown"]
HEADLINE = {
    "AUTO_APPROVE": ("Approved automatically", "The customer pays and notices nothing."),
    "MANUAL_REVIEW": ("Needs a person", "The payment is held until an analyst decides."),
    "AUTO_BLOCK": ("Blocked automatically", "The payment is declined on the spot."),
}


def distance_km(a: str, b: str) -> float:
    """Great-circle distance between two countries' centres."""
    (la, lo), (lb, lp) = COUNTRIES[a], COUNTRIES[b]
    h = sin(radians(lb - la) / 2) ** 2 + cos(radians(la)) * cos(radians(lb)) * sin(radians(lp - lo) / 2) ** 2
    return round(12742 * asin(sqrt(h)), 0)


@st.cache_data(show_spinner=False)
def real_payment(decision: str) -> Dict[str, Any]:
    """The clearest test payment of each kind: safest approval, riskiest block, a mid-range review."""
    cases = json.loads(Path("artifacts/demo_transactions.json").read_text(encoding="utf-8"))
    matching = sorted((c for c in cases if c["decision"] == decision), key=lambda c: c["offline_probability"])
    return matching[{"AUTO_APPROVE": 0, "MANUAL_REVIEW": len(matching) // 2, "AUTO_BLOCK": -1}[decision]]["transaction"]


def _pick(name: str) -> None:
    st.session_state["try_start"] = name
    st.session_state["try_real"] = None


def _pick_real() -> None:
    if st.session_state["try_real"]:
        st.session_state["try_start"] = f"real:{REAL[st.session_state['try_real']]}"


def _form(start: str, base: Dict[str, Any]) -> Dict[str, Any]:
    """Input fields, filled from the starting payment. Fields that are not shown keep the starting values."""
    def key(name: str) -> str:
        return f"try_{start}_{name}"

    def pick(box: Any, label: str, options: list, field: str, **kw: Any) -> Any:
        value = base.get(field) or "Unknown"
        options = options if value in options else [*options, value]
        return box.selectbox(label, options, index=options.index(value), key=key(field), **kw)

    def number(box: Any, label: str, field: str, step: float = 1000.0, **kw: Any) -> float:
        return box.number_input(label, 0.0, value=float(base.get(field) or 0), step=step, key=key(field), format="%.0f", **kw)

    tx = dict(base)
    st.markdown("#### Payment")
    st.caption("The model scores the payment again after every change. Release a slider, or press Enter after typing a number.")
    a, b = st.columns(2)
    tx["type"] = pick(a, "Type", TYPES, "type", format_func=lambda t: t.replace("_", " ").capitalize())
    tx["amount"] = number(b, "Amount ($)", "amount")
    a, b = st.columns(2)
    tx["oldbalanceOrg"] = number(a, "Sender's balance ($)", "oldbalanceOrg")
    tx["oldbalanceDest"] = number(b, "Recipient's balance ($)", "oldbalanceDest")
    tx["tx_hour_of_day"] = st.slider("Time of day", 0, 23, int(base["tx_hour_of_day"]), key=key("hour"), format="%d:00")

    st.markdown("#### Customer and device")
    a, b = st.columns(2)
    tx["account_age_days"] = number(a, "Account age (days)", "account_age_days", 10.0)
    tx["cust_hist_amount_mean"] = number(b, "Usual amount ($)", "cust_hist_amount_mean")
    tx["is_new_device"] = int(st.toggle("First time on this device", bool(base["is_new_device"]), key=key("device")))
    tx["failed_payment_attempts_24h"] = st.slider(
        "Failed attempts in 24 hours", 0, 10, min(10, int(base["failed_payment_attempts_24h"])), key=key("failed"))

    st.markdown("#### Location")
    a, b, c = st.columns(3)
    countries = list(COUNTRIES)
    tx["billing_country"] = pick(a, "Billing", countries, "billing_country")
    tx["shipping_country"] = pick(b, "Shipping", countries, "shipping_country")
    tx["ip_country"] = pick(c, "IP address", countries, "ip_country")
    if tx["shipping_country"] != base["shipping_country"] or tx["billing_country"] != base["billing_country"]:
        tx["shipping_billing_mismatch"] = int(tx["shipping_country"] != tx["billing_country"])
    bill, ip = tx["billing_country"], tx["ip_country"]
    if (bill, ip) == (base["billing_country"], base.get("ip_country") or "Unknown"):
        km = float(base.get("ip_to_billing_distance_km") or 0)
    else:
        km = 25.0 if bill == ip else distance_km(bill, ip) if ip in COUNTRIES else 0.0

    with st.expander("More details"):
        a, b = st.columns(2)
        tx["channel"] = pick(a, "Channel", CHANNELS, "channel")
        tx["browser_family"] = pick(b, "Browser", BROWSERS, "browser_family")
        tx["prior_tx_count_24h"] = a.number_input("Other payments in 24 hours", 0, 50, int(base["prior_tx_count_24h"]), key=key("prior"))
        tx["time_since_last_tx_hours"] = b.number_input(
            "Hours since the last payment", 0.0, value=float(base["time_since_last_tx_hours"]), step=1.0, key=key("since"))
        tx["ip_to_billing_distance_km"] = a.number_input(
            "IP to billing distance (km)", 0.0, value=km, step=50.0, key=key(f"km_{bill}_{ip}"), format="%.0f")
        tx["dev_other_customers"] = b.number_input(
            "Other customers on this device", 0, 20, int(base.get("dev_other_customers") or 0), key=key("others"))
    tx["prior_tx_count_1h"] = min(int(base.get("prior_tx_count_1h") or 0), tx["prior_tx_count_24h"])
    return tx


def _score(tx: Dict[str, Any], model: str, log: bool = False) -> Dict[str, Any]:
    return api_post("/predict", json_body={"transaction": tx, "model_name": model, "log_to_queue": log})


def _send(tx: Dict[str, Any], model: str) -> None:
    """Log the payment as a real one and remember the outcome, so the page can say what happened to it."""
    sent = _score(tx, model, log=True)
    st.session_state["sent"] = {"tx": tx, "model": model, "id": sent["tx_id"], "decision": sent["decision"]}
    st.session_state["sent_ids"] = [*st.session_state.get("sent_ids", []), sent["tx_id"]]


def _outcome(sent: Dict[str, Any]) -> None:
    """What happened to the payment just sent: handled by the model alone, or waiting for a person."""
    title, text, button = {
        "AUTO_APPROVE": ("Handled automatically: approved", "The payment went through. No person has to look at it.", "See it under Passed"),
        "AUTO_BLOCK": ("Handled automatically: blocked", "The payment was declined. No person has to look at it.", "See it under Blocked"),
        "MANUAL_REVIEW": ("Needs a person: added to the review queue", "", "Open it in the review queue"),
    }[sent["decision"]]
    if sent["decision"] == "MANUAL_REVIEW":
        line = [c["tx_id"] for c in api_get("/queue", params={"decision": "MANUAL_REVIEW", "disposition": "PENDING", "order": "fifo", "limit": 500})]
        if sent["id"] in line:
            text = f"It is number {line.index(sent['id']) + 1} of {len(line)} in line and stays on hold until an analyst decides."
        else:
            title, text = "Reviewed by a person", "An analyst has already decided this payment."
    st.html(f'<div class="sent {DECISIONS[sent["decision"]]["cls"]}" role="status"><small>Payment {escape(sent["id"])} sent</small>'
            f"<b>{title}</b><p>{text}</p></div>")
    if st.button(button, width="stretch", type="primary" if sent["decision"] == "MANUAL_REVIEW" else "secondary"):
        open_case(sent["id"])
        st.rerun(scope="app")


@st.fragment
def _bench(health: Dict[str, Any]) -> None:
    start, model = st.session_state["try_start"], scoring_model(health)
    base = real_payment(start.removeprefix("real:")) if start.startswith("real:") else SCENARIO_PRESETS[start]
    left, right = st.columns([1, 1.45], gap="large")
    with left, st.container(border=True, key="panel_form"):
        tx = _form(start, base)
    with right:
        try:
            res, first = _score(tx, model), _score({"shipping_billing_mismatch": 0, **base}, model)
        except requests.RequestException as exc:
            st.error(f"The payment could not be scored: {exc}")
            return
        d, (title, text) = DECISIONS[res["decision"]], HEADLINE[res["decision"]]
        p, p0 = res["calibrated_probability"], first["calibrated_probability"]
        changed = "" if fmt_prob(p) == fmt_prob(p0) else f"was {fmt_prob(p0)} before your changes"
        with st.container(key="verdict"):
            st.html(f'<div class="verdict {d["cls"]}"><div><b>{title}</b>{text}</div>'
                    f'<div class="p"><b>{fmt_prob(p)}</b>{changed or "fraud probability"}</div></div>')
        sent = st.session_state.get("sent")
        if sent and sent["tx"] == tx and sent["model"] == model:
            _outcome(sent)
        else:
            st.button("Send this payment", type="primary", width="stretch", on_click=_send, args=(tx, model))
        components.risk_scale(p, res["tau_review_used"], res["tau_block_used"], key="try_scale")
        st.markdown("#### What moved the score")
        human = humanize_factors(res["top_risk_factors"], tx)
        st.html(signal_bars(human))
        a, b = st.columns([1.15, 1], gap="medium")
        with a:
            components.route_map(tx["billing_country"], tx["shipping_country"], tx["ip_country"],
                                 tx["ip_to_billing_distance_km"], key="try_route")
        with b:
            st.html(models_table(res["comparison_scores"], health["default_thresholds"]))
            st.caption(f"Scored and explained in {res['latency_ms']:.0f} ms. Expected loss {usd(res['expected_loss_usd'])}."
                       .replace("$", "\\$"))


def render(health: Dict[str, Any]) -> None:
    if st.session_state.pop("open_queue", False):
        go("review")
    header("Try a payment", "Pick a story and change any detail. Then send the payment to see whether the system handles it alone or asks a person.", health)
    st.session_state.setdefault("try_start", "Stolen login empties the account")
    components.choice_cards(
        [{"id": name, "title": name, "text": text} for name, text in CARDS.items()],
        st.session_state["try_start"], key="try_cards", on_pick=_pick,
    )
    st.pills("Or start from a real payment of the test period", list(REAL), key="try_real", on_change=_pick_real)
    _bench(health)
