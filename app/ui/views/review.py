"""The analyst's workbench: work list, case file and decision."""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List

import streamlit as st

from app.ui import components
from app.ui.client import api_get, api_post
from app.ui.explain import (
    SLA_HOURS, age_minutes, fmt_age, fmt_prob, humanize_factors, loss_level, model_agreement, usd, usd_short,
)
from app.ui.theme import badge, signal_bars, stat_row
from app.ui.views.shell import header, scoring_model, simulate

FRAUD_REASONS = ["Account takeover", "Card testing / velocity", "New account / synthetic identity",
                 "Cross-border mismatch", "Other fraud"]
LEGIT_REASONS = ["Customer verified by phone", "Known device & normal pattern",
                 "Travel / cross-border confirmed", "Other legitimate"]
VIEWS = {
    "Waiting": {"decision": "MANUAL_REVIEW", "disposition": "PENDING"},
    "Decided": {"decision": "MANUAL_REVIEW", "disposition": "ALL"},
    "Blocked": {"decision": "AUTO_BLOCK", "disposition": "ALL"},
    "Passed": {"decision": "AUTO_APPROVE", "disposition": "ALL"},
}
# The staffing analysis recommends arrival order. Probability first is better only when the team is too small.
ORDERS = {"fifo": "Longest wait first", "prob": "Highest probability first"}
CLOSED = ("CONFIRMED_FRAUD", "FALSE_POSITIVE")
VERDICT = {"Approve": "AUTO_APPROVE", "Review": "MANUAL_REVIEW", "Block": "AUTO_BLOCK"}


def view_of(case: Dict[str, Any]) -> str:
    if case["disposition"] in CLOSED:
        return "Decided"
    return {"AUTO_BLOCK": "Blocked", "AUTO_APPROVE": "Passed"}.get(case["decision"], "Waiting")


def _type(case: Dict[str, Any]) -> str:
    return case["tx_type"].replace("_", " ").capitalize()


def _card(case: Dict[str, Any]) -> Dict[str, Any]:
    pending = case["disposition"] == "PENDING"
    reasons = humanize_factors(case["top_risk_factors"], case["payload"])["up"]
    outcome = {"CONFIRMED_FRAUD": "Fraud", "FALSE_POSITIVE": "Legitimate"}.get(case["disposition"])
    return {
        "id": case["tx_id"], "amount": usd(case["amount"]), "type": _type(case), "decision": case["decision"],
        "risk": fmt_prob(case["calibrated_prob"]), "why": ", ".join(r["short"] for r in reasons[:3]) or "Many small signals",
        "tag": f"Exp. loss {usd_short(case['expected_loss_usd'])}" if pending else outcome or {"AUTO_BLOCK": "Blocked"}.get(case["decision"], "Approved"),
        "level": loss_level(case["expected_loss_usd"]) if pending else 0, "pending": pending, "created": case["created_at"], "sla": SLA_HOURS,
        "status": fmt_age(age_minutes(case["created_at"])) + " ago",
    }


def facts(p: Dict[str, Any]) -> str:
    """Facts of the payment. Values that stand out carry a mark."""
    def num(key: str) -> float:
        return float(p.get(key) or 0)

    amount, balance, usual = num("amount"), num("oldbalanceOrg"), num("cust_hist_amount_mean")
    hour, age = int(num("tx_hour_of_day")), num("account_age_days")
    rows = [
        ("Sender's balance", usd(balance), balance > 0 and amount >= 0.9 * balance),
        ("Customer's usual amount", usd(usual) if p.get("cust_hist_tx_count") else "No past payments",
         usual > 0 and amount >= 3 * usual),
        ("Recipient's balance", usd(num("oldbalanceDest")), False),
        ("Account age", f"{age:,.0f} days", age < 90),
        ("Device", "New to this account" if num("is_new_device") else "Seen before", bool(num("is_new_device"))),
        ("Others on this device", f"{num('dev_other_customers'):.0f}", num("dev_other_customers") > 0),
        ("Failed attempts, 24 h", f"{num('failed_payment_attempts_24h'):.0f}", num("failed_payment_attempts_24h") > 0),
        ("Other payments, 24 h", f"{num('prior_tx_count_24h'):.0f}", num("prior_tx_count_24h") >= 2),
        ("Time of day", f"{hour:02d}:00", hour <= 5),
        ("Channel", f"{p.get('channel', '?')}, {p.get('browser_family') or 'unknown'}".replace("_", " "), False),
    ]
    return '<dl class="facts">' + "".join(
        f'<div class="{"odd" if odd else ""}"><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>' for k, v, odd in rows
    ) + "</dl>"


def models_table(scores: Dict[str, float], thresholds: Dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{escape(a['model'].split(' (')[0])}</td><td>{fmt_prob(a['score'])}</td>"
        f"<td>{badge(VERDICT[a['verdict']], a['verdict'])}</td></tr>"
        for a in model_agreement(scores, thresholds)
    )
    return f'<table class="models">{rows}</table>'


def _decision(case: Dict[str, Any]) -> None:
    tx = case["tx_id"]
    st.markdown("#### Your decision")
    if case["disposition"] == "PENDING":
        outcome = st.segmented_control(
            "Is this payment fraud?", ["Fraud", "Legitimate"], key=f"outcome_{tx}", width="stretch",
            format_func={"Fraud": ":material/block: Fraud", "Legitimate": ":material/check_circle: Legitimate"}.get,
        )
        if outcome:
            reason = st.pills("Main reason", FRAUD_REASONS if outcome == "Fraud" else LEGIT_REASONS, key=f"reason_{tx}_{outcome}")
            note = st.text_input("Note (optional)", key=f"note_{tx}")
            label = "Block this payment" if outcome == "Fraud" else "Release this payment"
            if st.button(label, type="primary", width="stretch", disabled=reason is None, key=f"submit_{tx}",
                         help="Pick a reason first." if reason is None else None):
                api_post(f"/queue/{tx}/disposition", json_body={
                    "disposition": "CONFIRMED_FRAUD" if outcome == "Fraud" else "FALSE_POSITIVE",
                    "analyst_note": f"[{reason}] {note}".strip(),
                })
                st.session_state.pop("case_id", None)
                st.toast(f"{usd(case['amount'])} {'blocked' if outcome == 'Fraud' else 'released'}. Next case opened."
                         .replace("$", "\\$"), icon=":material/task_alt:")
                st.rerun()
        st.caption("The payment stays on hold until you decide. Your answer becomes a label for monitoring and retraining.")
    elif case["disposition"] in CLOSED:
        fraud = case["disposition"] == "CONFIRMED_FRAUD"
        st.html(badge("AUTO_BLOCK" if fraud else "AUTO_APPROVE", "Fraud, payment blocked" if fraud else "Legitimate, payment released"))
        st.text(case.get("analyst_note") or "No note")
    elif case["decision"] == "AUTO_BLOCK":
        st.html(badge("AUTO_BLOCK", "Blocked automatically"))
        st.caption("The score is above the block threshold. No action is needed.")
    else:
        st.html(badge("AUTO_APPROVE", "Approved automatically"))
        st.caption("The score is below the review threshold. No action is needed.")


def _case_file(case: Dict[str, Any], thresholds: Dict[str, Any]) -> None:
    p, tau = case["payload"], thresholds[case["model_name"]]
    minutes = age_minutes(case["created_at"])
    main, side = st.columns([1.9, 1], gap="medium")
    with main, st.container(border=True, key="panel_case"):
        st.html(
            f'<div class="case-head"><div><h2>{usd(case["amount"])}</h2><p>{escape(_type(case))} · {escape(case["tx_id"])} · '
            f'arrived {fmt_age(minutes)} ago</p></div><div class="end"><h2>{escape(usd(case["expected_loss_usd"]))}</h2>'
            f'<p title="Probability × (amount + chargeback fee)">expected loss</p></div></div>'
        )
        components.risk_scale(case["calibrated_prob"], tau["tau_review"], tau["tau_block"], key="case_scale")
        st.markdown("#### Why the model gave this score")
        st.html(signal_bars(humanize_factors(case["top_risk_factors"], p)))
        st.markdown("#### Facts")
        st.html(facts(p))
    with side:
        with st.container(border=True, key="panel_decision"):
            _decision(case)
        with st.container(border=True, key="panel_route"):
            st.markdown("#### Where it came from")
            components.route_map(p.get("billing_country"), p.get("shipping_country"), p.get("ip_country") or "Unknown",
                                 float(p.get("ip_to_billing_distance_km") or 0), key="case_route")
        with st.container(border=True, key="panel_models"):
            st.markdown("#### Each model on its own", help="Each model has its own thresholds. When they disagree, look closer.")
            st.html(models_table(case["comparison_scores"], thresholds))


def _pick(tx_id: str) -> None:
    st.session_state["case_id"] = tx_id


def render(health: Dict[str, Any]) -> None:
    st.session_state.pop("open_queue", None)
    header("Review queue", "Open a case, read why it was held, then block or release it.", health)
    stats = api_get("/stats")
    waiting, closed = stats["pending_review_count"], stats["confirmed_fraud_count"] + stats["false_positive_count"]
    oldest = age_minutes(stats["oldest_pending_at"]) if stats["oldest_pending_at"] else 0.0
    stat_row([
        (f"{waiting}", "cases waiting", f"{closed} decided so far"),
        (usd_short(stats["pending_exposure_usd"]), "on hold", "Value of the waiting payments"),
        (fmt_age(oldest) if waiting else "None", "longest wait",
         f"Over the {SLA_HOURS:.0f}-hour limit" if oldest >= SLA_HOURS * 60 else f"Limit is {SLA_HOURS:.0f} hours"),
        (usd_short(stats["confirmed_fraud_usd"]), "fraud stopped by analysts", f"{stats['confirmed_fraud_count']} cases"),
        (f"{stats['reviewed_precision_pct']:.0f}%" if closed else "No data", "of decided cases were fraud", "The rest were released"),
    ])

    wanted = st.session_state.get("case_id")
    # A case opened from another page brings its own list with it.
    if wanted and st.session_state.get("case_shown") != wanted:
        found = next((c for c in api_get("/queue", params={"decision": "ALL", "limit": 500}) if c["tx_id"] == wanted), None)
        if found:
            st.session_state["queue_view"] = view_of(found)
    listing, detail = st.container(key="workbench").columns([1, 3.1], gap="medium")
    with listing:
        view = st.segmented_control("Cases to show", list(VIEWS), key="queue_view", label_visibility="collapsed",
                                    required=True, default=None if "queue_view" in st.session_state else "Waiting",
                                    width="stretch")
        params = {**VIEWS[view], "limit": 200}
        if view == "Waiting":
            params["order"] = st.selectbox(
                "Order", list(ORDERS), format_func=ORDERS.get, key="queue_order",
                help="With enough analysts, working in arrival order keeps every case inside the time limit. "
                     "When the team is too small to clear the queue, take the highest probability first. See the Staffing page.")
        cases: List[Dict[str, Any]] = api_get("/queue", params=params)
        if view == "Decided":
            cases = [c for c in cases if c["disposition"] in CLOSED]
        ids = [c["tx_id"] for c in cases]
        current = wanted if wanted in ids else (ids[0] if ids else None)
        st.session_state["case_shown"] = st.session_state["case_id"] = current
        if cases:
            if view == "Waiting" and closed:
                st.html(f'<div class="meter"><i style="width:{100 * closed / (closed + waiting):.0f}%"></i></div>'
                        f'<small class="muted">{closed} of {closed + waiting} done</small>')
            components.case_list([_card(c) for c in cases], current, key=f"cases_{view}", on_pick=_pick)
    with detail:
        if cases:
            _case_file(cases[ids.index(current)], health["default_thresholds"])
        elif view == "Waiting":
            st.html('<div class="empty"><b>The queue is empty</b>Every held payment has a decision.</div>')
            if st.button("Send 30 new payments", type="primary", icon=":material/send:"):
                simulate(30, scoring_model(health))
                st.rerun()
        else:
            st.html('<div class="empty"><b>Nothing here yet</b>Decide a waiting case and it will show up here.</div>')
