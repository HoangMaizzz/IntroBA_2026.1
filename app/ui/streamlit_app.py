"""Fraud Analyst Console (Streamlit).

Primary deliverable (project brief, Module 6): a demo interface simulating a fraud-analyst review queue.
The console is organised around the analyst's job, not around the model internals:

1. Review Queue          - the work list: prioritised cases, why each was flagged, decide & close.
2. Try a Transaction     - what the checkout API would answer in real time (simulator for demos / QA).
3. Model Health & Policy - supervisor view: is the model still healthy (Module 7) and what do the
                           thresholds mean in operational terms (Module 5).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from app.ui.explain import (
    MODEL_LABELS,
    PRIORITY_BANDS,
    SLA_HOURS,
    age_minutes,
    fmt_age,
    fmt_prob,
    fmt_thr,
    humanize_factors,
    model_agreement,
    priority_for,
    sla_label,
    usd,
)

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
REVIEW_CAPACITY_PCT = 5.0  # Module 5 operating constraint: manual review rate <= 5% of traffic

st.set_page_config(page_title="Fraud Analyst Console", page_icon="🛡️", layout="wide")

SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "Legitimate mobile purchase": {
        "type": "PAYMENT", "amount": 1850.0, "oldbalanceOrg": 42000.0, "oldbalanceDest": 0.0,
        "account_age_days": 420.0, "is_new_device": 0, "browser_family": "Safari", "channel": "mobile_app",
        "billing_country": "US", "shipping_country": "US", "ip_country": "US",
        "ip_to_billing_distance_km": 18.0, "failed_payment_attempts_24h": 0, "prior_tx_count_24h": 0,
        "time_since_last_tx_hours": 72.0, "tx_hour_of_day": 15, "nameDest": "M55443322",
        "dev_hist_tx_count": 14.0, "dev_hist_amount_mean": 1650.0,
    },
    "Account takeover transfer": {
        "type": "TRANSFER", "amount": 1450000.0, "oldbalanceOrg": 1485000.0, "oldbalanceDest": 0.0,
        "account_age_days": 210.0, "is_new_device": 1, "browser_family": "Other_Headless", "channel": "web",
        "billing_country": "US", "shipping_country": "NG", "ip_country": "RU",
        "ip_to_billing_distance_km": 8450.0, "failed_payment_attempts_24h": 2, "prior_tx_count_24h": 2,
        "time_since_last_tx_hours": 1.2, "tx_hour_of_day": 3, "nameDest": "C99887766",
        "dev_hist_tx_count": 0.0, "dev_hist_amount_mean": 0.0,
    },
    "Card-testing velocity burst": {
        "type": "CASH_OUT", "amount": 620000.0, "oldbalanceOrg": 650000.0, "oldbalanceDest": 12000.0,
        "account_age_days": 12.0, "is_new_device": 1, "browser_family": "MobileWebView", "channel": "mobile_web",
        "billing_country": "GB", "shipping_country": "BR", "ip_country": "BR",
        "ip_to_billing_distance_km": 8800.0, "failed_payment_attempts_24h": 6, "prior_tx_count_24h": 5,
        "time_since_last_tx_hours": 0.3, "tx_hour_of_day": 4, "nameDest": "C44556677",
        "dev_hist_tx_count": 3.0, "dev_hist_amount_mean": 45000.0,
    },
    "Cross-border new account": {
        "type": "TRANSFER", "amount": 180000.0, "oldbalanceOrg": 215000.0, "oldbalanceDest": 0.0,
        "account_age_days": 3.0, "is_new_device": 1, "browser_family": "Chrome", "channel": "web",
        "billing_country": "VN", "shipping_country": "SG", "ip_country": "SG",
        "ip_to_billing_distance_km": 1100.0, "failed_payment_attempts_24h": 1, "prior_tx_count_24h": 1,
        "time_since_last_tx_hours": 4.0, "tx_hour_of_day": 11, "nameDest": "C11223344",
        "dev_hist_tx_count": 0.0, "dev_hist_amount_mean": 0.0,
    },
}
COUNTRIES = ["US", "GB", "DE", "FR", "CA", "AU", "VN", "SG", "JP", "BR", "MX", "IN", "NG", "RU", "ID"]
FRAUD_REASONS = [
    "Account takeover", "Card testing / velocity", "New account / synthetic identity",
    "Cross-border mismatch", "Other fraud",
]
LEGIT_REASONS = [
    "Customer verified (call / OTP)", "Known device & normal pattern",
    "Travel / cross-border confirmed", "Other legitimate",
]
MODEL_KEYS = ["xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def md(text: str) -> str:
    """Escape dollar signs so Streamlit markdown does not turn "$1,000 … $2,000" into LaTeX."""
    return text.replace("$", "\\$")


def api_get(path: str, params: Dict[str, Any] | None = None) -> Any:
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json_body: Any = None, params: Dict[str, Any] | None = None) -> Any:
    resp = requests.post(f"{API_BASE_URL}{path}", json=json_body, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=30, show_spinner=False)
def load_models_info() -> Dict[str, Any]:
    return api_get("/models")


@st.cache_data(ttl=30, show_spinner=False)
def load_monitoring() -> Dict[str, Any] | None:
    p = Path("reports/monitoring/monitoring_summary.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------------------
# Sidebar: connection, global model choice, demo controls, reading guide
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ Fraud Ops")
health: Dict[str, Any] | None
try:
    health = api_get("/health")
    st.sidebar.success(f"Scoring API online · {health['total_features']} signals per transaction")
except Exception as exc:  # noqa: BLE001
    health = None
    st.sidebar.error(f"Scoring API unreachable ({API_BASE_URL}): {exc}")
    st.stop()

model_choice = st.sidebar.selectbox(
    "Scoring model",
    MODEL_KEYS,
    index=MODEL_KEYS.index(health["champion_model"]),
    format_func=lambda k: MODEL_LABELS[k],
    help="Model used to score newly simulated or submitted transactions. Closed cases keep the model that scored them.",
)

st.sidebar.markdown("**Demo controls**")
n_demo = st.sidebar.slider("Transactions to simulate", 10, 100, 30, step=10)
if st.sidebar.button("🎲 Load demo traffic", width="stretch"):
    with st.spinner("Scoring simulated transactions…"):
        out = api_post("/simulate_batch", params={"n": n_demo, "model_name": model_choice})
    c = out["decision_counts"]
    st.toast(f"Scored {out['simulated_count']} tx → {c['AUTO_APPROVE']} approved, {c['MANUAL_REVIEW']} to review, {c['AUTO_BLOCK']} blocked")
    st.rerun()
if st.sidebar.button("🧹 Reset demo data", width="stretch"):
    api_post("/admin/reset_demo")
    st.session_state["qv"] = st.session_state.get("qv", 0) + 1
    st.toast("Queue cleared")
    st.rerun()

_bands_txt = ", ".join(f"{lbl.split(' · ')[0]} ≥ \\${floor:,.0f}" for floor, lbl in PRIORITY_BANDS[:-1])
with st.sidebar.expander("How to read this console", expanded=False):
    st.markdown(
        f"""
**The idea.** Every payment is scored in real time. Clearly safe payments are approved, clearly bad ones are
blocked, and the *uncertain middle* is sent to you.

**Your workflow (tab 1)**
1. Work the queue **top-down** – it is sorted by *expected loss* = fraud probability × (amount + chargeback fee).
2. Click a row → read **Why this was flagged** and the context.
3. Decide **Fraud** or **Legitimate**, pick a reason, submit. The case closes and the next one moves up.

**Assumptions in this demo:** review SLA = {SLA_HOURS:.0f} h; priority bands by expected loss
({_bands_txt}).
Simulated traffic is *enriched* with suspicious cases so there is something to review.
"""
    )

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("Payment Fraud Review Desk")
st.caption(f'Deployed champion · {MODEL_LABELS[health["champion_model"]]}')
tab_queue, tab_try, tab_health, tab_capacity, tab_oot = st.tabs([
    "Review Queue", "Try a Transaction", "Model Benchmark", "Staffing Capacity", "OOT Monitoring",
])


# ===========================================================================
# TAB 1 — REVIEW QUEUE
# ===========================================================================
def _case_row(it: Dict[str, Any]) -> Dict[str, Any]:
    mins = age_minutes(it["created_at"])
    pending = it["disposition"] == "PENDING"
    reasons = humanize_factors(it["top_risk_factors"], it["payload"])["up"]
    status = {
        "PENDING": "Pending",
        "CONFIRMED_FRAUD": "Fraud confirmed",
        "FALSE_POSITIVE": "Released (legit)",
        "AUTO_RESOLVED": "Auto-blocked" if it["decision"] == "AUTO_BLOCK" else "Auto-approved",
    }.get(it["disposition"], it["disposition"])
    return {
        "Priority": priority_for(it["expected_loss_usd"], it["decision"]),
        "Waiting": fmt_age(mins),
        "SLA": sla_label(mins) if pending else "",
        "Type": it["tx_type"],
        "Amount": it["amount"],
        "Fraud risk %": it["calibrated_prob"] * 100.0,
        "Expected loss": it["expected_loss_usd"],
        "Top signals": ", ".join(r["short"] for r in reasons[:3]) or "—",
        "Status": status,
        "Case ID": it["tx_id"],
    }


def render_decision_panel(case: Dict[str, Any], qv: int) -> None:
    with st.container(border=True):
        st.markdown("#### Your decision")
        if case["disposition"] == "PENDING":
            outcome = st.radio(
                "Outcome",
                ["🚨 Confirm fraud — keep blocked", "✅ Legitimate — release payment"],
                index=None,
                key=f"outcome_{case['tx_id']}_{qv}",
            )
            is_fraud = outcome is not None and outcome.startswith("🚨")
            reasons = FRAUD_REASONS if is_fraud else LEGIT_REASONS
            reason = st.selectbox(
                "Reason code", reasons, disabled=outcome is None, key=f"reason_{case['tx_id']}_{qv}_{is_fraud}"
            )
            note = st.text_area("Note (optional)", height=70, key=f"note_{case['tx_id']}_{qv}")
            if st.button("Submit decision", type="primary", disabled=outcome is None, width="stretch",
                         key=f"submit_{case['tx_id']}_{qv}"):
                api_post(
                    f"/queue/{case['tx_id']}/disposition",
                    json_body={
                        "disposition": "CONFIRMED_FRAUD" if is_fraud else "FALSE_POSITIVE",
                        "analyst_note": f"[{reason}] {note}".strip(),
                    },
                )
                st.session_state["qv"] = qv + 1
                st.toast(f"{case['tx_id']} closed as {'fraud' if is_fraud else 'legitimate'}")
                st.rerun()
            st.caption(
                "Every closed case becomes a **confirmed label**: it feeds rolling precision/recall (Module 7) "
                "and is the ground truth for the next retraining."
            )
        elif case["disposition"] in ("CONFIRMED_FRAUD", "FALSE_POSITIVE"):
            fraud = case["disposition"] == "CONFIRMED_FRAUD"
            (st.error if fraud else st.success)(
                "Closed as **fraud**." if fraud else "Closed as **legitimate** (payment released)."
            )
            st.write(case.get("analyst_note") or "_No note_")
            st.caption(f"Reviewed at {case.get('reviewed_at', '—')}")
        elif case["decision"] == "AUTO_BLOCK":
            st.error("Declined automatically — score above the auto-block threshold.")
            st.caption("No action required. Shown for reference (e.g. when a customer disputes a decline).")
        else:
            st.success("Approved automatically — score below the review threshold.")


def render_case_detail(case: Dict[str, Any], thresholds: Dict[str, Any], qv: int) -> None:
    mins = age_minutes(case["created_at"])
    agree = model_agreement(case["comparison_scores"], thresholds)
    n_esc = sum(a["escalates"] for a in agree)
    reasons = humanize_factors(case["top_risk_factors"], case["payload"])

    st.subheader(f"Case {case['tx_id']} · {case['tx_type']} · {usd(case['amount'])}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraud probability", fmt_prob(case["calibrated_prob"]),
              help="Calibrated model estimate that this payment is fraud. Typical payment ≈ 0.07%.")
    m2.metric("Expected loss", usd(case["expected_loss_usd"]), help="Probability × (amount + chargeback fee). Drives queue order.")
    m3.metric("Waiting", fmt_age(mins), delta=sla_label(mins) if case["disposition"] == "PENDING" else None, delta_color="off")
    m4.metric("Models that would escalate", f"{n_esc} of {len(agree)}",
              help="How many of the three serving models (XGBoost, deep learning, blend) would send this to a human.")

    left, right = st.columns([1.55, 1])
    with left:
        st.markdown("#### Why this was flagged")
        if reasons["up"]:
            for r in reasons["up"]:
                st.markdown(f"- 🔺 {md(r['text'])}")
        else:
            st.markdown("- _No single dominant risk signal – score is driven by many small effects._")
        if reasons["down"]:
            st.markdown("**Reassuring signals**")
            for r in reasons["down"]:
                st.markdown(f"- 🟢 {md(r['text'])}")
        st.caption("Reasons = Shapley contributions to the deployed blend (both models), folded into plain English. They describe the score, not the cause.")

        p = case["payload"]
        st.markdown("#### Context")
        ctx = pd.DataFrame(
            [
                ("Route (billing → shipping → IP)", f"{p.get('billing_country')} → {p.get('shipping_country')} → {p.get('ip_country')}"),
                ("IP distance from billing", f"{float(p.get('ip_to_billing_distance_km') or 0):,.0f} km"),
                ("Account age", f"{float(p.get('account_age_days') or 0):,.0f} days"),
                ("New device", "Yes" if int(p.get("is_new_device", 0)) else "No"),
                ("Failed attempts (24h)", int(p.get("failed_payment_attempts_24h", 0))),
                ("Other transactions (24h)", int(p.get("prior_tx_count_24h", 0))),
                ("Hour of day", f"{int(p.get('tx_hour_of_day', 0)):02d}:00"),
                ("Channel / browser", f"{p.get('channel')} / {p.get('browser_family')}"),
                ("Sender balance before", usd(float(p.get("oldbalanceOrg", 0)))),
                ("Recipient balance before", usd(float(p.get("oldbalanceDest", 0)))),
            ],
            columns=["Signal", "Value"],
        ).astype({"Value": str})
        st.dataframe(ctx, hide_index=True, width="stretch", height=387)

    with right:
        render_decision_panel(case, qv)
        st.markdown("#### Do the models agree?")
        verdict_icon = {"Approve": "🟢", "Review": "🟠", "Block": "🔴"}
        agree_df = pd.DataFrame(
            [{"Model": a["model"], "Score": fmt_prob(a["score"]), "Would…": f"{verdict_icon[a['verdict']]} {a['verdict']}"} for a in agree]
        )
        st.dataframe(agree_df, hide_index=True, width="stretch")
        st.caption("Disagreement between the ML and deep-learning models is itself a signal worth a closer look.")


with tab_queue:
    qv = st.session_state.get("qv", 0)
    stats = api_get("/stats")
    thresholds = health["default_thresholds"]

    st.markdown(
        "**Cases the model could not clear automatically land here.** Work from the top: the list is sorted by "
        "*expected loss* (probability × (amount + chargeback fee)). Click a row to investigate and decide."
    )

    oldest_min = age_minutes(stats["oldest_pending_at"]) if stats["oldest_pending_at"] else 0.0
    breached = oldest_min >= SLA_HOURS * 60
    reviewed = stats["confirmed_fraud_count"] + stats["false_positive_count"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Cases waiting", f"{stats['pending_review_count']:,}")
    k2.metric("On hold", usd(stats["pending_exposure_usd"]), help="Total value of payments currently held for review (exposure).")
    k3.metric("Oldest case", fmt_age(oldest_min) if stats["oldest_pending_at"] else "—",
              delta=("SLA breached" if breached else f"SLA {SLA_HOURS:.0f}h") if stats["oldest_pending_at"] else None,
              delta_color="inverse" if breached else "off")
    k4.metric("Review rate", f"{stats['review_rate_pct']:.1f}%",
              delta=f"{stats['review_rate_pct'] - REVIEW_CAPACITY_PCT:+.1f} pts vs cap",
              delta_color="inverse", help="Share of scored payments sent to humans. Capacity limit set in Module 5.")
    k5.metric("Fraud confirmed", usd(stats["confirmed_fraud_usd"]), delta=f"{stats['confirmed_fraud_count']} case(s)", delta_color="off")
    k6.metric("Analyst hit-rate", f"{stats['reviewed_precision_pct']:.0f}%" if reviewed else "—",
              help="Of closed cases, % that were real fraud. Low → too many false alarms → review threshold too loose.")
    st.caption(
        "ℹ️ Simulated traffic is enriched with suspicious cases, so volume and review rate are above production "
        "levels (Module 5 held-out test: ≈3.3% review rate)."
    )

    f1, f2 = st.columns([1.2, 2])
    view = f1.selectbox("Queue view", ["To review (pending)", "Closed by analysts", "Auto-blocked", "All scored"])
    prio_all = [lbl for _, lbl in PRIORITY_BANDS]
    prio_sel = f2.multiselect("Priority", prio_all, default=prio_all, disabled=view != "To review (pending)",
                              help="P1–P4 are bands of expected loss. Auto-blocked items have no priority.")

    query = {
        "To review (pending)": {"decision": "MANUAL_REVIEW", "disposition": "PENDING"},
        "Closed by analysts": {"decision": "MANUAL_REVIEW", "disposition": "ALL"},
        "Auto-blocked": {"decision": "AUTO_BLOCK", "disposition": "ALL"},
        "All scored": {"decision": "ALL", "disposition": "ALL"},
    }[view]
    items: List[Dict[str, Any]] = api_get("/queue", params={**query, "limit": 200})
    if view == "Closed by analysts":
        items = [it for it in items if it["disposition"] in ("CONFIRMED_FRAUD", "FALSE_POSITIVE")]
    rows = [_case_row(it) for it in items]
    if view == "To review (pending)":
        keep = [i for i, r in enumerate(rows) if r["Priority"] in prio_sel]
        items, rows = [items[i] for i in keep], [rows[i] for i in keep]

    if not rows:
        if view == "To review (pending)" and stats["total_scored"] == 0:
            st.info("The queue is empty. Use **🎲 Load demo traffic** in the sidebar to simulate incoming payments.")
        elif view == "To review (pending)":
            st.success("🎉 Queue cleared — no pending cases match the filter.")
        else:
            st.info("Nothing to show for this view yet.")
    else:
        df = pd.DataFrame(rows)
        event = st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(df), 350),
            on_select="rerun",
            selection_mode="single-row",
            key=f"queue_table_{qv}_{view}",
            column_config={
                "Amount": st.column_config.NumberColumn(format="dollar"),
                "Expected loss": st.column_config.NumberColumn(format="dollar", help="Probability × (amount + chargeback fee)"),
                "Fraud risk %": st.column_config.NumberColumn(format="%.2f%%", help="Calibrated fraud probability"),
                "Top signals": st.column_config.TextColumn(width="large"),
            },
        )
        st.caption(f"{len(df)} case(s). 👆 Click a row to open it (top case is shown by default).")
        sel = event.selection.rows
        idx = sel[0] if sel and sel[0] < len(items) else 0
        st.divider()
        render_case_detail(items[idx], thresholds, qv)


# ===========================================================================
# TAB 2 — TRY A TRANSACTION (real-time scoring simulator)
# ===========================================================================
with tab_try:
    demo_path = Path("artifacts/demo_transactions.json")
    if demo_path.is_file():
        cases = json.loads(demo_path.read_text(encoding="utf-8"))
        for column, (label, decision) in zip(st.columns(3), [
            ("Approve example", "AUTO_APPROVE"), ("Review example", "MANUAL_REVIEW"),
            ("Block example", "AUTO_BLOCK"),
        ]):
            if column.button(label):
                example = next(case for case in cases if case["decision"] == decision)
                try:
                    response = api_post("/predict", json_body={"transaction": example["transaction"]})
                    st.success(f'{response["decision"]} · fraud probability {fmt_prob(response["calibrated_probability"])}')
                except requests.RequestException as exc:
                    st.error(f"Scoring failed: {exc}")
    st.markdown(
        "Simulates the call checkout makes to the scoring API. Pick a scenario, adjust the key signals and see "
        "the decision the customer would get in well under a second."
    )
    preset_name = st.selectbox("Scenario", list(SCENARIO_PRESETS.keys()))
    pz = SCENARIO_PRESETS[preset_name]

    def key(name: str) -> str:
        return f"try_{preset_name}_{name}"

    with st.form("scoring_form"):
        a1, a2, a3, a4 = st.columns(4)
        types = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
        tx_type = a1.selectbox("Transaction type", types, index=types.index(pz["type"]), key=key("type"))
        amount = a2.number_input("Amount ($)", 0.0, value=float(pz["amount"]), step=1000.0, key=key("amount"))
        old_org = a3.number_input("Sender balance ($)", 0.0, value=float(pz["oldbalanceOrg"]), step=1000.0, key=key("old_org"))
        account_age = a4.number_input("Account age (days)", 0.0, value=float(pz["account_age_days"]), step=1.0, key=key("age"))

        b1, b2, b3, b4 = st.columns(4)
        is_new_dev = b1.selectbox("New device?", ["No", "Yes"], index=int(pz["is_new_device"]), key=key("dev"))
        bill_c = b2.selectbox("Billing country", COUNTRIES, index=COUNTRIES.index(pz["billing_country"]), key=key("bill"))
        ship_c = b3.selectbox("Shipping country", COUNTRIES, index=COUNTRIES.index(pz["shipping_country"]), key=key("ship"))
        ip_c = b4.selectbox("IP country", COUNTRIES, index=COUNTRIES.index(pz["ip_country"]), key=key("ip"))

        c1, c2, c3 = st.columns(3)
        failed_24h = c1.number_input("Failed attempts (24h)", 0, 30, int(pz["failed_payment_attempts_24h"]), key=key("failed"))
        tx_hr = c2.slider("Hour of day", 0, 23, int(pz["tx_hour_of_day"]), key=key("hr"))
        log_queue = c3.checkbox("Send to review queue if flagged", value=True, key=key("log"))

        with st.expander("Advanced signals"):
            d1, d2, d3, d4 = st.columns(4)
            old_dest = d1.number_input("Recipient balance ($)", 0.0, value=float(pz["oldbalanceDest"]), step=1000.0, key=key("old_dest"))
            channels = ["mobile_app", "web", "mobile_web"]
            channel = d2.selectbox("Channel", channels, index=channels.index(pz["channel"]), key=key("channel"))
            browsers = ["Chrome", "Safari", "MobileWebView", "Edge", "Firefox", "Other_Headless", "Unknown"]
            browser = d3.selectbox("Browser", browsers, index=browsers.index(pz["browser_family"]), key=key("browser"))
            ip_dist = d4.number_input("IP-to-billing distance (km)", 0.0, value=float(pz["ip_to_billing_distance_km"]), step=10.0, key=key("dist"))
            e1, e2, e3 = st.columns(3)
            prior_24h = e1.number_input("Other transactions (24h)", 0, 50, int(pz["prior_tx_count_24h"]), key=key("prior"))
            tsl = e2.number_input("Hours since last transaction", 0.0, value=float(pz["time_since_last_tx_hours"]), step=1.0, key=key("tsl"))
            e3.caption("Device history for this scenario is pre-filled (known device ⇒ lower risk).")
        submitted = st.form_submit_button("Score transaction", type="primary")

    if submitted:
        tx = {
            "type": tx_type, "amount": amount, "oldbalanceOrg": old_org, "oldbalanceDest": old_dest,
            "account_age_days": account_age, "is_new_device": 1 if is_new_dev == "Yes" else 0,
            "browser_family": browser, "channel": channel, "billing_country": bill_c, "shipping_country": ship_c,
            "shipping_billing_mismatch": int(ship_c != bill_c), "ip_country": ip_c,
            "ip_to_billing_distance_km": ip_dist, "failed_payment_attempts_24h": failed_24h,
            "prior_tx_count_24h": prior_24h, "time_since_last_tx_hours": tsl, "tx_hour_of_day": tx_hr,
            "nameDest": pz["nameDest"], "dev_hist_tx_count": pz["dev_hist_tx_count"],
            "dev_hist_amount_mean": pz["dev_hist_amount_mean"],
        }
        try:
            res = api_post("/predict", json_body={"transaction": tx, "model_name": model_choice, "log_to_queue": log_queue})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scoring failed: {exc}")
        else:
            dec = res["decision"]
            if dec == "AUTO_BLOCK":
                st.error("⛔ **Declined automatically.** The risk is high enough that no human review is needed.")
            elif dec == "MANUAL_REVIEW":
                st.warning("⚠️ **Held for analyst review.** "
                           + ("The case now appears in the **Review Queue** tab." if log_queue else "(Not sent to the queue.)"))
            else:
                st.success("✅ **Approved instantly.** No friction for the customer, no analyst involved.")

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Fraud probability", fmt_prob(res["calibrated_probability"]))
            r2.metric("Expected loss", usd(res["expected_loss_usd"]))
            r3.metric("Review ≥ / Block ≥", f"{fmt_thr(res['tau_review_used'])} / {fmt_thr(res['tau_block_used'])}",
                      help="Operating thresholds chosen in Module 5 by minimising business cost.")
            r4.metric("Response time", f"{res['latency_ms']:.0f} ms")

            human = humanize_factors(res["top_risk_factors"], tx)
            cl, cr = st.columns(2)
            with cl:
                st.markdown("#### Yếu tố đóng góp vào điểm của mô hình (không phải nguyên nhân)")
                for r in human["up"]:
                    st.markdown(f"- 🔺 {md(r['text'])}")
                for r in human["down"]:
                    st.markdown(f"- 🟢 {md(r['text'])}")
            with cr:
                st.markdown("#### Model comparison")
                ag = model_agreement(res["comparison_scores"], health["default_thresholds"])
                icon = {"Approve": "🟢", "Review": "🟠", "Block": "🔴"}
                st.dataframe(
                    pd.DataFrame([{"Model": a["model"], "Score": fmt_prob(a["score"]), "Would…": f"{icon[a['verdict']]} {a['verdict']}"} for a in ag]),
                    hide_index=True, width="stretch",
                )
            with st.expander("Technical view: Shapley contributions to the blend score (log-odds)"):
                rf_df = pd.DataFrame(res["top_risk_factors"]).iloc[::-1]
                fig, ax = plt.subplots(figsize=(6, 2.8))
                ax.barh(rf_df["feature"], rf_df["shap_value"], color=["#C53030" if v >= 0 else "#2F855A" for v in rf_df["shap_value"]])
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Contribution to risk (log-odds): red raises, green lowers")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)


# ===========================================================================
# TAB 3 — MODEL HEALTH & POLICY (supervisor view)
# ===========================================================================
STATUS_ICON = {"HEALTHY": "🟢 Healthy", "WARNING": "🟠 Watch", "TRIGGER_RETRAIN": "🔴 Retrain"}

with tab_health:
    st.caption("Historical model comparison and simulated drift experiment. See OOT Monitoring for the deployed replay.")
    st.header("1 · Is the model still healthy?")
    mon = load_monitoring()
    if mon is None:
        st.warning("No monitoring report yet. Run `python -m src.monitoring.run_monitoring`.")
    else:
        st.caption(
            "Source: Module 7 replay of a simulated production stream (10 windows × 5,000 transactions) compared "
            "with the training-time reference. Labels arrive late in reality, so score/feature drift is the early "
            "warning and AUC-PR is the confirmation."
        )
        wins = mon["windows"]
        latest = wins[-1]
        base = mon["reference_baseline"]
        if latest["trigger_status"] == "HEALTHY":
            st.success(f"**Healthy** as of {latest['window_id']} — no trigger fired.")
        else:
            st.error(
                f"**Action needed — latest window {latest['window_id']} ({latest['regime']}).** "
                f"Retraining was first recommended at **{mon['overall_status']['first_retrain_window']}**."
            )
            for t in latest["fired_triggers"]:
                st.markdown(f"- 🔴 {t}")

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Largest feature drift (PSI)", f"{latest['max_feature_psi']:.2f}", help="PSI > 0.10 = watch, > 0.20 = significant shift.")
        h2.metric("Review rate", f"{latest['xgb_review_rate_pct']:.1f}%", delta=f"{latest['xgb_review_rate_pct'] - REVIEW_CAPACITY_PCT:+.1f} pts vs cap", delta_color="inverse")
        h3.metric("XGBoost AUC-PR", f"{latest['xgb_auc_pr']:.2f}", delta=f"{latest['xgb_auc_pr'] - base['xgb_auc_pr']:+.2f} vs reference", delta_color="normal")
        h4.metric("Deep-learning AUC-PR", f"{latest['dl_auc_pr']:.2f}", delta=f"{latest['dl_auc_pr'] - base['dl_auc_pr']:+.2f} vs reference", delta_color="normal")

        wdf = pd.DataFrame(wins)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Review rate vs. capacity (%)**")
            st.line_chart(
                pd.DataFrame({"Review rate %": wdf["xgb_review_rate_pct"], f"Capacity cap {REVIEW_CAPACITY_PCT:.0f}%": REVIEW_CAPACITY_PCT}).set_axis(wdf["window_id"]),
                height=240,
            )
        with ch2:
            st.markdown("**Rolling AUC-PR (higher is better)**")
            st.line_chart(
                pd.DataFrame({
                    "XGBoost": wdf["xgb_auc_pr"], "Deep learning": wdf["dl_auc_pr"],
                    "Retrain line (−5% vs XGB ref.)": base["xgb_auc_pr"] * 0.95,
                }).set_axis(wdf["window_id"]),
                height=240,
            )

        st.markdown("**Window log**")
        st.dataframe(
            pd.DataFrame({
                "Window": wdf["window_id"], "Regime": wdf["regime"], "Frauds": wdf["fraud_count"],
                "Max PSI": wdf["max_feature_psi"], "Score PSI": wdf["xgb_score_psi"],
                "Review %": wdf["xgb_review_rate_pct"], "XGB AUC-PR": wdf["xgb_auc_pr"], "DL AUC-PR": wdf["dl_auc_pr"],
                "Status": wdf["trigger_status"].map(STATUS_ICON),
                "Why": wdf["fired_triggers"].map(lambda t: "; ".join(x.split(" (")[0] for x in t) or "—"),
            }),
            hide_index=True, width="stretch",
        )

        with st.expander("What do the triggers mean and what do we do?"):
            st.markdown(
                """
| Signal | Retrain trigger | Meaning | Action |
| --- | --- | --- | --- |
| Feature drift (PSI) | ≥ 2 features > 0.20 for 2 windows | Customers/fraudsters behave differently from training data | Refresh training window, refit scaler, retrain |
| Review rate | > 5% of traffic | Queue exceeds analyst capacity (often a fraud-rate or mix change) | Re-calibrate scores on recent labels, adjust review threshold |
| Score drift | Score PSI > 0.20 | Model outputs shifted | Audit upstream data feeds, then recalibrate |
| Rolling AUC-PR | Drops > 5% vs reference | Model is missing more fraud | Emergency retrain / promote challenger (deep learning or blend) |
"""
            )
        with st.expander("Interactive Evidently AI reports (large – load on demand)"):
            ev_choice = st.radio("Report", ["Drifted windows (W09–W10)", "Steady windows (W01–W05)"], horizontal=True)
            if st.button("Load Evidently report"):
                ev = Path("reports/monitoring/evidently_data_drift_report.html" if ev_choice.startswith("Drifted") else "reports/monitoring/evidently_steady_report.html")
                if ev.exists():
                    components.html(ev.read_text(encoding="utf-8"), height=800, scrolling=True)
                else:
                    st.info(f"Report not found at {ev}.")

    st.divider()
    st.header("2 · Decision policy: what the thresholds do")
    try:
        info = load_models_info()
        bench = pd.DataFrame(info["benchmark_summary"])
        row = bench[bench["model_key"] == model_choice].iloc[0]
        st.markdown(
            f"For **{MODEL_LABELS[model_choice]}** (change it in the sidebar), every payment lands in one of three zones. "
            "Thresholds were chosen in Module 5 by minimising expected business cost on validation data, "
            "subject to a review-capacity and auto-block false-positive limit."
        )
        z1, z2, z3 = st.columns(3)
        z1.success(f"**Auto-approve**\n\nrisk below {fmt_thr(row['tau_review'])}\n\nNo friction.")
        z2.warning(f"**Manual review**\n\n{fmt_thr(row['tau_review'])} – {fmt_thr(row['tau_block'])}\n\nCosts \\$4 of analyst time per case.")
        z3.error(f"**Auto-block**\n\nrisk at or above {fmt_thr(row['tau_block'])}\n\nA wrong decline costs \\$15 of customer friction.")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Share of traffic reviewed", f"{row['review_rate'] * 100:.1f}%")
        p2.metric("Fraud caught (review + block)", f"{row['fraud_catch_rate_combined'] * 100:.1f}%")
        p3.metric("Good customers wrongly blocked", f"{row['auto_block_fpr'] * 100:.4f}%")
        p4.metric("Expected cost on test set", usd(row["total_cost_usd"]))
        st.caption("Held-out test period (≈1.0M transactions, 676 frauds). Cost model: missed fraud = amount + \\$25, review = \\$4, false decline = \\$15.")

        st.markdown("**Model comparison — classical ML vs. deep learning (held-out test)**")
        show = bench.assign(model=bench["model_key"].map(lambda k: MODEL_LABELS.get(k, k)).where(bench["model_key"].isin(MODEL_LABELS), bench["model_label"]))
        st.dataframe(
            show[["model", "test_auc_pr", "recall_at_fpr_1pct", "review_rate", "fraud_catch_rate_combined", "total_cost_usd", "cpu_latency_ms_per_tx", "artifact_mb"]].rename(columns={
                "model": "Model", "test_auc_pr": "AUC-PR", "recall_at_fpr_1pct": "Recall @ 1% FPR", "review_rate": "Review rate",
                "fraud_catch_rate_combined": "Fraud caught", "total_cost_usd": "Expected cost ($)",
                "cpu_latency_ms_per_tx": "Latency (ms)", "artifact_mb": "Size (MB)",
            }),
            hide_index=True, width="stretch",
            column_config={
                "Review rate": st.column_config.NumberColumn(format="percent"),
                "Fraud caught": st.column_config.NumberColumn(format="percent"),
                "Recall @ 1% FPR": st.column_config.NumberColumn(format="percent"),
                "Expected cost ($)": st.column_config.NumberColumn(format="dollar"),
            },
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load model policy: {exc}")


with tab_capacity:
    capacity_path = Path("reports/ops_capacity_v2.json")
    if not capacity_path.is_file():
        st.warning("Run the capacity analysis to populate this tab.")
    else:
        analysis = json.loads(capacity_path.read_text(encoding="utf-8"))
        options = analysis["staffing_options"]
        columns = st.columns(len(options))
        for column, (name, choice) in zip(columns, options.items()):
            metric = choice["metrics"]["val"]
            column.metric(f'Option {name} · {choice["priority_rule"]}', f'{choice["n_analysts"]} analysts')
            column.caption(f'{metric["sla_breach_rate"]:.1%} breached SLA · P95 {metric["wait_p95_hours"]:.0f}h')
        if analysis["cost_of_sla_usd"] is not None:
            st.caption(f'Estimated cost of meeting validation SLA · {usd(analysis["cost_of_sla_usd"])}')
        rule = st.selectbox("Queue ordering", list(analysis["capacity_curve"]))
        curve = pd.DataFrame(analysis["capacity_curve"][rule]).set_index("n_analysts")
        size = st.select_slider("Analysts per hour", options=curve.index.to_list())
        point = curve.loc[size]
        staff_value = point["incremental_net_usd_per_analyst_hour"]
        cols = st.columns(3)
        cols[0].metric("Incremental net savings per analyst-hour", usd(staff_value) if pd.notna(staff_value) else "—")
        cols[1].metric("Incremental net savings", usd(point["incremental_net_usd_saved"]))
        cols[2].metric("SLA breach rate", f'{point["sla_breach_rate"]:.1%}')
        st.line_chart(curve["incremental_net_usd_saved"])
        st.caption("Validation simulation. Savings compare with zero analysts under the same auto-block and OTP policy.")

with tab_oot:
    path = Path("reports/monitoring/oot_windows.json")
    if not path.is_file():
        st.warning("Run OOT monitoring to populate this tab.")
    else:
        monitoring = json.loads(path.read_text(encoding="utf-8"))
        st.caption("Training reference for drift. Confirmed labels become available one window later. "
                   "Rolling AP pools the last three windows and is restated at the validation fraud rate.")
        windows = []
        for row in monitoring["windows"]:
            available = row["label_metrics"] or {}
            windows.append({
                "Step": row["start_step"], "Score PSI": row["score_psi"],
                "Review rate": row["review_rate"],
                "Rolling AP": (row.get("rolling_performance") or {}).get("adjusted_average_precision"),
                "Precision": available.get("flagged_precision"), "Recall": available.get("flagged_recall"),
                "Level": row.get("level"),
                "Actions": " · ".join(row["triggers"].values()) or "None",
                **{f'Option {name} breach rate': v["breach_rate"] for name, v in row["queue"].items()},
            })
        frame = pd.DataFrame(windows).set_index("Step")
        st.line_chart(frame[["Rolling AP", "Precision", "Recall"]])
        st.dataframe(frame, width="stretch")
