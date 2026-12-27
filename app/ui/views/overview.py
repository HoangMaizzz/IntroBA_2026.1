"""Start page: live replay of scored payments, and what the system achieved on the test period."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from app.ui import components
from app.ui.client import api_get, load_models_info
from app.ui.explain import fmt_prob, usd
from app.ui.theme import badge, section, stat_row
from app.ui.views.shell import go, header, open_case, scoring_model, simulate

REPLAY = 60


def _replay(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest = sorted(items, key=lambda it: it["created_at"])[-REPLAY:]
    return [
        {"id": it["tx_id"], "amount": it["amount"], "type": it["tx_type"].replace("_", " ").capitalize(),
         "billing": it["payload"].get("billing_country"),
         "ip": it["payload"].get("ip_country") or "Unknown",
         "decision": it["decision"], "risk": fmt_prob(it["calibrated_prob"])}
        for it in latest
    ]


def _waffle(approved: int, reviewed: int, blocked: int) -> str:
    """One dot for every 1,000 payments, 13 to a column."""
    kinds = ["review"] * round(reviewed / 1000) + ["block"] * round(blocked / 1000)
    kinds = ["approve"] * (round((approved + reviewed + blocked) / 1000) - len(kinds)) + kinds
    dots = "".join(f'<i class="{kind}" style="--d:{i // 13 * 11}ms"></i>' for i, kind in enumerate(kinds))
    label = f"{approved:,} approved, {reviewed:,} reviewed, {blocked:,} blocked"
    return f'<div class="dots" role="img" aria-label="{label}">{dots}</div>'


def render(health: Dict[str, Any]) -> None:
    header("Every payment ends in one of three decisions",
           "The model scores each payment before it goes through. Safe ones pass, clear fraud is blocked, "
           "and an analyst decides the rest.", health)

    items = api_get("/queue", params={"decision": "ALL", "limit": 500})
    if items:
        components.flow_map(_replay(items), key="overview_flow", on_pick=open_case)
        if st.session_state.pop("open_queue", False):
            go("review")
    else:
        st.html('<div class="empty"><b>No payments yet</b>Send some to see them on the map.</div>')
    a, b, note = st.columns([1.1, 1.1, 2.6], vertical_alignment="center")
    if a.button("Review the waiting cases", type="primary", width="stretch", icon=":material/fact_check:"):
        go("review")
    if b.button("Send 30 new payments", width="stretch", icon=":material/send:"):
        simulate(30, scoring_model(health))
        st.rerun()
    note.caption("Real scores for payments from the test period, with extra risky ones. A line starts in the customer's "
                 "billing country. A white line shows an IP address abroad.")

    test = load_models_info().get("serving_test")
    if not test:
        return
    p = test["policy"]
    fraud = round(p["precision_auto_block"] * p["auto_block_count"] / p["fraud_catch_rate_auto_block"])
    stopped = p["manual_review_count"] + p["auto_block_count"]
    section(f"About {1000 * stopped / test['rows']:.0f} in every 1,000 payments are stopped",
            f"The test period has {test['rows']:,} payments that the model never saw in training. Each dot is 1,000 of them.")
    total = test["rows"]
    st.html(
        '<div class="waffle">' + _waffle(p["auto_approve_count"], p["manual_review_count"], p["auto_block_count"])
        + "<dl>"
        + "".join(
            f'<div><dt>{badge(key)}</dt><dd><b>{n / total:.2%}</b>{n:,} payments</dd></div>'
            for key, n in [("AUTO_APPROVE", p["auto_approve_count"]), ("MANUAL_REVIEW", p["manual_review_count"]),
                           ("AUTO_BLOCK", p["auto_block_count"])])
        + "</dl></div>"
    )
    stat_row([
        (f"{fraud - p['fn_count']} of {fraud}", "frauds stopped or held", "None was approved automatically"
         if p["fn_count"] == 0 else f"{p['fn_count']} approved by mistake"),
        (f"{p['fraud_catch_rate_auto_block']:.0%}", "of fraud blocked with no analyst", "The rest waits for a person"),
        (f"{p['fp_block_count']:,}", "good payments blocked by mistake", f"{p['auto_block_fpr']:.2%} of good payments"),
        (usd(p["total_cost_usd"]), "cost of fraud and controls", "If analysts never make a mistake"),
    ])
