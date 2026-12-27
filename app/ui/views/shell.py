"""What every page shares: the header with the API status and the demo controls."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from app.ui.client import api_post
from app.ui.explain import MODEL_LABELS, PRIORITY_BANDS, SLA_HOURS

MODEL_KEYS = ["gbdt_dl_blend", "xgb", "dl_tabular_resnet_focal"]


def go(page: str) -> None:
    st.switch_page(st.session_state["pages"][page])


def open_case(tx_id: str) -> None:
    """Show this case the next time the review queue is drawn."""
    st.session_state["case_id"] = tx_id
    st.session_state["open_queue"] = True


def scoring_model(health: Dict[str, Any]) -> str:
    return st.session_state.get("scoring_model", health["champion_model"])


def simulate(n: int, model: str) -> None:
    with st.spinner("Scoring new payments…"):
        counts = api_post("/simulate_batch", params={"n": n, "model_name": model})["decision_counts"]
    st.toast(f"{n} new payments: {counts['AUTO_APPROVE']} approved, {counts['MANUAL_REVIEW']} to an analyst, "
             f"{counts['AUTO_BLOCK']} blocked")


def header(title: str, lead: str, health: Dict[str, Any]) -> None:
    left, right = st.columns([3.4, 1.2], vertical_alignment="top")
    with left:
        st.title(title, anchor=False)
        st.html(f'<p class="page-lead">{lead}</p>')
    with right:
        # The keep-awake check of the live demo looks for the words "Scoring API online".
        st.html(f'<div class="online"><i></i>Scoring API online · {health["total_features"]} signals</div>')
        with st.popover("Demo controls", icon=":material/tune:", width="stretch"):
            model = st.selectbox(
                "Model for new payments", MODEL_KEYS, format_func=lambda k: MODEL_LABELS[k],
                index=MODEL_KEYS.index(scoring_model(health)),
                help="Cases already in the queue keep the model that scored them.",
            )
            st.session_state["scoring_model"] = model
            n = st.slider("Payments to send", 10, 100, 30, step=10)
            if st.button("Send new payments", icon=":material/send:", width="stretch", type="primary"):
                simulate(n, model)
                st.rerun()
            if st.button("Clear and start again", icon=":material/restart_alt:", width="stretch",
                         help="Removes every payment and decision, then sends 60 new payments."):
                api_post("/admin/reset_demo")
                simulate(60, model)
                st.session_state.pop("case_id", None)
                st.rerun()
            bands = ", ".join(f"{label.split(' · ')[0]} from \\${floor:,.0f}" for floor, label in PRIORITY_BANDS[:-1])
            st.caption(
                f"Payments come from the test period, with extra risky ones so there is something to review. "
                f"Team assumptions: a case should wait at most {SLA_HOURS:.0f} hours. Priority by expected loss: {bands}."
            )
