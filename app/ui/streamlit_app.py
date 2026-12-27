"""Fraud review console (Streamlit).

Primary deliverable (project brief, Module 6): a demo interface that simulates a fraud-analyst review queue.

1. Overview          - live replay of scored payments and the result on the test period.
2. Review queue      - the analyst's work list: why each case was held, decide and close.
3. Try a payment     - change any detail of a payment and see the decision again.
4. Model performance - model comparison, what the model looks at, block threshold (Module 5).
5. Staffing          - how many analysts the review queue needs.
6. Monitoring        - drift, performance and retraining alerts after the test period (Module 7).

Each page lives in `app/ui/views/`.
"""

from __future__ import annotations

from functools import partial

import requests
import streamlit as st

from app.ui.client import API_BASE_URL, api_get
from app.ui.theme import inject_css
from app.ui.views import monitoring, overview, performance, review, simulator, staffing

st.set_page_config(page_title="Payment fraud review desk", page_icon=":material/shield_person:", layout="wide")
inject_css()

try:
    health = api_get("/health")
except requests.RequestException as exc:
    st.error(f"The scoring API at {API_BASE_URL} does not answer. Reload the page in a minute. ({exc})")
    st.stop()

VIEWS = [
    ("overview", overview, "Overview", ":material/public:"),
    ("review", review, "Review queue", ":material/fact_check:"),
    ("try", simulator, "Try a payment", ":material/point_of_sale:"),
    ("performance", performance, "Model performance", ":material/monitoring:"),
    ("staffing", staffing, "Staffing", ":material/groups:"),
    ("monitoring", monitoring, "Monitoring", ":material/ecg_heart:"),
]
pages = {
    name: st.Page(partial(view.render, health), title=title, icon=icon, url_path=name, default=name == "overview")
    for name, view, title, icon in VIEWS
}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="top").run()
