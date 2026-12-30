"""Every page of the console draws without an error against the real scoring API."""

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.api.main import app
from app.ui import client as ui_client

PAGES = ["overview", "review", "simulator", "performance", "staffing", "monitoring"]


def _page(name: str) -> None:
    import importlib

    import streamlit as st

    from app.ui.client import api_get

    st.session_state.setdefault("pages", {})
    importlib.import_module(f"app.ui.views.{name}").render(api_get("/health"))


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FRAUD_DB_PATH", str(tmp_path_factory.mktemp("console") / "queue.sqlite"))
        with TestClient(app) as http:
            patch.setattr(ui_client, "API_BASE_URL", "")
            patch.setattr(ui_client.requests, "get", lambda url, timeout=None, **kw: http.get(url, **kw))
            patch.setattr(ui_client.requests, "post", lambda url, timeout=None, **kw: http.post(url, **kw))
            yield http


@pytest.mark.parametrize("name", PAGES)
def test_page_draws_with_an_empty_queue(api, name):
    page = AppTest.from_function(_page, args=(name,), default_timeout=60).run()
    assert not page.exception


@pytest.mark.parametrize("name", PAGES)
def test_page_draws_with_payments(api, name):
    if not api.get("/health").json()["logged_transactions"]:
        assert api.post("/simulate_batch", params={"n": 40}).status_code == 200
    page = AppTest.from_function(_page, args=(name,), default_timeout=60).run()
    assert not page.exception


@pytest.mark.parametrize(("story", "outcome", "decision"), [
    ("Honest customer travelling", "Handled automatically: approved", "AUTO_APPROVE"),
    ("Stolen login empties the account", "Handled automatically: blocked", "AUTO_BLOCK"),
    ("real:MANUAL_REVIEW", "Needs a person: added to the review queue", "MANUAL_REVIEW"),
])
def test_sent_payment_says_who_handles_it_and_reaches_the_queue(api, story, outcome, decision):
    page = AppTest.from_function(_page, args=("simulator",), default_timeout=60)
    page.session_state["try_start"] = story
    page.run()
    next(b for b in page.button if b.label == "Send this payment").click().run()
    assert not page.exception
    assert any(outcome in str(h.proto) for h in page.get("html"))
    sent = page.session_state["sent"]["id"]

    logged = api.get("/queue", params={"decision": decision, "limit": 500}).json()
    assert sent in [c["tx_id"] for c in logged]
    waiting = api.get("/queue", params={"decision": "MANUAL_REVIEW", "disposition": "PENDING", "order": "fifo", "limit": 500}).json()
    # Newest arrival, so last in a first in, first out queue. Automatic decisions never wait for a person.
    assert (sent in [c["tx_id"] for c in waiting]) == (decision == "MANUAL_REVIEW")
    if decision == "MANUAL_REVIEW":
        assert waiting[-1]["tx_id"] == sent

    review = AppTest.from_function(_page, args=("review",), default_timeout=60)
    review.session_state["case_id"], review.session_state["sent_ids"] = sent, [sent]
    review.run()
    assert not review.exception
    assert review.session_state["case_id"] == sent
