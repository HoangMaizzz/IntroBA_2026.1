"""Streamlit Community Cloud entry point.

Starts the FastAPI scoring API in a background thread (127.0.0.1:8000),
then runs the Fraud Analyst Console (app/ui/streamlit_app.py) unchanged.
"""
import os
import runpy
import socket
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:8000")
os.environ.setdefault("FRAUD_DB_PATH", "/tmp/fraud_ops.db")

import requests  # noqa: E402
import streamlit as st  # noqa: E402

DEMO_CASES = 60
DEMO_MAX_AGE = timedelta(hours=2)  # cases arrive up to 2 h back, so none is past the 4-hour limit on opening


def _api_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=0.5):
            return True
    except OSError:
        return False


@st.cache_resource(show_spinner="Starting scoring API...")
def start_api() -> bool:
    if not _api_up():
        import uvicorn
        from app.api.main import app as api_app

        config = uvicorn.Config(api_app, host="127.0.0.1", port=8000, log_level="warning")
        server = uvicorn.Server(config)
        threading.Thread(target=server.run, daemon=True).start()
    for _ in range(120):
        if _api_up():
            return True
        time.sleep(0.5)
    return False


@st.cache_resource
def queue_lock() -> threading.Lock:
    """One lock for all visitors, so two people who arrive together do not fill the queue twice."""
    return threading.Lock()


def fill_demo_queue() -> None:
    """Give a first-time visitor cases to review: the host wipes the queue whenever the app restarts.

    Cases older than DEMO_MAX_AGE are replaced, so the demo does not greet anyone with days-old waiting times.
    """
    base = os.environ["API_BASE_URL"]
    latest = requests.get(f"{base}/queue", params={"decision": "ALL", "limit": 500}, timeout=15).json()
    stamps = [t for case in latest for t in (case["created_at"], case["reviewed_at"]) if t]
    if stamps and datetime.now(timezone.utc) - max(map(datetime.fromisoformat, stamps)) < DEMO_MAX_AGE:
        return
    if stamps:
        requests.post(f"{base}/admin/reset_demo", timeout=15).raise_for_status()
    requests.post(f"{base}/simulate_batch", params={"n": DEMO_CASES}, timeout=60).raise_for_status()


start_api()
if "demo_queue_checked" not in st.session_state:
    st.session_state["demo_queue_checked"] = True
    try:
        with queue_lock():
            fill_demo_queue()
    except requests.RequestException:
        pass  # the console still works, and "Load demo traffic" fills the queue by hand
runpy.run_path(str(ROOT / "app" / "ui" / "streamlit_app.py"), run_name="__main__")
