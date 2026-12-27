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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:8000")
os.environ.setdefault("FRAUD_DB_PATH", "/tmp/fraud_ops.db")

import streamlit as st  # noqa: E402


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


start_api()
runpy.run_path(str(ROOT / "app" / "ui" / "streamlit_app.py"), run_name="__main__")
