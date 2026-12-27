"""Calls from the console to the scoring API."""

from __future__ import annotations

import os
from typing import Any, Dict

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")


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
