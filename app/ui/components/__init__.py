"""Custom interactive parts of the console, built on st.components.v2.

Each part is a plain JavaScript module next to this file. Text from transactions reaches the page through
`textContent` only, never as HTML.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List

import streamlit as st

HERE = Path(__file__).parent


@lru_cache(maxsize=None)
def _source(name: str) -> Dict[str, str]:
    js = (HERE / f"{name}.js").read_text(encoding="utf-8")
    if name == "world_map":
        js = f"const WORLD = {(HERE.parent / 'assets' / 'world_map.json').read_text(encoding='utf-8')};\n{js}"
    return {"js": js, "css": (HERE / f"{name}.css").read_text(encoding="utf-8")}


def _mount(name: str, key: str, data: Dict[str, Any], on_pick: Callable[[str], None] | None = None) -> None:
    def picked() -> None:
        value = st.session_state[key].pick
        if on_pick is not None and value is not None:
            on_pick(value)

    render = st.components.v2.component(f"fraud_{name}", html='<div class="root"></div>', **_source(name))
    render(key=key, data=data, on_pick_change=picked)


def flow_map(payments: List[Dict[str, Any]], key: str, on_pick: Callable[[str], None]) -> None:
    """Replay of scored payments: from the customer's country to one of the three decisions."""
    _mount("world_map", key, {"mode": "flow", "payments": payments}, on_pick)


def route_map(billing: str, shipping: str, ip: str, km: float, key: str) -> None:
    """Billing, shipping and IP country of one payment."""
    _mount("world_map", key, {"mode": "route", "billing": billing, "shipping": shipping, "ip": ip, "km": km})


def case_list(cases: List[Dict[str, Any]], selected: str, key: str, on_pick: Callable[[str], None]) -> None:
    """The analyst's work list."""
    _mount("case_list", key, {"cases": cases, "selected": selected}, on_pick)


def choice_cards(items: List[Dict[str, Any]], selected: str, key: str, on_pick: Callable[[str], None],
                 compact: bool = False) -> None:
    """A row of cards where one is active."""
    _mount("choice_cards", key, {"items": items, "selected": selected, "compact": compact}, on_pick)


def risk_scale(probability: float, tau_review: float, tau_block: float, key: str) -> None:
    """The score on a log scale, with the zones where payments are approved, reviewed and blocked."""
    _mount("risk_scale", key, {"p": probability, "review": tau_review, "block": tau_block})
