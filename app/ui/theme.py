"""Look of the console: one stylesheet, small HTML blocks and the chart style.

The interface is ink on paper. Colour is reserved for the three decisions, so green, amber and red always
mean approve, review and block. Charts that do not show decisions use blue.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import plotly.graph_objects as go
import streamlit as st

INK, MUTED, LINE, BLUE, GREY = "#17212b", "#5a6772", "#e3e8eb", "#257de0", "#b4bec6"
DECISIONS: Dict[str, Dict[str, str]] = {
    "AUTO_APPROVE": {"label": "Approved", "color": "#12a05c", "cls": "approve", "icon": "✓"},
    "MANUAL_REVIEW": {"label": "To an analyst", "color": "#f0a30a", "cls": "review", "icon": "!"},
    "AUTO_BLOCK": {"label": "Blocked", "color": "#dc3c3d", "cls": "block", "icon": "✕"},
}


def inject_css() -> None:
    st.html(f"<style>{Path(__file__).with_name('theme.css').read_text(encoding='utf-8')}</style>")


def badge(decision: str, label: str | None = None) -> str:
    d = DECISIONS[decision]
    return f'<span class="badge {d["cls"]}"><i>{d["icon"]}</i>{escape(label or d["label"])}</span>'


def stat_row(stats: Iterable[Tuple[str, str, str]]) -> None:
    """A row of (value, label, note). All text is escaped."""
    cells = "".join(
        f'<div class="stat"><b>{escape(v)}</b><span>{escape(label)}</span><small>{escape(note)}</small></div>'
        for v, label, note in stats
    )
    st.html(f'<div class="stats">{cells}</div>')


def section(title: str, text: str = "") -> None:
    st.html(f'<div class="section"><h2>{escape(title)}</h2>{f"<p>{escape(text)}</p>" if text else ""}</div>')


def signal_bars(reasons: Dict[str, List[Dict[str, Any]]]) -> str:
    """Reasons as bars around a centre line: right raises the risk, left lowers it."""
    rows = sorted(reasons["up"] + reasons["down"], key=lambda r: -abs(r["impact"]))
    if not rows:
        return '<p class="muted">No single signal dominates this score.</p>'
    top = max(abs(r["impact"]) for r in rows) or 1.0
    out = []
    for i, r in enumerate(rows):
        width, side = 50 * abs(r["impact"]) / top, "up" if r["impact"] >= 0 else "down"
        out.append(
            f'<li style="--w:{width:.1f}%;--d:{i * 70}ms"><span>{escape(r["text"])}</span>'
            f'<div class="track {side}" title="{r["impact"]:+.2f} log-odds"><i></i></div></li>'
        )
    return ('<div class="signals-key"><span>← lowers risk</span><span>raises risk →</span></div>'
            f'<ul class="signals">{"".join(out)}</ul>')


def style_figure(fig: go.Figure, height: int = 320, **layout: Any) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=16, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Archivo, sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family="Archivo, sans-serif", color="#ffffff", size=13)),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"), **layout,
    )
    fig.update_layout(xaxis_title_font=dict(color=MUTED, size=13), yaxis_title_font=dict(color=MUTED, size=13))
    axis = dict(gridcolor=LINE, linecolor=LINE, zeroline=False, tickfont=dict(color=MUTED),
                automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, width="stretch", theme=None, config={"displayModeBar": False})
