"""How many analysts the review queue needs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.explain import usd, usd_short
from app.ui.theme import BLUE, INK, section, show, stat_row, style_figure
from app.ui.views.shell import header

ORDERS = {"prob": "Highest probability first", "expected_loss": "Highest expected loss first",
          "net_value": "Highest net value first", "fifo": "First in, first out"}


def _money(v: float) -> str:
    return "No data" if pd.isna(v) else f"-{usd_short(-v)}" if v < 0 else usd_short(v)


def _curve(curve: pd.DataFrame, field: str, size: int, percent: bool = False) -> go.Figure:
    fmt = ".0%" if percent else "$,.3s"
    fig = go.Figure(go.Scatter(x=curve.index, y=curve[field], mode="lines", line=dict(color=BLUE, width=2.5),
                               hovertemplate=f"%{{x}} analysts: %{{y:{fmt}}}<extra></extra>"))
    fig.add_vline(x=size, line=dict(color=INK, width=1))
    fig.add_scatter(x=[size], y=[curve.loc[size, field]], mode="markers", hoverinfo="skip",
                    marker=dict(size=13, color=INK, line=dict(color="#fff", width=2)))
    fig = style_figure(fig, 290, showlegend=False, hovermode="x")
    fig.update_xaxes(title_text="Analysts on shift each hour", showgrid=False)
    fig.update_yaxes(tickformat=fmt if percent else "$~s")
    return fig


def render(health: Dict[str, Any]) -> None:
    header("Staffing", "Too few analysts and cases wait too long. Too many and the team costs more than it saves. "
           "Set the team size and see.", health)
    path = Path("reports/ops_capacity_v3.json")
    if not path.is_file():
        st.warning("Run the capacity analysis (stage 14) to fill this page.")
        return
    analysis = json.loads(path.read_text(encoding="utf-8"))
    best, options = analysis["recommended"], analysis["staffing_options"]
    st.session_state.setdefault("staff_rule", best["priority_rule"])
    st.session_state.setdefault("staff_size", best["n_analysts"])

    def use(option: Dict[str, Any]) -> None:
        st.session_state.update(staff_rule=option["priority_rule"], staff_size=option["n_analysts"])

    limit = analysis["parameters"]["sla_hours"]
    notes = {"A": "Saves the most money", "B": f"Keeps the {limit}-hour limit"}
    if len(options) == 1:
        notes["A"] = f"Saves the most money and keeps the {limit}-hour limit"
    for box, (name, option) in zip(st.columns(len(options)), options.items()):
        with box, st.container(border=True, key=f"panel_option_{name}"):
            metric = option["metrics"]["val"]
            title = "Recommended" if len(options) == 1 else f"Option {name}"
            st.markdown(f"#### {title}: {option['n_analysts']} analysts")
            st.write(f"{notes.get(name, '')}. {ORDERS[option['priority_rule']]}. "
                     f"{metric['sla_breach_rate']:.0%} of cases wait past the limit.")
            st.button(f"Show {title.lower() if len(options) > 1 else 'this team'}", key=f"use_{name}", on_click=use, args=(option,))

    a, b = st.columns([1, 2], gap="large")
    rule = a.selectbox("Queue order", list(ORDERS), format_func=ORDERS.get, key="staff_rule")
    curve = pd.DataFrame(analysis["capacity_curve"][rule]).set_index("n_analysts")
    size = b.select_slider("Analysts on shift each hour", options=curve.index.to_list(), key="staff_size")
    point = curve.loc[size]
    stat_row([
        (_money(point["incremental_net_usd_saved"]), "saved by the team, after wages", "Against having no analysts"),
        (_money(point["incremental_net_usd_per_analyst_hour"]), "saved per analyst-hour", f"One hour costs {usd(analysis['parameters']['analyst_hour_cost_usd'])}"),
        (f"{point['sla_breach_rate']:.0%}", "of cases wait past the limit", "They are released without a check"),
        (f"{int(point['n_reviewed']):,}", "cases reviewed", f"of {int(point['n_candidates']):,} held"),
    ])
    left, right = st.columns(2, gap="large")
    with left:
        section("Money saved")
        show(_curve(curve, "incremental_net_usd_saved", size), "staff_money")
    with right:
        section("Cases past the limit")
        show(_curve(curve, "sla_breach_rate", size, percent=True), "staff_wait")

    timeline = pd.DataFrame(analysis["test_timeline"])
    section(f"Hour by hour in the test period, with {best['n_analysts']} analysts",
            "Held payments arrive in waves, so the backlog grows during the day and clears overnight.")
    fig = go.Figure()
    fig.add_bar(x=timeline["step"], y=timeline["n_candidates"], name="New cases", marker=dict(color="#cbd5db"),
                hovertemplate="%{y:,} new cases<extra></extra>")
    fig.add_scatter(x=timeline["step"], y=timeline["queue_backlog"], name="Still waiting", mode="lines",
                    line=dict(color=BLUE, width=2.5), hovertemplate="%{y:,} still waiting<extra></extra>")
    fig = style_figure(fig, 290, hovermode="x unified", bargap=0.15)
    fig.update_layout(hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)))
    fig.update_xaxes(title_text="Hour of the simulation", showgrid=False)
    show(fig, "staff_timeline")
    p = analysis["parameters"]
    st.caption(
        f"Simulation. Team assumptions: {p['cases_per_analyst_hour']} cases per analyst-hour, analysts catch "
        f"{p['analyst_catch_rate']:.0%} of fraud. The cards, curves and figures use "
        "validation data.")
