"""What happened after launch: drift, performance and what the alerts ask for."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui import components
from app.ui.theme import BLUE, GREY, INK, MUTED, section, show, stat_row, style_figure
from app.ui.views.shell import header

LEVELS = {
    "healthy": ("Healthy", "Healthy", "Nothing to do"), "info": ("Info", "For information", "A known, harmless change"),
    "operate": ("Operate", "Operations", "Change staffing or thresholds"), "investigate": ("Investigate", "Investigate", "Someone should look"),
    "retrain": ("Retrain", "Retrain", "Train the model again"),
}
FEATURES = {
    "amount": "Amount", "oldbalanceOrg": "Sender's balance", "ip_to_billing_distance_km": "IP distance",
    "account_age_days": "Account age", "failed_payment_attempts_24h": "Failed attempts",
    "prior_tx_count_24h": "Payments in 24 hours", "velocity_burst_score": "Payment pace", "is_new_device": "New device",
    "dev_other_customers": "Others on the device",
}


def _pick(value: str) -> None:
    st.session_state["window"] = int(value)


def _lines(frame: pd.DataFrame, series: Dict[str, str], selected: int | None = None) -> go.Figure:
    fig = go.Figure()
    for name, color in series.items():
        fig.add_scatter(x=frame.index, y=frame[name], name=name, mode="lines+markers", line=dict(color=color, width=2.5),
                        marker=dict(size=7), hovertemplate="%{y:.3f}")
    if selected is not None:
        fig.add_vline(x=selected, line=dict(color=INK, width=1))
    fig = style_figure(fig, 300, hovermode="x unified")
    fig.update_layout(hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)))
    fig.update_xaxes(title_text="Day", dtick=1, showgrid=False)
    return fig


def _drill(drill: Dict[str, Any], start_day: int) -> None:
    section("What if fraudsters change tactics?",
            "A drill: from the marked day on, each fraud takes a smaller amount, to look like a normal payment. "
            "Watch when the retraining alert fires.")
    options = {"no_change": "No change", "0.5": "Half the amount", "0.25": "A quarter", "0.1": "A tenth"}
    choice = st.segmented_control("Fraud amounts", list(options), default="0.5", required=True, format_func=options.get)
    base = drill["no_change"]
    run = base if choice == "no_change" else drill["amount_share"][choice]
    first = base["windows"][0]["start_step"]
    days = [(w["start_step"] - first) // 24 + 1 for w in run["windows"]]
    frame = pd.DataFrame({
        "Without the change": [w["rolling"]["adjusted_average_precision"] for w in base["windows"]],
        "In the drill": [w["rolling"]["adjusted_average_precision"] for w in run["windows"]],
        "blocked": [w["auto_block_recall"] for w in run["windows"]],
        "flagged": [w["flagged_recall"] for w in run["windows"]],
    }, index=days)
    fired = run["retrain_decision_steps"]
    chart, text = st.columns([2, 1], gap="large")
    with chart:
        fig = _lines(frame, {"Without the change": GREY, "In the drill": BLUE})
        fig.add_vline(x=start_day, line=dict(color=INK, width=1), annotation_text="Tactics change", annotation_position="bottom right")
        fig.update_yaxes(title_text="Average precision, last 3 days")
        show(fig, "drill")
    after = frame[frame.index >= start_day]
    with text:
        stat_row([(f"{len(fired)}" if fired else "None", "retraining alerts",
                   f"First on day {(fired[0] - first) // 24 + 1}" if fired else "The model still works")])
        stat_row([(f"{after['blocked'].mean():.0%}", "of fraud blocked after the change", f"{after['flagged'].mean():.0%} blocked or reviewed")])


def render(health: Dict[str, Any]) -> None:
    header("Monitoring", "The 15 days after the test period, checked day by day. Pick a day to see what the system found and "
           "what it asks people to do.", health)
    path = Path("reports/monitoring/oot_windows.json")
    if not path.is_file():
        st.warning("Run the monitoring stage to fill this page.")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    windows = data["windows"]
    n = len(windows)
    selected = st.session_state.setdefault("window", next(
        (i for i, w in enumerate(windows, 1) if w["level"] == "investigate"), 1))
    components.choice_cards(
        [{"id": str(i), "title": f"Day {i}", "text": LEVELS[w["level"]][0], "level": w["level"],
          "hint": f"{LEVELS[w['level']][1]}: {LEVELS[w['level']][2].lower()}"} for i, w in enumerate(windows, 1)],
        str(selected), key="days", on_pick=_pick, compact=True,
    )
    counts = data["level_counts"]
    st.caption("Number of days: " + ", ".join(f"{LEVELS[k][1].lower()} {counts.get(k, 0)}" for k in LEVELS))

    w = windows[selected - 1]
    _, name, meaning = LEVELS[w["level"]]
    labels = w["label_metrics"] or {}
    detail, drift = st.columns([1.25, 1], gap="large")
    with detail, st.container(border=True, key="panel_day"):
        st.markdown(f"#### Day {selected}: {name}")
        actions = list(w["triggers"].values())
        for action in actions or [f"{meaning}."]:
            st.markdown(f"- {action}")
        stat_row([
            (f"{w['rows']:,}", "payments", f"{w['review_rate']:.1%} sent to analysts"),
            (f"{labels['flagged_recall']:.1%}" if labels else "Waiting", "of fraud caught the day before", "Labels arrive a day late"),
            (f"{labels['flagged_precision']:.0%}" if labels else "Waiting", "of flagged payments were fraud", "The day before, blocked or reviewed"),
        ])
    with drift:
        section("What changed since training")
        if w["enough_rows"]:
            top = sorted(w["feature_psi"].items(), key=lambda kv: -kv[1])[:6]
            fig = go.Figure(go.Bar(
                x=[v for _, v in top], y=[FEATURES.get(k, k) for k, _ in top], orientation="h", width=0.6,
                marker=dict(color=[BLUE if v >= 0.25 else GREY for _, v in top], cornerradius=4), text=[f"{v:.2f}" for _, v in top],
                textposition="outside", cliponaxis=False, hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>"))
            fig = style_figure(fig, 215, showlegend=False)
            fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, max(0.5, top[0][1] * 1.15)])
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
            show(fig, "psi")
            st.caption("Drift (PSI). Blue is above 0.25, a common sign of a large shift. Pace moves because total traffic moves.")
        else:
            st.html(f'<div class="empty"><b>Too few payments</b>Only {w["rows"]:,} payments that day, so drift is not judged.</div>')

    frame = pd.DataFrame({
        "Average precision, last 3 days": [(x.get("rolling_performance") or {}).get("adjusted_average_precision") for x in windows],
        "Fraud caught": [(x["label_metrics"] or {}).get("flagged_recall") for x in windows],
        "Flagged that were fraud": [(x["label_metrics"] or {}).get("flagged_precision") for x in windows],
    }, index=range(1, n + 1))
    a, b = st.columns(2, gap="large")
    with a:
        section("Ranking quality", "Average precision over the last three days with labels. Labels arrive a day late.")
        fig = _lines(frame, {"Average precision, last 3 days": BLUE}, selected)
        floor = data["rules"]["ap_floor"] * data["validation_baseline_ap"]
        fig.add_hline(y=floor, line=dict(color=MUTED, width=1), annotation_text=f"Alert below {floor:.3f}", annotation_position="bottom left")
        fig.update_layout(showlegend=False)
        fig.update_yaxes(range=[0.84, 1.0])
        show(fig, "ap_days")
    with b:
        section("Catching fraud", "As known on each day, from the labels of the day before.")
        fig = _lines(frame, {"Fraud caught": BLUE, "Flagged that were fraud": "#f47230"}, selected)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        show(fig, "catch_days")

    drill = data.get("adaptive_fraud_drill")
    if drill:
        _drill(drill, (drill["start_step"] - windows[0]["start_step"]) // 24 + 1)
    with st.expander("All days in a table"):
        st.dataframe(pd.DataFrame([{
            "Day": i, "Payments": x["rows"], "Level": LEVELS[x["level"]][1], "Score PSI": x["score_psi"],
            "Review rate": x["review_rate"], "Rolling AP": frame.iloc[i - 1, 0], "Recall": frame.iloc[i - 1, 1],
            "Precision": frame.iloc[i - 1, 2], "Actions": " ".join(x["triggers"].values()) or "None",
            **{("Cases past limit" if len(x["queue"]) == 1 else f"Option {k} past limit"): v["breach_rate"] for k, v in x["queue"].items()},
        } for i, x in enumerate(windows, 1)]), hide_index=True, width="stretch")
