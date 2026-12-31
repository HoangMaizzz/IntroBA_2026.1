"""How good the model is, what it looks at and what the block threshold trades off."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.client import load_models_info
from app.ui.explain import fmt_thr, usd, usd_short
from app.ui.theme import BLUE, GREY, INK, section, show, stat_row, style_figure
from app.ui.views.shell import header
from src.config import COST_CONFIG

GROUP_NAMES = {
    "amount": "Amount", "type": "Payment type", "balance": "Sender's balance", "device": "Device history",
    "hour": "Time of day", "velocity": "Payment pace", "customer": "Customer's habits", "dest": "Recipient",
    "failed": "Failed attempts", "geo_ship": "Shipping country", "geo_ip": "IP location", "age": "Account age",
    "channel": "Channel and browser", "device_ship": "New device and address", "ip_young": "Foreign IP, young account",
}
THRESHOLD_NOTES = {
    "deployed": "in use", "robust_rule": "robust rule", "max_f1": "best F1",
    "default_50pct": "common default", "previous_70pct": "previous setting",
}


def _read(path: str) -> Dict[str, Any] | None:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def _bars(names: list, values: list, highlight: str | None, text: list, hover: str, height: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", width=0.62, text=text, textposition="outside", cliponaxis=False,
        marker=dict(color=[BLUE if highlight in (None, n) else GREY for n in names], cornerradius=4), hovertemplate=hover,
    ))
    fig = style_figure(fig, height, showlegend=False)
    fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, max(values) * 1.15])
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    return fig


def _pct(tau: float) -> str:
    return f"{100 * tau:.2g}%"


def benefit_by_threshold(report: Dict[str, Any], period: str) -> pd.DataFrame:
    """What automatic blocking earns at each threshold, with no analyst involved.

    Benefit = fraud value blocked automatically - wrong blocks * cost of one wrong block.
    """
    total, fee = report["periods"][period], COST_CONFIG.chargeback_fee_usd
    frame = pd.DataFrame(report["costs"]["periods"][period]).set_index("threshold")
    # The stored losses include the chargeback fee of each fraud. Only the payment amounts count here.
    left = frame["approved_fraud_usd"] + frame["reviewed_fraud_usd"] - fee * (total["frauds"] - frame["frauds_blocked"])
    frame["blocked_usd"] = total["fraud_usd"] - left
    frame["benefit_usd"] = frame["blocked_usd"] - COST_CONFIG.false_decline_friction_cost_usd * frame["wrong_blocks"]
    frame["gain_usd"] = frame["benefit_usd"] - frame.loc[report["thresholds"]["previous_70pct"], "benefit_usd"]
    return frame[["frauds_blocked", "wrong_blocks", "blocked_usd", "benefit_usd", "gain_usd"]]


def _benefit(report: Dict[str, Any], period: str, tau: float) -> None:
    frame = benefit_by_threshold(report, period)
    used, now = report["thresholds"]["deployed"], frame.loc[tau]
    shown = frame.loc[[t for t in frame.index if t in {0.005, 0.01, 0.05, 0.1, *(report["thresholds"][k] for k in THRESHOLD_NOTES)}]]
    names = {t: _pct(t) for t in shown.index}
    st.markdown("**Money gained by each threshold**, compared with the previous 70% setting")
    show(_bars(list(names.values()), list(shown["gain_usd"]), names[tau], [f"+{usd_short(v)}" if v else "$0" for v in shown["gain_usd"]],
               "Block from %{y}: %{text}<extra></extra>", 330), "threshold_benefit")
    low = frame.loc[0.005]
    st.caption(
        f"Gain = fraud value blocked automatically, minus ${COST_CONFIG.false_decline_friction_cost_usd:.0f} for each good payment blocked by mistake. "
        f"Blocking from {names[tau]} saves {usd(now['benefit_usd'])} in this period. "
        f"Going from {names[used]} down to 0.5% would gain {usd_short(low['gain_usd'] - frame.loc[used, 'gain_usd'])} more, "
        f"but would block {low['wrong_blocks']:,.0f} good payments instead of {frame.loc[used, 'wrong_blocks']:,.0f}.".replace("$", "\\$"))


def _threshold_explorer(report: Dict[str, Any]) -> None:
    section("Where should automatic blocking start?",
            "A low threshold stops more fraud without a person, but blocks more good customers. Move it to see both sides.")
    notes = {0.005: "", 0.01: "", **{report["thresholds"][k]: f" ({note})" for k, note in THRESHOLD_NOTES.items()}}
    order = sorted(notes)
    period_names = {"test": "Test period", "oot": "Later period"}
    a, b = st.columns([2.2, 1], vertical_alignment="bottom")
    tau = a.select_slider("Block from this fraud probability", options=order, value=report["thresholds"]["deployed"],
                          format_func=lambda t: _pct(t) + notes[t])
    period = b.segmented_control("Period", list(period_names), default="test", required=True, format_func=period_names.get)
    data = report["periods"][period]
    frame = benefit_by_threshold(report, period)
    frame["frauds_left"] = data["frauds"] - frame["frauds_blocked"]
    frame["fraud_usd_left"] = data["fraud_usd"] - frame["blocked_usd"]
    now, used = frame.loc[tau], frame.loc[report["thresholds"]["deployed"]]
    stat_row([
        (f"{now['frauds_blocked']:,.0f} of {data['frauds']:,}", "frauds blocked with no analyst",
         "Current setting" if tau == report["thresholds"]["deployed"] else f"{used['frauds_left'] - now['frauds_left']:+,.0f} against the current setting"),
        (usd_short(now["fraud_usd_left"]), "of fraud left for analysts to find", "One analyst mistake here is costly"),
        (f"{now['wrong_blocks']:,.0f}", "good payments blocked by mistake", f"{now['wrong_blocks'] / (data['payments'] - data['frauds']):.3%} of good payments"),
    ])
    left, right = st.columns(2, gap="large")
    names = [_pct(t) for t in order]
    for box, title, field, fmt in [
        (left, "Fraud value left for analysts", "fraud_usd_left", usd_short),
        (right, "Good payments blocked by mistake", "wrong_blocks", lambda v: f"{v:,.0f}"),
    ]:
        with box:
            values = [frame.loc[t, field] for t in order]
            st.markdown(f"**{title}**, by block threshold")
            show(_bars(names, values, _pct(tau), [fmt(v) for v in values], "Block from %{y}: %{text}<extra></extra>", 290),
                 f"threshold_{field}")
    _benefit(report, period, tau)


def render(health: Dict[str, Any]) -> None:
    header("Model performance", "Results on a period the model never saw in training: how well it ranks fraud, what it looks at, "
           "and what its thresholds cost.", health)
    info = load_models_info()
    bench = pd.DataFrame(info["benchmark_summary"]).sort_values("test_auc_pr", ascending=False)
    champion = bench[bench["model_key"] == health["champion_model"]].iloc[0]
    stat_row([
        (f"{champion['test_auc_pr']:.3f}", "average precision (AUC-PR)", "1.0 is perfect; random guessing scores 0.0007"),
        (f"{champion['fraud_catch_rate_combined']:.0%}", "of fraud blocked or reviewed", "Test period"),
        (f"{champion['review_rate']:.2%}", "of payments go to an analyst", "The limit we set is 5%"),
        (f"{fmt_thr(champion['tau_review'])} / {fmt_thr(champion['tau_block'])}", "review / block thresholds", "Chosen on validation data"),
    ])

    left, right = st.columns(2, gap="large")
    with left:
        section("The models, side by side", "Average precision on the test period. The deployed blend is in blue.")
        show(_bars(list(bench["model_label"]), list(bench["test_auc_pr"]), champion["model_label"],
                   [f"{v:.3f}" for v in bench["test_auc_pr"]], "%{y}<br>Average precision %{x:.4f}<extra></extra>", 350), "ap")
        st.caption("LightGBM scores almost the same. The blend was chosen on validation cost, and the neural network adds little.")
    shap = _read("reports/blend_shap_v3.json")
    if shap:
        with right:
            section("What the model looks at", "Average push on the score for each group of signals.")
            kinds = {"fraud": "Fraud", "legitimate, random": "Good payments", "legitimate sent to review": "Good, but reviewed"}
            kind = st.segmented_control("Payments", [k for k in shap["samples"] if k in kinds], default="fraud", required=True,
                                        label_visibility="collapsed", format_func=kinds.get)
            top = sorted(shap["samples"][kind]["mean_abs"].items(), key=lambda kv: -kv[1])[:9]
            show(_bars([GROUP_NAMES.get(k, k) for k, _ in top], [v for _, v in top], None, [f"{v:.1f}" for _, v in top],
                       "%{y}: %{x:.2f} log-odds on average<extra></extra>", 310), "shap")
            st.caption("Shapley values of the deployed blend, in log-odds. They explain the score, not the cause of fraud.")

    exchange = _read("reports/threshold_exchange_v3.json")
    if exchange:
        _threshold_explorer(exchange)

    with st.expander("All models in a table"):
        st.dataframe(
            bench[["model_label", "test_auc_pr", "recall_at_fpr_1pct", "review_rate", "fraud_catch_rate_combined",
                   "total_cost_usd", "cpu_latency_ms_per_tx", "artifact_mb"]].rename(columns={
                "model_label": "Model", "test_auc_pr": "AUC-PR", "recall_at_fpr_1pct": "Recall @ 1% FPR",
                "review_rate": "Review rate", "fraud_catch_rate_combined": "Fraud caught", "total_cost_usd": "Cost ($)",
                "cpu_latency_ms_per_tx": "Latency (ms)", "artifact_mb": "Size (MB)"}),
            hide_index=True, width="stretch",
            column_config={
                "AUC-PR": st.column_config.NumberColumn(format="%.4f"),
                "Review rate": st.column_config.NumberColumn(format="percent"),
                "Fraud caught": st.column_config.NumberColumn(format="percent"),
                "Recall @ 1% FPR": st.column_config.NumberColumn(format="percent"),
                "Cost ($)": st.column_config.NumberColumn(format="dollar"),
            },
        )
        st.caption(
            f"Cost: missed fraud = amount + \\$25, review = \\$4, wrong block = \\$15, with analysts who make no mistakes. "
            f"The deployed blend uses its final {fmt_thr(champion['tau_block'])} block threshold. The other models keep their own "
            f"thresholds from training, so compare costs with care. Doing nothing would cost "
            f"{usd(info['serving_test']['policy']['do_nothing_loss_usd'])}.".replace(" $", " \\$"))
