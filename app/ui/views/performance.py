"""How good the model is, what it looks at and what the block threshold trades off."""

from __future__ import annotations

import json
from math import log10
from pathlib import Path
from statistics import mean
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.client import load_models_info
from app.ui.explain import fmt_thr, usd, usd_short
from app.ui.theme import BLUE, GREY, INK, section, show, stat_row, style_figure
from app.ui.views.shell import header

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
    return f"{100 * tau:.3g}%"


def _cost_lines(frame: pd.DataFrame, lines: Dict[str, tuple], marks: Dict[str, float], y_title: str) -> go.Figure:
    """Costs against the block threshold, both on a log scale. `marks` are thresholds shown as labelled points."""
    fig = go.Figure()
    for column, (name, color, width) in lines.items():
        fig.add_scatter(x=frame.index, y=frame[column].clip(lower=1), name=name, mode="lines+markers", marker=dict(size=5),
                        line=dict(color=color, width=width), customdata=[usd(v) for v in frame[column]], hovertemplate="%{customdata}")
    main = next(iter(lines))
    for label, tau in marks.items():
        value = frame.loc[tau, main]
        fig.add_scatter(x=[tau], y=[value], mode="markers", marker=dict(size=13, color=BLUE if label == "In use" else INK),
                        showlegend=False, hoverinfo="skip")
        fig.add_annotation(x=log10(tau), y=log10(value), text=f"<b>{label} {_pct(tau)}</b><br>{usd_short(value)}", showarrow=False,
                           yshift=30 if label == "In use" or abs(log10(tau / marks["In use"])) > 0.6 else 66, font=dict(color=INK, size=13))
    fig = style_figure(fig, 360, hovermode="x unified", showlegend=len(lines) > 1)
    fig.update_layout(hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)))
    fig.update_xaxes(type="log", title_text="Block from this fraud probability", showgrid=False, tickvals=[0.001, 0.005, 0.02, 0.1, 0.7],
                     ticktext=["0.1%", "0.5%", "2%", "10%", "70%"], hoverformat=".2%")
    fig.update_yaxes(type="log", title_text=y_title, tickvals=[1e3, 1e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7],
                     ticktext=["$1K", "$10K", "$100K", "$300K", "$1M", "$3M", "$10M", "$30M"])
    return fig


def _threshold_explorer(report: Dict[str, Any]) -> None:
    costs, used = report["costs"], report["thresholds"]["deployed"]
    section("Where should automatic blocking start?",
            "Block too late and more fraud depends on analysts. Block too early and more good customers are stopped. "
            "Both cost money, so the best threshold lies in between.")
    period_names = {"val": "Validation, used to choose", "test": "Test period", "oot": "Later period"}
    notes = {report["thresholds"][k]: v for k, v in THRESHOLD_NOTES.items()}
    a, b = st.columns([1, 1.25], vertical_alignment="bottom", gap="large")
    tau = a.select_slider("Block from this fraud probability", options=[r["threshold"] for r in costs["periods"]["val"]], value=used,
                          format_func=lambda t: f"{_pct(t)} ({notes[t]})" if t in notes else _pct(t))
    period = b.segmented_control("Period", list(period_names), default="val", required=True, format_func=period_names.get, width="stretch")
    a, b = st.columns([1, 1.25], gap="large")
    catch_all, block_all = costs["analyst_catch_rates"], costs["false_block_costs"]
    catch = a.segmented_control("Share of reviewed fraud that analysts catch", [0, *catch_all], default=0, width="stretch", required=True,
                                format_func=lambda c: f"{c:.0%}" if c else "Average")
    friction = b.segmented_control("Cost of blocking a good customer", [0, *block_all], default=0, width="stretch", required=True,
                                   format_func=lambda k: f"${k:.0f}" if k else "Average")

    frame = pd.DataFrame(costs["periods"][period]).set_index("threshold")
    frame["missed"] = frame["approved_fraud_usd"] + (1 - (catch or mean(catch_all))) * frame["reviewed_fraud_usd"]
    frame["wrong"] = (friction or mean(block_all)) * frame["wrong_blocks"]
    frame["total"] = frame["missed"] + frame["wrong"] + frame["review_usd"]
    now, base, best = frame.loc[tau], frame.loc[used], frame["total"].idxmin()
    gap = now["total"] - base["total"]
    stat_row([
        (usd(now["total"]), f"total cost when blocking from {_pct(tau)}",
         "The setting in use" if tau == used else f"{usd(abs(gap))} {'more' if gap > 0 else 'less'} than the {_pct(used)} in use"),
        (usd(now["missed"]), "of fraud gets through", f"{now['frauds_blocked']:,.0f} of {report['periods'][period]['frauds']:,} frauds blocked with no analyst"),
        (usd(now["wrong"]), "lost on wrong blocks", f"{now['wrong_blocks']:,.0f} good payments blocked"),
        (usd(now["review_usd"]), "paid for reviews", f"{now['reviews']:,.0f} payments checked"),
    ])

    left, right = st.columns(2, gap="large")
    marks = {"In use": used} if tau == used else {"In use": used, "Selected": tau}
    with left:
        st.markdown("**Cost of each threshold**")
        show(_cost_lines(frame, {"total": ("Total cost", BLUE, 3.5), "missed": ("Fraud that gets through", INK, 1.5),
                                 "wrong": ("Wrong blocks", "#f47230", 1.5), "review_usd": ("Reviews", GREY, 1.5)},
                         marks, "Cost (log scale)"), "threshold_cost")
    with right:
        st.markdown("**Most we could lose by a wrong assumption**")
        show(_cost_lines(frame, {"worst_regret_usd": ("Worst extra cost", BLUE, 3.5)}, marks, "Worst extra cost (log scale)"),
             "threshold_regret")
    if period == "val":
        near = frame.loc[used, "average_cost_usd"] - frame["average_cost_usd"].min()
        verdict = (f"Nobody knows the true accuracy of analysts or the true cost of a wrong block, so each threshold is priced under "
                   f"{len(catch_all) * len(block_all)} combinations. On average, blocking from {_pct(used)} costs {usd(frame.loc[used, 'average_cost_usd'])}. "
                   f"The cheapest value shown, {_pct(frame['average_cost_usd'].idxmin())}, is only {usd(near)} cheaper. "
                   f"The first setting, 70%, costs {usd(frame.loc[report['thresholds']['previous_70pct'], 'average_cost_usd'])}. "
                   f"If you fix one combination, another threshold can win: a low one when wrong blocks are cheap, a high one when analysts never miss.")
    else:
        verdict = (f"The threshold was fixed on validation and not changed afterwards. With the assumptions above, the cheapest value shown for this "
                   f"period is {_pct(best)}, at {usd(frame.loc[best, 'total'])} against {usd(base['total'])} for the {_pct(used)} in use.")
    st.caption(f"{verdict} The chart on the right takes, for each threshold, the largest extra cost against the best threshold in the "
               f"same combination.".replace("$", "\\$"))
    table = frame.reset_index()
    st.dataframe(
        pd.DataFrame({
            "Block from": [f"{_pct(t)} ({notes[t]})" if t in notes else _pct(t) for t in table["threshold"]],
            "Total cost": table["total"], "Fraud that gets through": table["missed"], "Wrong blocks": table["wrong"],
            "Reviews": table["review_usd"], "Worst extra cost": table["worst_regret_usd"],
            "Frauds blocked": table["frauds_blocked"], "Good payments blocked": table["wrong_blocks"],
        }).style.apply(lambda row: ["background-color: #dcebfb; font-weight: 650" if table["threshold"][row.name] == used else ""] * len(row), axis=1)
        .format({c: "${:,.0f}" for c in ["Total cost", "Fraud that gets through", "Wrong blocks", "Reviews", "Worst extra cost"]}
                | {c: "{:,.0f}" for c in ["Frauds blocked", "Good payments blocked"]}),
        hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3,
    )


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
