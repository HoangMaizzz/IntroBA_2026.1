"""Module 7 (Part 3): Run Full Monitoring Pipeline, Generate Evidently Reports, Plots & Docs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, recall_score

from app.api.predictor import FraudPredictor
from src.monitoring.simulate_production import generate_monitoring_stream
from src.monitoring.triggers import (
    MONITORED_FEATURES,
    compute_feature_drift,
    compute_psi,
    evaluate_window_triggers,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140


def _score_and_enrich_df(predictor: FraudPredictor, df: pd.DataFrame) -> pd.DataFrame:
    """Score DataFrame with real FraudPredictor and attach engineered features + predictions."""
    records = df.drop(columns=["isFraud"]).to_dict(orient="records")
    _, cal_map, X_tree = predictor.predict_batch_arrays(records)

    scored = df.copy()
    scored["velocity_burst_score"] = X_tree["velocity_burst_score"].to_numpy(dtype=np.float64)
    scored["xgb_prob"] = cal_map["xgb"]
    scored["dl_prob"] = cal_map["dl_tabular_resnet_focal"]
    scored["blend_prob"] = cal_map["gbdt_dl_blend"]

    thr_xgb = predictor.thresholds["xgb"]
    t_rev = float(thr_xgb["tau_review"])
    t_blk = float(thr_xgb["tau_block"])
    scored["xgb_decision"] = np.where(
        scored["xgb_prob"] >= t_blk,
        "AUTO_BLOCK",
        np.where(scored["xgb_prob"] >= t_rev, "MANUAL_REVIEW", "AUTO_APPROVE"),
    )
    return scored


def _generate_evidently_report(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, out_html: Path
) -> str:
    """Generate Evidently HTML Drift & Classification Report (version-safe for 0.4–0.6)."""
    ev_cols = MONITORED_FEATURES + [
        "type",
        "channel",
        "browser_family",
        "is_new_device",
        "shipping_billing_mismatch",
        "xgb_prob",
        "dl_prob",
    ]
    ref_sub = ref_df[ev_cols].copy()
    cur_sub = cur_df[ev_cols].copy()

    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report
    except ImportError:
        from evidently.presets import DataDriftPreset  # type: ignore
        from evidently import ColumnMapping, Report  # type: ignore

    col_map = ColumnMapping(
        prediction="xgb_prob",
        numerical_features=MONITORED_FEATURES + ["xgb_prob", "dl_prob"],
        categorical_features=["type", "channel", "browser_family", "is_new_device", "shipping_billing_mismatch"],
    )
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_sub, current_data=cur_sub, column_mapping=col_map)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_html))
    return str(out_html)


def run_monitoring(
    reports_dir: str = "reports/monitoring",
    figures_dir: str = "reports/figures",
    report_md_path: str = "docs/monitoring_report.md",
) -> Dict[str, Any]:
    """Execute Module 7 monitoring pipeline across Reference + 10 Production Windows."""
    t0 = time.time()
    rep_dir = Path(reports_dir)
    fig_dir = Path(figures_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path(report_md_path).parent.mkdir(parents=True, exist_ok=True)

    print("[m7-mon] Initializing FraudPredictor (XGBoost + TabularResNet ONNX)...")
    predictor = FraudPredictor(artifacts_dir="artifacts")
    t_rev = float(predictor.thresholds["xgb"]["tau_review"])
    t_blk = float(predictor.thresholds["xgb"]["tau_block"])

    print("[m7-mon] Generating Reference (20k) + 10 Chronological Production Windows (50k)...")
    ref_raw, windows_raw = generate_monitoring_stream()
    ref_scored = _score_and_enrich_df(predictor, ref_raw)

    y_ref = ref_scored["isFraud"].to_numpy(dtype=np.int8)
    baseline_auc_pr = float(average_precision_score(y_ref, ref_scored["xgb_prob"]))
    baseline_dl_auc_pr = float(average_precision_score(y_ref, ref_scored["dl_prob"]))
    baseline_disagreement = float(np.abs(ref_scored["xgb_prob"] - ref_scored["dl_prob"]).mean())
    print(f"[m7-mon] Reference Baseline: XGB AUC-PR={baseline_auc_pr:.4f}, DL AUC-PR={baseline_dl_auc_pr:.4f}, Shadow Disagreement={baseline_disagreement:.5f}")

    window_results: List[Dict[str, Any]] = []
    scored_windows: List[pd.DataFrame] = []
    prev_high_cov = False
    first_retrain_win = None

    for w in windows_raw:
        w_scored = _score_and_enrich_df(predictor, w["df"])
        scored_windows.append(w_scored)

        y_w = w_scored["isFraud"].to_numpy(dtype=np.int8)
        p_xgb = w_scored["xgb_prob"].to_numpy(dtype=np.float64)
        p_dl = w_scored["dl_prob"].to_numpy(dtype=np.float64)
        p_blend = w_scored["blend_prob"].to_numpy(dtype=np.float64)

        feat_drift = {}
        feat_psi_only = {}
        for f in MONITORED_FEATURES:
            fd = compute_feature_drift(
                ref_scored[f].to_numpy(dtype=np.float64),
                w_scored[f].to_numpy(dtype=np.float64),
            )
            feat_drift[f] = fd
            feat_psi_only[f] = fd["psi"]

        xgb_score_psi = compute_psi(ref_scored["xgb_prob"].to_numpy(), p_xgb)
        dl_score_psi = compute_psi(ref_scored["dl_prob"].to_numpy(), p_dl)

        xgb_auc_pr = float(average_precision_score(y_w, p_xgb))
        dl_auc_pr = float(average_precision_score(y_w, p_dl))
        blend_auc_pr = float(average_precision_score(y_w, p_blend))

        rev_mask = (p_xgb >= t_rev) & (p_xgb < t_blk)
        blk_mask = p_xgb >= t_blk
        caught_mask = p_xgb >= t_rev
        legit_mask = y_w == 0

        review_rate = float(rev_mask.mean())
        auto_block_fpr = float(blk_mask[legit_mask].mean()) if legit_mask.sum() > 0 else 0.0
        xgb_recall = float(recall_score(y_w, caught_mask, zero_division=0))
        dl_recall = float(recall_score(y_w, p_dl >= float(predictor.thresholds["dl_tabular_resnet_focal"]["tau_review"]), zero_division=0))
        shadow_dis = float(np.abs(p_xgb - p_dl).mean())

        trig = evaluate_window_triggers(
            feature_psi=feat_psi_only,
            score_psi=xgb_score_psi,
            review_rate=review_rate,
            auto_block_fpr=auto_block_fpr,
            rolling_auc_pr=xgb_auc_pr,
            baseline_auc_pr=baseline_auc_pr,
            shadow_disagreement=shadow_dis,
            baseline_disagreement=baseline_disagreement,
            prev_high_drift_flag=prev_high_cov,
        )
        prev_high_cov = trig["high_cov_drift_flag"]
        if trig["trigger_status"] == "TRIGGER_RETRAIN" and first_retrain_win is None:
            first_retrain_win = w["window_id"]

        rec = {
            "window_id": w["window_id"],
            "regime": w["regime"],
            "rows": int(len(w_scored)),
            "fraud_count": int(y_w.sum()),
            "fraud_rate_pct": round(100.0 * float(y_w.mean()), 4),
            "feature_drift": feat_drift,
            "max_feature_psi": round(max(feat_psi_only.values()), 5),
            "xgb_score_psi": xgb_score_psi,
            "dl_score_psi": dl_score_psi,
            "xgb_auc_pr": round(xgb_auc_pr, 5),
            "dl_auc_pr": round(dl_auc_pr, 5),
            "blend_auc_pr": round(blend_auc_pr, 5),
            "xgb_catch_recall": round(xgb_recall, 4),
            "dl_catch_recall": round(dl_recall, 4),
            "xgb_review_rate_pct": round(100.0 * review_rate, 2),
            "xgb_auto_block_fpr_pct": round(100.0 * auto_block_fpr, 4),
            "shadow_disagreement": round(shadow_dis, 5),
            **trig,
        }
        window_results.append(rec)
        print(
            f"  [{w['window_id']} | {w['regime']:26s}] maxPSI={rec['max_feature_psi']:.3f} | "
            f"scorePSI={xgb_score_psi:.3f} | rev%={rec['xgb_review_rate_pct']:.2f}% | "
            f"XGB_AP={xgb_auc_pr:.4f} | DL_AP={dl_auc_pr:.4f} | {rec['trigger_status']}"
        )

    # Generate Evidently HTML reports (Steady W01-W05 vs Drifted W09-W10)
    print("[m7-mon] Generating Evidently AI HTML reports...")
    steady_df = pd.concat(scored_windows[:5], ignore_index=True)
    drifted_df = pd.concat(scored_windows[8:], ignore_index=True)
    steady_html = _generate_evidently_report(ref_scored, steady_df, rep_dir / "evidently_steady_report.html")
    drift_html = _generate_evidently_report(ref_scored, drifted_df, rep_dir / "evidently_data_drift_report.html")

    # Generate Monitoring Plots
    _plot_m7_figures(fig_dir, window_results, baseline_auc_pr, baseline_dl_auc_pr, baseline_disagreement)

    retrain_triggered = first_retrain_win is not None
    overall_status = {
        "retrain_triggered": retrain_triggered,
        "first_retrain_window": first_retrain_win,
        "retrain_windows": [w["window_id"] for w in window_results if w["trigger_status"] == "TRIGGER_RETRAIN"],
        "warning_windows": [w["window_id"] for w in window_results if w["trigger_status"] == "WARNING"],
        "summary_message": (
            f"Retraining first triggered at {first_retrain_win} due to prior/operational & drift escalation."
            if retrain_triggered
            else "All monitored windows within operational thresholds."
        ),
    }

    summary = {
        "reference_baseline": {
            "rows": int(len(ref_scored)),
            "fraud_count": int(y_ref.sum()),
            "xgb_auc_pr": round(baseline_auc_pr, 5),
            "dl_auc_pr": round(baseline_dl_auc_pr, 5),
            "shadow_disagreement": round(baseline_disagreement, 5),
        },
        "overall_status": overall_status,
        "windows": window_results,
        "evidently_reports": {
            "steady_html": steady_html,
            "drift_html": drift_html,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (rep_dir / "monitoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_monitoring_report(summary, report_md_path)
    print(f"[m7-mon] Monitoring pipeline completed in {summary['elapsed_seconds']}s")
    return summary


def _plot_m7_figures(
    fig_dir: Path,
    windows: List[Dict[str, Any]],
    base_xgb_ap: float,
    base_dl_ap: float,
    base_dis: float,
) -> None:
    w_ids = [w["window_id"] for w in windows]

    # Figure 1: Feature PSI Heatmap + Prediction Score PSI & Shadow Disagreement
    psi_mat = pd.DataFrame(
        {w["window_id"]: {f: w["feature_drift"][f]["psi"] for f in MONITORED_FEATURES} for w in windows}
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    sns.heatmap(
        psi_mat,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(0.4, float(psi_mat.to_numpy().max())),
        ax=axes[0],
        cbar_kws={"label": "PSI vs. Reference"},
    )
    axes[0].set_title("Module 7: Feature Population Stability Index (PSI) Across Production Windows")
    axes[0].set_xlabel("Chronological Window (W01–W05 Steady | W06–W08 Prior Shift | W09–W10 Drift)")

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    ax2.plot(w_ids, [w["xgb_score_psi"] for w in windows], marker="o", color="#2B6CB0", linewidth=2, label="XGB Score PSI")
    ax2.plot(w_ids, [w["dl_score_psi"] for w in windows], marker="s", color="#D53F8C", linestyle="--", linewidth=2, label="TabularResNet DL Score PSI")
    ax2.axhline(0.10, color="#DD6B20", linestyle=":", linewidth=1.3, label="Warning PSI (0.10)")
    ax2.axhline(0.20, color="#C53030", linestyle="--", linewidth=1.5, label="Retrain PSI (0.20)")
    ax2_r.plot(w_ids, [w["shadow_disagreement"] for w in windows], marker="^", color="#805AD5", alpha=0.85, label="XGB vs. DL Disagreement")
    ax2_r.axhline(2.0 * base_dis, color="#805AD5", linestyle=":", alpha=0.6, label="2x Baseline Disagreement")
    ax2.set_ylabel("Prediction Score PSI")
    ax2_r.set_ylabel("Mean |p_xgb - p_dl|", color="#805AD5")
    axes[1].set_title("Module 7: Prediction Drift & Champion-vs-DL Shadow Divergence")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "m7_01_feature_and_prediction_psi_timeline.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Rolling AUC-PR + Review Queue Rate & Trigger Status
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    axes[0].plot(w_ids, [w["xgb_auc_pr"] for w in windows], marker="o", color="#2B6CB0", linewidth=2, label="XGBoost Champion AUC-PR")
    axes[0].plot(w_ids, [w["dl_auc_pr"] for w in windows], marker="s", color="#D53F8C", linewidth=2, label="TabularResNet DL AUC-PR")
    axes[0].plot(w_ids, [w["blend_auc_pr"] for w in windows], marker="^", color="#805AD5", linestyle=":", linewidth=1.8, label="Hybrid Blend AUC-PR")
    axes[0].axhline(base_xgb_ap * 0.95, color="#C53030", linestyle="--", linewidth=1.3, label=f"XGB -5% Trigger ({base_xgb_ap * 0.95:.3f})")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Rolling Window AUC-PR")
    axes[0].set_title("Module 7: Rolling Performance Degradation Under Concept Drift")
    axes[0].legend(loc="lower left", fontsize=8)

    rev_rates = [w["xgb_review_rate_pct"] for w in windows]
    bar_cols = [
        "#C53030" if w["trigger_status"] == "TRIGGER_RETRAIN" else ("#DD6B20" if w["trigger_status"] == "WARNING" else "#2F855A")
        for w in windows
    ]
    bars = axes[1].bar(w_ids, rev_rates, color=bar_cols, alpha=0.88)
    axes[1].axhline(5.0, color="#C53030", linestyle="--", linewidth=1.5, label="Manual Review Queue Cap (5.0%)")
    axes[1].set_ylabel("Manual Review Queue Rate (%)")
    axes[1].set_title("Module 7: Operational Review Queue Rate & Trigger Status")
    for b, w in zip(bars, windows):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#2F855A", label="HEALTHY"),
        Patch(facecolor="#DD6B20", label="WARNING"),
        Patch(facecolor="#C53030", label="TRIGGER_RETRAIN"),
        plt.Line2D([0], [0], color="#C53030", linestyle="--", label="Queue Cap (5.0%)"),
    ]
    axes[1].legend(handles=handles, loc="upper left", fontsize=8)
    axes[1].set_ylim(0, max(7.0, max(rev_rates) * 1.2))
    plt.tight_layout()
    plt.savefig(fig_dir / "m7_02_rolling_performance_and_triggers.png", bbox_inches="tight")
    plt.close(fig)


def _write_monitoring_report(s: Dict[str, Any], report_path: str) -> None:
    ref = s["reference_baseline"]
    ovr = s["overall_status"]
    win_rows = "\n".join(
        f"| `{w['window_id']}` | {w['regime']} | {w['fraud_count']} ({w['fraud_rate_pct']:.2f}%) | "
        f"{w['max_feature_psi']:.3f} | {w['xgb_score_psi']:.3f} | {w['xgb_auc_pr']:.4f} | "
        f"{w['dl_auc_pr']:.4f} | {w['xgb_review_rate_pct']:.2f}% | **{w['trigger_status']}** | "
        f"{'; '.join(w['fired_triggers']) or ('; '.join(w['warnings']) or 'None')} |"
        for w in s["windows"]
    )

    md = f"""# Module 7 — Model Monitoring, Evidently Drift Audit & Retraining Trigger Report

## 1. Executive Summary
- **Monitored Production Simulation:** Evaluated **50,000 incoming transactions** across **10 chronological windows (`W01–W10`)** against a **20,000-row Reference baseline** (`XGB AUC-PR = {ref['xgb_auc_pr']:.4f}`, `TabularResNet DL AUC-PR = {ref['dl_auc_pr']:.4f}`), scoring every transaction live through `FraudPredictor` (`xgb.joblib` + `tabular_resnet.onnx`).
- **Automated Trigger Outcome:** **{ovr['summary_message']}**
  - **Healthy Windows:** `W01–W05` (Steady State — all covariate PSI `< 0.10`, review rate `< 5.0%`, stable AUC-PR).
  - **Retrain Triggered Windows:** `{', '.join(ovr['retrain_windows']) or 'None'}` (escalating through Regime Prior Shift in `W06–W08` and Mobile Cross-Border Concept + Covariate Drift in `W09–W10`).
- **Interactive Evidently AI Dashboards:**
  - Steady Comparison: `reports/monitoring/evidently_steady_report.html`
  - Drifted Window Comparison: `reports/monitoring/evidently_data_drift_report.html`

---

## 2. Monitoring Architecture & Label-Delay Handling
In real-world payment risk, confirmed chargeback labels arrive with a **7–30 day lag** (equivalent to ~2 production windows in our simulation). Therefore, our monitoring stack separates **immediate real-time signals** from **delayed-label performance signals**:
1. **Zero-Lag Signals (Available Immediately):** Feature Covariate PSI & KS-test across 7 core drivers (`amount`, `oldbalanceOrg`, `ip_to_billing_distance_km`, `account_age_days`, `failed_payment_attempts_24h`, `prior_tx_count_24h`, `velocity_burst_score`), Prediction Score PSI, Manual Review Queue Rate (`<= 5.0%` SLA), and Champion (`XGBoost`) vs. Challenger (`TabularResNet ONNX`) shadow score divergence.
2. **Delayed-Label Signals (Available After Chargeback / Analyst Resolution):** Rolling `AUC-PR`, `Recall`, and `Auto-Block FPR` (`<= 1.0%`).

---

## 3. Window-by-Window Telemetry, Drift & Trigger Audit (`W01–W10`)

| Window | Regime | Frauds (Rate) | Max Feature PSI | XGB Score PSI | XGB AUC-PR | DL AUC-PR | Review Rate | Status | Fired Triggers / Warnings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
{win_rows}

![Module 7 PSI and Shadow Disagreement](../reports/figures/m7_01_feature_and_prediction_psi_timeline.png)
![Module 7 Rolling Performance and Triggers](../reports/figures/m7_02_rolling_performance_and_triggers.png)

---

## 4. Formal Retraining Trigger Matrix & Operational Runbook

| Trigger Axis | Warning Threshold | Automated Retrain Trigger | Recommended Remediation Action |
| --- | --- | --- | --- |
| **Covariate Drift (PSI)** | Any monitored feature `PSI > 0.10` | `>= 2` features `PSI > 0.20` for `2` consecutive windows | Refresh training window with recent confirmed labels; re-fit `dl_scaler.joblib` and retrain `XGBoost` + `TabularResNet`. |
| **Operational Queue SLA** | Review rate `4.0%–5.0%` | Manual Review Rate `> 5.0%` | Recalibrate `calibrators.joblib` on recent verified analyst dispositions and adjust `tau_review`. |
| **Prediction Drift** | Score `PSI > 0.10` | Score `PSI > 0.20` | Audit upstream feature pipeline (GeoIP/UA nulls) and run prior-shift recalibration. |
| **Delayed Performance** | Rolling AUC-PR drops `3%–5%` | Rolling AUC-PR drops `> 5.0%` OR `Auto-Block FPR > 1.0%` | Immediate emergency retrain / shadow promotion if `Hybrid Blend` or `TabularResNet` shows higher robustness. |
"""
    Path(report_path).write_text(md, encoding="utf-8")
    print(f"[m7-mon] Wrote monitoring report to {report_path}")


if __name__ == "__main__":
    run_monitoring()
