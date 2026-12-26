# Module 7 — Simulated drift scenarios with XGBoost (v1 parameters)

This is the earlier simulation. The current report on the deployed model and real out-of-time data is [monitoring_report.md](monitoring_report.md).

## 1. Executive Summary
- **Monitored Production Simulation:** Evaluated **50,000 incoming transactions** across **10 chronological windows (`W01–W10`)** against a **20,000-row Reference baseline** (`XGB AUC-PR = 0.9701`, `TabularResNet DL AUC-PR = 0.7829`), scoring every transaction live through `FraudPredictor` (`xgb.joblib` + `tabular_resnet.onnx`).
- **Automated Trigger Outcome:** **Retraining first triggered at W06 due to prior/operational & drift escalation.**
  - **Healthy Windows:** `W01–W05` (Steady State — all covariate PSI `< 0.10`, review rate `< 5.0%`, stable AUC-PR).
  - **Retrain Triggered Windows:** `W06, W07, W08, W09, W10` (escalating through Regime Prior Shift in `W06–W08` and Mobile Cross-Border Concept + Covariate Drift in `W09–W10`).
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
| `W01` | Steady State | 16 (0.32%) | 0.002 | 0.010 | 0.9885 | 0.8364 | 3.62% | **HEALTHY** | None |
| `W02` | Steady State | 22 (0.44%) | 0.004 | 0.008 | 0.9753 | 0.8882 | 3.12% | **HEALTHY** | None |
| `W03` | Steady State | 29 (0.58%) | 0.004 | 0.014 | 0.9773 | 0.8267 | 3.44% | **HEALTHY** | None |
| `W04` | Steady State | 20 (0.40%) | 0.003 | 0.014 | 0.9723 | 0.8928 | 3.42% | **HEALTHY** | None |
| `W05` | Steady State | 19 (0.38%) | 0.004 | 0.022 | 0.9974 | 0.8671 | 3.06% | **HEALTHY** | None |
| `W06` | Regime Shift (Prior Shift) | 273 (5.46%) | 0.263 | 0.121 | 0.9917 | 0.9023 | 6.82% | **TRIGGER_RETRAIN** | Manual Review Capacity Breach (Review Rate=6.82% > 5.00%) |
| `W07` | Regime Shift (Prior Shift) | 237 (4.74%) | 0.291 | 0.107 | 0.9851 | 0.8963 | 7.32% | **TRIGGER_RETRAIN** | Manual Review Capacity Breach (Review Rate=7.32% > 5.00%) |
| `W08` | Regime Shift (Prior Shift) | 254 (5.08%) | 0.302 | 0.116 | 0.9920 | 0.8921 | 7.68% | **TRIGGER_RETRAIN** | Manual Review Capacity Breach (Review Rate=7.68% > 5.00%) |
| `W09` | Covariate + Concept Drift | 83 (1.66%) | 0.718 | 0.128 | 0.1165 | 0.0362 | 11.70% | **TRIGGER_RETRAIN** | Manual Review Capacity Breach (Review Rate=11.70% > 5.00%); Rolling AUC-PR Degradation (AUC-PR=0.1165, -88.0% vs baseline 0.9701) |
| `W10` | Covariate + Concept Drift | 89 (1.78%) | 0.678 | 0.178 | 0.1352 | 0.0509 | 13.32% | **TRIGGER_RETRAIN** | Covariate Drift (>=2 features PSI>0.20 for 2 consecutive windows: amount, ip_to_billing_distance_km, prior_tx_count_24h); Manual Review Capacity Breach (Review Rate=13.32% > 5.00%); Rolling AUC-PR Degradation (AUC-PR=0.1352, -86.1% vs baseline 0.9701) |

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
