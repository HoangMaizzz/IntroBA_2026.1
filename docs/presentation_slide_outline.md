# Module 8 — Executive Presentation Slide Deck Outline (12 Slides · 12–15 Minutes)

> **Older draft.** Written for data v2 and not updated for v3. The current report is in [report/final](../report/final/main.tex). Take numbers from the [modeling report](./modeling_report.md) and the other files in `docs/` when the final report is written.

> **Purpose:** Blueprint to build the final PPTX/Google Slides deck without clutter. Every slide is structured as **Title → Core Takeaway → On-Slide Content → Visual/Chart → Speaker Notes**. Live demo walkthrough is intentionally omitted per current scope.

---

## Slide 1 — Title Slide (30 sec)
- **Title:** Real-Time Payment Fraud Detection for an E-Commerce Platform
- **Subtitle:** From Causal Feature Engineering & Hybrid ML/Deep Learning to Cost-Optimal Decisioning & Drift Monitoring
- **On-Slide Metadata:** Business Analytics Capstone · Team Members & Roles · Date
- **Visual:** Clean cover layout with system icon / pipeline badge (`Modules 1–8 End-to-End`).
- **Speaker Notes:** Briefly introduce the scenario: we operate as the Payment Risk & Trust analytics team balancing fraud loss vs. checkout conversion in real time.

---

## Slide 2 — Business Problem & Asymmetric Risk Economics (1 min)
- **Core Takeaway:** Fraud is tiny by transaction count (`0.129%`), massive by dollar exposure (`$12.06B`), and asymmetric in error costs—making accuracy the wrong metric.
- **On-Slide Content:**
  - **6,362,620** transactions across 30 days (`step 1..743`); **8,213 frauds** (`1 : 773.7` imbalance).
  - Frauds average **\$1.47M** (median **\$441k**) $\rightarrow$ **1.05%** of total \$1.14T volume.
  - **Asymmetric Cost Matrix:** Missed Fraud = `amount + $25` chargeback fee | Manual Review = `\$4/tx` | False Decline = `\$15/tx` | Queue Capacity Cap $\le$ **5.0%** of traffic.
- **Visual:** Callout KPI cards + left panel of [eda_02_imbalance_and_type_exposure.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/eda_02_imbalance_and_type_exposure.png).
- **Speaker Notes:** Emphasize why an "approve-all" baseline scores 99.87% accuracy while losing \$1.16B in our test window alone, and why we optimize AUC-PR and Net Financial Loss Avoided.

---

## Slide 3 — Data Architecture & Anti-Leakage Synthetic Design (1 min)
- **Core Takeaway:** We fused PaySim ledger events with 15 realistic contextual/behavioral fields while enforcing strict pre-authorization and non-leakage guardrails.
- **On-Slide Content:**
  - **26 Columns Total:** 11 base PaySim + 15 synthetic fields (`account_age_days`, hashed `device_id`, GeoIP distance, `shipping_billing_mismatch`, 24h failed attempts/velocity).
  - **Anti-Leakage Audit:** All 15 synthetic signals capped strictly below `0.85` single-feature ROC-AUC; blended across 3 realistic typologies (40% New-Account, 40% ATO, 20% Velocity).
  - **Controlled Real-World Noise Cleaned (Module 3):** Zero rows dropped; recovered 241,795 missing/sentinel cells with explicit flags; **kept all 16 `amount == 0` frauds**.
- **Visual:** Architecture diagram (Pre-Auth Available vs. Post-Settlement Excluded: `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`) + [m3_cleaning_before_after.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m3_cleaning_before_after.png).
- **Speaker Notes:** Highlight the Module 2 discovery that 100% of `amount == 0` rows are frauds and `isFlaggedFraud` catches only 16/8,213 cases (`0.19%` recall).

---

## Slide 4 — Key Exploratory Insights: Why Simple Rules Fail (1.25 min)
- **Core Takeaway:** Fraud concentrates in `TRANSFER`/`CASH_OUT` and explodes nonlinearly when risk signals combine (`122x` lift), while balance risk is non-monotonic.
- **On-Slide Content:**
  - **100% of Fraud** occurs in `TRANSFER` (`0.7688%`) and `CASH_OUT` (`0.1840%`); `PAYMENT`, `CASH_IN`, `DEBIT` = `0` fraud.
  - **Non-Monotonic `oldbalanceOrg`:** Peaks at `p95–p99` (`1.71x`), drops below baseline above `p99` (`0.93x`).
  - **2D Interaction Lift:**
    - `failed_attempts >= 4` + `amount > $500k` $\rightarrow$ **122.12x** lift
    - Foreign IP + new account (`0–7d`) $\rightarrow$ **32.98x** lift
    - New device + shipping mismatch $\rightarrow$ **11.69x** lift
  - **Circadian Caution:** `00:00–05:59` has `13.73x` lift mainly because legit shoppers sleep overnight $\rightarrow$ never auto-block on hour alone.
- **Visual:** [eda_05_feature_interactions_heatmap.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/eda_05_feature_interactions_heatmap.png).
- **Speaker Notes:** Connect non-monotonic balance behavior and 2D lift directly to why Logistic Regression underfits and GBDT / Deep Learning are necessary.

---

## Slide 5 — Temporal Integrity & Causal Feature Engineering (1.25 min)
- **Core Takeaway:** Uncovering a 4.8x traffic collapse at `step 401` and stripping PaySim exact-drain shortcuts prevented distorted evaluation and inflated AUC-PR.
- **On-Slide Content:**
  - **Option B Split:** Isolated Regime 1 (`Train 1..280`, `Val 281..340`, `Test In-Regime 341..400`) from Regime 2 (`OOT Drift Stream 401..743`, fraud rate spikes `0.077%` $\rightarrow$ `0.649%`).
  - **42 Causal Pre-Auth Features:** Past-only (`step <= t-1`) velocity anchored on `device_id` (`99.99%` repeat) and `nameDest` (`64.44%` repeat) rather than `nameOrig` (`0.29%` repeat).
  - **Simulator-Shortcut Exclusion:** Dropped 3 exact-drain features (`amount == oldbalanceOrg` on `99.04%` of frauds vs. `0.0008%` legit) to force realistic multi-signal learning.
  - **Imbalance Winner (Val Probe):** SMOTE Hybrid (`RUS 1:40 -> SMOTE 1:10`) boosted Val AUC-PR from `0.464` $\rightarrow$ **`0.9293`**.
- **Visual:** [eda_08_temporal_dynamics_and_splits.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/eda_08_temporal_dynamics_and_splits.png) + side inset of [m4_imbalance_comparison.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m4_imbalance_comparison.png).
- **Speaker Notes:** Emphasize rigor—keeping `amount == oldbalanceOrg` would look impressive on a slide (`0.99999`) but fails completely in real e-commerce where attackers cannot inspect bank balances to the cent.

---

## Slide 6 — Multi-Paradigm Modeling: Classical ML vs. PyTorch `TabularResNet` DL (1.25 min)
- **Core Takeaway:** XGBoost leads single models (`0.92503` AUC-PR), while our custom ONNX-ready `TabularResNet` (`0.88779` AUC-PR, `0.53ms`) proves DL viability and elevates the hybrid blend (`0.93060`).
- **On-Slide Content:**
  - **Test In-Regime (`1.00M` tx, `676` frauds):**
    - Logistic Regression: `0.67709` AUC-PR
    - Random Forest: `0.83375` AUC-PR
    - **PyTorch `TabularResNet` (Focal Loss):** **`0.88779`** AUC-PR (`0.533ms` ONNX; beats Weighted BCE `0.85857`)
    - LightGBM: `0.91812` AUC-PR
    - **XGBoost (Champion):** **`0.92503`** AUC-PR (`98.52%` Recall @ 1% FPR, `0.599 MB`)
    - **Hybrid Blend (80% XGB + 20% DL):** **`0.93060`** AUC-PR
  - **5-Fold OOF Calibration:** Isotonic/Platt calibration cuts raw Brier/ECE errors before financial thresholding.
- **Visual:** [m5_01_pr_curves_and_auc_pr.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m5_01_pr_curves_and_auc_pr.png).
- **Speaker Notes:** Explain *why* Focal Loss beat Weighted BCE on `TabularResNet` (focuses gradients on hard boundary frauds) and why LightGBM was slightly edged out by XGBoost on Validation & OOT robustness.

---

## Slide 7 — Business Impact & 3-Tier Operating Thresholds (1.25 min)
- **Core Takeaway:** Replacing a single binary cutoff with cost-optimized 3-tier routing prevents 100% of test fraud dollars (`$1.160B`) while limiting false auto-blocks to `0.001%`.
- **On-Slide Content:**
  - **XGBoost Champion Policy (`tau_review = 0.0079%`, `tau_block = 85.0%`):**
    - **Auto-Approve (`< 0.0079%`):** `96.64%` (`967,732` orders) $\rightarrow$ zero friction.
    - **Manual Review (`0.0079% – 85%`):** **`3.31%`** (`33,111` orders) $\rightarrow$ safely within 5% analyst SLA (`\$132,444` labor).
    - **Auto-Block (`>= 85%`):** `0.054%` (`543` blocks) $\rightarrow$ catches `78.85%` of frauds immediately; only **10 false declines** (`0.0010%` FPR, `\$150` friction).
  - **Bottom Line:** Cuts total expected loss from **\$1,160,421,851** $\rightarrow$ **\$132,594** (**\$1.160B net savings**; `0` missed frauds across all amount brackets).
- **Visual:** [m5_03_business_cost_and_thresholds.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m5_03_business_cost_and_thresholds.png).
- **Speaker Notes:** Contrast XGBoost (`\$132.6k` total cost) vs. LogReg (`\$1.98M` total cost with 7,320 angry false declines) to show ROI of better ranking + calibration.

---

## Slide 8 — Explainability Consensus: TreeSHAP vs. Integrated Gradients (1 min)
- **Core Takeaway:** TreeSHAP (XGBoost) and Integrated Gradients (`TabularResNet`) agree on core fraud drivers while offering complementary inductive biases for analyst transparency.
- **On-Slide Content:**
  - Stratified 2,000-row Test consensus: `oldbalanceOrg` ranks **#1** in both models, alongside transaction type (`TRANSFER`/`CASH_OUT`) and `amount`.
  - **XGBoost Strengths:** Sharp numeric thresholds on account age, hour of day, and device history.
  - **`TabularResNet` Strengths:** Rich categorical representations (`channel`, `ip_country`, `billing_country`) via dense Entity Embeddings.
  - Live per-transaction TreeSHAP powers plain-English explanations in the Analyst Queue.
- **Visual:** [m5_04_explainability_shap_vs_ig.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m5_04_explainability_shap_vs_ig.png).
- **Speaker Notes:** Mention that explainability is not just academic—regulators and fraud analysts must understand *why* a payment was held before calling a cardholder.

---

## Slide 9 — Recommended Operational Risk-Management Rules (1.25 min)
- **Core Takeaway:** Hybrid policies pairing calibrated ML scores with domain guardrails give analysts clear, fair, actionable playbooks.
- **On-Slide Content (Decision Table):**
  - **Tier 1 — Auto-Approve:** $\hat{p} < 0.0079\%$ on low-risk rails (`PAYMENT`/`CASH_IN`/`DEBIT`) with normal velocity.
  - **Tier 2a — Friction-Light Step-Up OTP (Policy Guardrail):** Late-night transactions (`00h–05h`) on established accounts *without* device/velocity anomalies, or moderate cross-border travel without retries $\rightarrow$ 3DS/OTP instead of auto-block.
  - **Tier 2b — Manual Review Queue (Priority P1–P4 by $\hat{p} \times \text{amount}$, 4h SLA):** $\hat{p} \in [0.0079\%, 85\%)$, OR `new_device + shipping_mismatch` (`11.69x`), OR foreign IP + `<7d` account (`32.98x`).
  - **Tier 3 — Auto-Block:** $\hat{p} \ge 85\%$, OR (`failed_attempts >= 4` + `amount > $500k` [`122.12x` lift] on high-risk rail).
- **Visual:** Clean 4-row Decision Playbook table + escalation flow.
- **Speaker Notes:** Call out specifically why we carve out `is_night_tx` into Step-Up Auth rather than hard-blocking genuine night-time or international customers.

---

## Slide 10 — Deployment Architecture & Analyst Review Console (1 min)
- **Core Takeaway:** Packaged as a portable Docker stack uniting a sub-50ms FastAPI scoring service (XGBoost + ONNX DL) with an analyst-first Streamlit Review Desk.
- **On-Slide Content:**
  - **Container Stack (`docker-compose.yml`):** Lightweight `ecommerce-fraud-app` image serving FastAPI (`:8000`) + Streamlit (`:8501`) + SQLite operational queue (`fraud_ops.db`).
  - **Analyst-First Workflow Design:**
    1. *Review Queue (Default):* Sorted by expected loss, P1–P4 tiers, SLA breach clocks, plain-English SHAP drivers, and 3-model consensus (`Do the models agree?`).
    2. *Feedback Loop:* Reason-coded analyst dispositions (`CONFIRMED_FRAUD` / `FALSE_POSITIVE`) feed ground-truth labels back to Module 7.
    3. *Try a Transaction & Supervisor View:* Checkout simulator and live policy/drift telemetry.
- **Visual:** System architecture diagram (`Checkout API -> FastAPI [XGB + ONNX + SHAP] -> SQLite -> Analyst Desk`) + static screenshot of Review Queue (if desired when preparing final slides).
- **Speaker Notes:** Note that exporting `TabularResNet` to ONNX keeps container footprints small and latency low without needing GPU inference servers.

---

## Slide 11 — Production Drift Monitoring & Retraining Triggers (1.25 min)
- **Core Takeaway:** Monitoring both zero-lag operational signals and delayed performance catches prior shifts early (`W06`) before concept drift destroys detection (`W09–W10`).
- **On-Slide Content:**
  - **Real-World Label-Delay Design:** Chargebacks arrive 7–30 days late; monitor **Zero-Lag Signals** (Feature/Score PSI, Review Rate $>$ 5%, Champion-vs-DL Disagreement) alongside **Delayed Performance** (Rolling AUC-PR, Auto-Block FPR).
  - **10-Window Replay (`W01–W10`, 50,000 tx + Evidently HTML Reports):**
    - `W01–W05` (Steady): `max PSI <= 0.004`, review rate `3.06–3.62%` $\rightarrow$ **HEALTHY**.
    - `W06–W08` (Prior Shift): AUC-PR stays `0.99`, but review rate hits **`6.82–7.68%`** ($>5\%$ SLA) $\rightarrow$ **TRIGGER_RETRAIN** (recalibrate early).
    - `W09–W10` (Mobile/Small-Amount Concept Drift): `max PSI = 0.68–0.72` across 3 features for 2 windows; review `13.32%`; XGB AUC-PR drops **`-86%`** (`0.97 -> 0.14`) $\rightarrow$ **Multi-Axis Retrain Trigger**.
- **Visual:** [m7_01_feature_and_prediction_psi_timeline.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m7_01_feature_and_prediction_psi_timeline.png) + [m7_02_rolling_performance_and_triggers.png](file:///home/phamvanvuhoan/Documents/BA_project/Capstone_project/reports/figures/m7_02_rolling_performance_and_triggers.png).
- **Speaker Notes:** Emphasize the key business lesson: in `W06–W08`, accuracy/AUC-PR looked fine, yet operations breached queue SLA—proving why operational monitoring catches issues weeks before delayed chargeback labels arrive.

---

## Slide 12 — Limitations, Ethical Risks & Future Roadmap (1 min)
- **Core Takeaway:** Recognizing PaySim simulation boundaries, fairness risks, and feedback-loop blind spots informs a pragmatic production roadmap.
- **On-Slide Content:**
  - **Key Limitations:**
    - *PaySim Concentration & Artifacts:* Zero fraud in `PAYMENT`/`CASH_IN`/`DEBIT` creates a merchant-rail blind spot; residual `oldbalanceOrg`/`amount` tree splits benefit from simulator patterns.
    - *Threshold Drift & Static Costs:* Fixed `\$4 / \$15` assumes uniform customer LTV and stationary base rates.
  - **Ethical & Bias Safeguards:** Avoid punitive blocks on cross-border travelers or overnight transactions; audit random `0.5–1.0%` of auto-approved orders to counter selection bias.
  - **Future Roadmap:** Cloud deploy + Redis/Feast online feature store $\rightarrow$ Bipartite Graph Neural Networks (mule-ring detection) $\rightarrow$ Automated Bayesian prior recalibration.
- **Speaker Notes:** Close with clear, honest scientific framing suitable for an executive risk committee—highlighting both achieved impact and concrete next engineering steps.
