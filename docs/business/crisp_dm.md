# CRISP-DM Mapping (Task 6 / B10)

**Owner:** P2 (Data Analyst)

CRISP-DM is the six-phase process from the course. This page shows which part of the project belongs to each phase, where the work lives in the repo, and where the team went back to an earlier phase. Task numbers refer to the fix plan (tasks 1–22).

## 1. Phase map

| CRISP-DM phase | Brief module | Main question | Files in the repo | Output |
|---|---|---|---|---|
| **1. Business Understanding** | Module 1 | What loss are we trying to reduce, and what does each type of error cost? | `docs/business/kpi_tree.md`, `src/business/kpi_tree.py`, cost matrix in `src/config.py` (`BusinessCostConfig`), section D of `docs/data_dictionary.md` | KPI tree (net fraud loss = missed fraud + review cost + false-decline friction); cost matrix (amount + 25 USD, 4 USD, 15 USD); guardrails (review ≤ 5%, auto-block FPR ≤ 1%) |
| **2. Data Understanding** | Module 1 (data generation), Module 2 | What is in PaySim and in the synthetic columns, how imbalanced is it, and which fields are safe to use at decision time? | `src/data/generate_synthetic.py`, `src/data/build_data_dictionary.py`, `docs/data_dictionary.md/.xlsx`, `src/eda/run_eda.py`, `notebooks/01_eda.ipynb`, `docs/eda_report.md`, `reports/eda_summary.json`, `reports/figures/eda_*`, finding log `reports/eda_findings.csv` (task 7), hypothesis tests `reports/eda_tests.json` (task 21), RFM `docs/rfm_analysis.md` | 6,362,620 transactions, 8,213 fraud (0.129%, 1 : 774); fraud only in TRANSFER and CASH_OUT; post-settlement leakage found; regime shift after step 400 |
| **3. Data Preparation** | Modules 3 and 4 | How do we clean the data, split it in time, and build features without leakage? | `src/data/clean.py`, `src/quality/quality_scorecard.py`, `src/quality/audit_log.py`, `docs/data_quality_report.md`, `docs/cleaning_report.md`, `src/features/build_features.py`, `src/features/imbalance_benchmark.py`, `docs/feature_engineering_report.md`, `docs/feature_leakage_checklist.md` (task 18) | Clean splits (train 1–280, val 281–340, test 341–400, OOT 401–743); feature spec in `artifacts/feature_spec.json`; quality scorecard and audit log (task 17) |
| **4. Modeling** | Module 5 | Which classifier ranks fraud best on imbalanced data? | `src/models/train_classical.py`, `src/models/train_dl.py`, `src/models/tabular_resnet.py`, `artifacts/*.joblib`, `artifacts/tabular_resnet.onnx`, `docs/decision_tree_rules.md` (task 9), `src/models/ablation.py` (task 11), `src/models/blend_shap.py`, `src/models/cost_sensitive.py` | 8 candidates (LR, decision tree, RF, XGBoost, LightGBM, 2 Tabular ResNets, blend), calibrated probabilities |
| **5. Evaluation** | Module 5 | Does the model reduce the KPI-tree loss within the guardrails, and on data it has never seen? | `src/models/metrics_and_cost.py`, `src/models/evaluate_and_explain.py`, `reports/benchmark_replay_v3.json`, `reports/score_source_check.json`, `docs/modeling_report.md`, `artifacts/champion.json`, `reports/cost_sensitivity_serving_v3.json` (task 13), `reports/decision_evidence_v3.json` (confusion matrix and gain, task 22), `docs/optimal_routing.md` | Champion and two thresholds (τ_review, τ_block); test cost 41,756 USD against 1.16 billion for approve-all (`reports/kpi_tree.json`); SHAP explanations |
| **6. Deployment** | Modules 6, 7 and 8 | Can the decision be served in real time, monitored, and explained to managers? | `app/api/` (FastAPI), `app/ui/` (Streamlit review queue), `Dockerfile`, `docker-compose.yml`, `src/monitoring/`, `docs/monitoring_report.md`, `reports/monitoring/`, `docs/final_report.tex`, [live demo](https://introba-fraud-detection.streamlit.app), API tests in `tests/`, OOT monitoring in `reports/monitoring/oot_windows.json`, `docs/decision_memo.md`, `docs/pilot_ab.md`. Final PDF and slides (task 3) are still to do | Scoring API with a 3-tier decision, review queue demo, drift monitoring with retraining triggers, final report |

Module 8 (final report and presentation) is listed under Deployment because the course treats handing results over to the business as part of that phase.

## 2. Iterations that actually happened

CRISP-DM is a loop, not a straight line. These are the points where a later phase sent the team back to an earlier one.

| # | Found in | Finding | Went back to | Change made |
|---|---|---|---|---|
| a | Modeling / Evaluation | In 99.04% of frauds, `amount` equals `oldbalanceOrg` (0.0008% of legit). Features built on this alone reach val AUC-PR 0.978 and push tree models to 0.99999. Real fraudsters do not drain balances to the cent, so this is a PaySim artefact. (`docs/feature_engineering_report.md`) | Data Preparation | Removed the 3 features built on it (`is_exact_balance_drain_attempt`, `amount_to_oldbalance_org_ratio`, `is_amount_gt_oldbalance_org`). |
| b | Data Understanding (EDA stage 7) | After step 400, legitimate volume drops from 14,468 to 1,678 transactions per hour while fraud stays at about 11 per hour, so the fraud rate rises from 0.077% to 0.649%. A random 70/15/15 split would put the two regimes in different splits. (`docs/eda_report.md` §8) | Data Preparation | Replaced the 70/15/15 split with a time split inside regime 1 (train / val / test) and kept steps 401–743 as an out-of-time stream for monitoring. |
| c | Evaluation (review of the project) | A model using only the 15 synthetic columns reaches ROC-AUC 0.889, because the generator draws each column from a different distribution for fraud and legit rows. Part of the model's score therefore comes from the team's own assumptions. (The 0.889 comes from the project review in the fix plan.) | Data Understanding / Data Preparation | Task 10: rewrite the generator so that only a small fraud-event step reads `isFraud`, add a multivariate leakage check, and release data v2. Data v2 fixed this, but its signals were so weak and disconnected that they did not help the model at all. See row g. |
| d | Evaluation | The v1 champion was picked by AP, although the stated goal is cost. | Modeling / Evaluation | Task 12: the champion is now the model with the lowest validation cost within the guardrails. That is the blend. |
| e | Deployment (monitoring) | Drift alerts fired in 13 of 15 out-of-time windows, because two features follow total traffic. Raw AP rose while the model got slightly worse. | Evaluation | Drift is corrected for traffic, and AP is compared at equal fraud rates. (`docs/monitoring_report.md`) |
| f | Evaluation | Analysts were the bottleneck: 41% of validation cases waited longer than four hours. | Business Understanding / Modeling | We studied how to share work between OTP and analysts. It stays a proposal, because the gain depends on an assumed OTP rate. (`docs/optimal_routing.md`) |
| g | Modeling (feature groups) | In data v2 every row had its own random context. A customer had no real history, so adding the synthetic columns lowered AP from 0.845 to 0.824. | Data Understanding / Data Preparation | Data v3: 472,067 persistent customers with devices, spending habits and 4,138 attacks that span linked payments. The label is read only when attacks are placed. In the same test, the synthetic columns now raise AP from 0.840 to 0.909. (`docs/synthetic_data_design.md`, `docs/modeling_report.md` section 7) |
| h | Modeling | Early stopping used validation, which is also used for calibration and thresholds. | Modeling | Models are tuned on steps 241 to 280, inside train, and then refitted on all of train. Validation is only used for calibration, the blend weight and thresholds. |
| i | Evaluation | The block threshold of 70% assumed analysts who never miss a fraud. At a 90% catch rate it cost USD 4.0 million on test. | Business Understanding / Evaluation | The cost assumptions are now tested one by one, and the block threshold is 2%, chosen by minimax regret on validation. A check with labels and amounts only supports it. (`docs/modeling_report.md` sections 3 and 11) |

## 3. Evaluation gate before deployment

A model can only move to Deployment if all of these hold on the **validation** split. The test split is used once, after the choice is made.

| Condition | Why | Deployed blend (v3) |
|---|---|---|
| Review rate ≤ 5% | Analyst capacity | 1.09% on val, 0.97% on test: passes |
| Auto-block FPR ≤ 1% | Customer friction guardrail | 0.0602% on val: passes |
| Total cost below the approve-all baseline | The model must reduce the KPI-tree loss | 68,968 USD against 830 million on val: passes |
| Total cost below the legacy rule `isFlaggedFraud` | The model must beat the rule already in place | Used alone on test, the rule blocks 1 of 676 frauds and costs 1,155,529,633 USD, against 46,847 for the blend: passes (`reports/eda_findings_facts.json`, finding F06) |
| Review rate still ≤ 5% on the out-of-time stream | Capacity must hold when the fraud rate rises | 1.17%: passes |
| Shadow mode before any real blocking | Checks behaviour on live traffic without affecting customers | Not done. Part of the pilot design (task 22). |

Sources: `reports/score_source_check.json`, `reports/kpi_tree.json`, `reports/eda_summary.json`.
