# Coverage of the project brief

This page checks each task in the [brief](project_brief.md) against the repository. Modules 1 to 7 are covered on the content, model and architecture side. What is left is listed at the end.

## Data sources

| Requirement | Status | Evidence |
| --- | --- | --- |
| Kaggle dataset as the base | Done | 6,362,620 PaySim payments, checksums in `reports/data_manifest.json` |
| Synthetic context generated in Python | Done | 19 columns from `src/data/generate_synthetic.py` |
| Realism justified and documented | Done | [Design document](synthetic_data_design.md), every parameter in `reports/synthetic_parameters.csv`, leakage check in `reports/leakage_multivariate.json` |
| Data dictionary: name, type, unit, range, logic | Done | [Markdown](data_dictionary.md) and [Excel](data_dictionary.xlsx). The text reads its rates from the generator, and a test keeps it up to date. |

## Modules

| Module | Task in the brief | Evidence |
| --- | --- | --- |
| 1 | Business problem and KPIs | [KPI tree](business/kpi_tree.md), [CRISP-DM](business/crisp_dm.md), [types of analytics](business/analytics_types.md) |
| 1 | Synthetic data, data dictionary | See above |
| 2 | Distributions, outliers, correlations | [EDA report](eda_report.md) sections 2, 4 and 7 |
| 2 | Class imbalance, fraud rate by type, channel and time | EDA report sections 3, 5 and 8 |
| 2 | Fraud patterns: amount, geographic mismatch | EDA report section 5, `reports/figures/eda_04_*` and `eda_05_*`, [RFM](rfm_analysis.md), hypothesis tests in `reports/eda_tests.json` |
| 3 | Missing values, duplicates, inconsistent categories | [Cleaning report](cleaning_report.md) section 2 |
| 3 | Outliers and invalid values | Cleaning report section 3, [quality scorecard](data_quality_report.md) |
| 3 | Decisions with before and after | Cleaning report section 2, `reports/audit_log.csv` |
| 4 | Velocity, address mismatch, new device, time since last purchase | [Feature report](feature_engineering_report.md) section 2 |
| 4 | Encoding and scaling | Feature report section 3 |
| 4 | Class imbalance: SMOTE, undersampling, class weights | Feature report section 4, focal loss in `src/models/train_dl.py` |
| 4 | Feature selection | Feature report section 5, [leakage checklist](feature_leakage_checklist.md), feature groups in [modeling report](modeling_report.md) section 7 |
| 5 | Logistic Regression, Random Forest, XGBoost, LightGBM | Modeling report section 2, plus a decision tree, a neural network and a blend |
| 5 | AUC-PR, precision, recall, F1, cost | Modeling report sections 2 and 3 |
| 5 | Threshold that balances loss and friction | Modeling report section 3, `artifacts/champion.json` |
| 6 | API that scores in real time | `app/api/`, `POST /predict` |
| 6 | Review-queue demo | `app/ui/streamlit_app.py` |
| 6 | Free cloud deployment | [Live app](https://introba-fraud-detection.streamlit.app) |
| 7 | Drift against training data | [Monitoring report](monitoring_report.md), PSI and Evidently |
| 7 | Precision and recall over time | Monitoring report, results by window |
| 7 | Dashboard and retraining triggers | `reports/monitoring/oot_dashboard.html`, Evidently report, rules with four levels, drill that makes the trigger fire |
| 8 | Risk policy, limitations | [Decision memo](decision_memo.md), [pilot](pilot_ab.md), section "Limits" below |

## Beyond the brief

- **Robust block threshold.** Minimax regret on validation chooses the threshold that stays close to the best cost under 16 combinations of analyst accuracy and false-block cost. It moved from 70% to 2%. This is the main optimisation of the project, and labels and amounts alone support it. Compared with 70% on the 17 days after validation, fraud that depends on an analyst falls by 88%, from USD 205 million to USD 24.6 million. The price is 951 more legitimate payments blocked, 0.06% of the total. See sections 3 and 10 of the [modeling report](modeling_report.md).
- **Cost-sensitive learning and SHAP for the blend.** See sections 8 and 9 of the modeling report. Weighting frauds by amount helped on test and hurt on out-of-time data, so it was not deployed. The report says so.
- **Drill with adaptive fraudsters.** See the monitoring report.
- **Adaptive block threshold.** The same rule can choose the threshold again each day. In a replay over 17 days it leaves USD 11.2 million of fraud to analysts instead of USD 24.6 million, for 806 more wrong blocks. It needs labels within about a day, so the deployed threshold stays fixed. See section 11 of the modeling report.

## Limits

- Amounts and frauds come from a simulator. All savings are simulated.
- Part of the ranking quality comes from our own synthetic history. In a like-for-like test, AP is 0.909 with those columns and 0.840 without them.
- The model depends on amount and balance. When fraudsters halve their payments, automatic blocking falls from 96% to 86%, although 99% are still flagged.
- Analyst accuracy and costs are team assumptions, and so is the one-time code that the queue simulation sends after four hours. Section 3 of the modeling report gives sources for the costs and limits, and shows how thresholds and cost change with each one. The block threshold is 2%, so that the result holds when analysts miss some frauds. About half of the blocks hit legitimate customers (521 on test, 0.05%).

## Still to do

| Item | Why it is open |
| --- | --- |
| Final report (PDF) and slides (PPTX) | Planned after the model content is approved |
| Recorded or live demo | Same |
| Public link to the API alone | The API runs inside the live app. `render.yaml` is ready, but the service has not been created. |
