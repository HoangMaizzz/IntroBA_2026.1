# The Four Types of Analytics in This Project (Task 8 / B10)

**Owner:** P2 (Data Analyst)

The course separates analytics into four types, each answering a different question. Every type appears in this project. The table shows where each one sits and gives one concrete example.

| Type | Question it answers | Where in the project | Example from this project | Files and figures |
|---|---|---|---|---|
| **Descriptive** | What happened? | EDA stages 1–3: integrity, class imbalance, distributions | 8,213 of 6,362,620 transactions are fraud (0.129%), and all of them are TRANSFER or CASH_OUT. TRANSFER has the highest fraud rate: 4,097 of 532,909 (0.77%). | `docs/eda_report.md` §2–4, `reports/eda_summary.json`, `reports/figures/eda_01_*`, `eda_02_*`, `eda_03_*` |
| **Diagnostic** | Why did it happen? | EDA stages 4–7 (risk lift, interactions, leakage, time), leakage checklist (task 18), ablation (task 11) | The fraud rate rises from 0.077% to 0.649% after step 400. The cause is that legitimate traffic falls by a factor of 8.6, not that there is more fraud: fraud stays at about 11 per hour. | `docs/eda_report.md` §5–8, `reports/figures/eda_04_*` to `eda_08_*`, `docs/feature_engineering_report.md` |
| **Predictive** | What is likely to happen? | Module 5 models: a calibrated probability that a new transaction is fraud | The deployed blend reaches AP 0.940 on the test split with calibrated probabilities, against 0.0007 for random guessing (the fraud rate on test). | `src/models/train_classical.py`, `src/models/train_dl.py`, `docs/modeling_report.md`, `reports/benchmark_replay_v3.json`, `reports/figures/m5_01_*`, `m5_02_*` |
| **Prescriptive** | What should we do? | 3-tier decision policy (approve / review / block), review queue in arrival order, with the expected loss (probability × amount) shown per case, KPI-tree levers, cost decision tree (task 9), optimised block threshold, decision memo (task 22) | Approve if the score is below 0.000245, block if it is 0.02 or above, review otherwise. On test this costs 46,847 USD against 1.16 billion for approving everything, if analysts catch every reviewed fraud, and 611,092 USD if they catch 90%. The block threshold is the main optimisation: moving it from 70% to 2% cuts the fraud that depends on analysts by 88% over 17 days, for 951 more wrong blocks. | `src/models/metrics_and_cost.py` (`optimize_dual_thresholds`), `src/models/cost_sensitivity.py` (`choose_block_threshold`), `artifacts/champion.json`, `app/api/predictor.py`, `app/ui/explain.py`, `docs/business/kpi_tree.md`, `src/models/threshold_exchange.py`, `docs/modeling_report.md` §3, §10 and §11, `reports/figures/m5_13_*` |

## How they build on each other

Descriptive work showed where fraud is concentrated. Diagnostic work explained two traps: post-settlement balances that leak the answer, and the regime shift after step 400. Those findings shaped the predictive model through the feature list and the time split. The prescriptive layer turns the model's probability into a decision whose cost can be read off the KPI tree.

Sources: `reports/eda_summary.json`, `reports/score_source_check.json`, `reports/threshold_exchange_v3.json`, `reports/kpi_tree.json`.
