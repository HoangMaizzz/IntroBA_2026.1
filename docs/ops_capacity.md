# Analyst capacity and queue priorities

How many analysts should staff each hour, and which eligible transactions should they review to prevent the most fraud loss? The champion score is an input to that decision. The primary KPI is net USD saved per analyst-hour. Compare it with net savings, frauds caught, ranking AP, and value recall before changing staffing or priority.

```mermaid
flowchart LR
    A["Champion score"] --> B{"Score against thresholds"}
    B -->|"Below review threshold"| C["Auto-approve"]
    B -->|"At or above block threshold"| D["Auto-block"]
    B -->|"Between thresholds"| E["Persistent review queue"]
    E -->|"Cases within SLA"| F["Analyst reviews in priority order"]
    E -->|"Cases exceed SLA"| G["Step-up OTP (fallback)"]
```

## Inputs and business assumptions

The v2 champion contract in `reports/modeling_summary.json` specifies the thresholds. The simulation joins the saved calibrated scores in `artifacts/preds/champion_calibrated.npz` to the step, amount and fraud label in the same feature Parquet order that the model used. It stops before writing results if the split lengths or the test AP rounding to three decimals disagree with the contract. When the original targets archive is present, matching vectors provide an additional check on order.

The rows below are team assumptions from `OpsConfig` in `src/config.py`.

| Parameter | Default | Why it matters | Sensitivity values |
| --- | ---: | --- | --- |
| Cases per analyst-hour | 10 | Determines the hourly queue service capacity | 6, 10, 15 |
| Staffing cost | 25 USD per analyst-hour | Hourly cost includes idle scheduled time | fixed |
| Analyst probability of catching a fraud in review | 0.9 | Represents errors in manual review | 0.8, 0.9, 1.0 |
| Review SLA | 4 hours | A queued case goes to fallback once its wait exceeds this duration | 2, 4, 8 |
| OTP probability of stopping a fraud | 0.7 | Represents how many frauds are stopped by fallback | 0.5, 0.7, 0.9 |
| Friction of OTP for a legitimate customer | 1 USD per challenge | Charges for customer friction | fixed |

Each PaySim step is one hour. Reaching the block threshold takes precedence over review. In an hour, arrivals enter the queue, cases past their SLA leave for fallback, and analysts draw at most their staffed capacity. Ties follow arrival order. The four priorities are FIFO, calibrated probability, expected loss `p × (amount + chargeback fee)`, and expected net value `p × (amount + chargeback fee) × analyst catch rate − manual review cost`. Catch rate and review cost are constant across cases here, so expected net value and expected loss yield the same ordering at a positive catch rate.

A pending case earns no savings at the split cutoff. The wait-time p95 covers cases that were reviewed or expired, with pending cases shown separately. The review rate is the share of transactions entering the queue, and the reviewed rate is the share an analyst processed. Separate splits begin with an empty queue.

## Baseline, outcomes and staffing

The baseline approves every payment below the auto-block threshold and uses no staffing or OTP. The policy adds analyst and OTP routing. The cost calculation includes fraud loss (amount plus the chargeback fee), review cost, false-decline friction, legitimate OTP friction, and staffed analyst-hours. Net savings is baseline cost less policy cost. Fraud value stopped and value recall count fraudulent principal. Net savings also accounts for chargeback fees and operating costs.

For each priority, sweep staffed headcount from zero to enough to review the busiest candidate hour immediately. Take the largest measured headcount where marginal **net** savings over the previous measured point exceed the analyst-hour cost. This threshold is conservative because net savings already includes payroll. Compare each candidate priority at its chosen headcount using validation net savings. Freeze priority and headcount for test and OOT. Test tables compare the four priorities at the same val-selected headcount. At zero analyst-hours, the ratio per analyst-hour is undefined and is emitted as JSON null.

## Evidence and reproduction

From the repository root, generate the corresponding v2 features and run:

```bash
python -m src.ops.run_capacity --data-version v2
python -m src.business.kpi_tree
```

The capacity command generates `reports/ops_capacity_v2.json`, `artifacts/ops_policy.json`, and the three capacity and queue figures under `reports/figures/`. Use the report's test rows for the case count and USD comparison, the validation curve for marginal benefit above the recommended staffing, and its timeline for backlog and SLA breaches.

**Actual v2 queue results: CHƯA CHẠY.** The queue test suite uses synthetic input. Staff recommendations, differences in USD saved and case count, and wait times require the aligned v2 feature Parquets and calibrated champion scores.

## Limitations

Review speed, staffing cost, catch rates, and OTP effects are team assumptions. PaySim gives an hour index without a within-hour timestamp, so simultaneous arrivals are approximated. The observed fraud labels do not respond to decisions. The simulation cannot model customer or attacker behavior after a policy change. PaySim amounts stand in for USD in the model. Treat savings as estimates in the PaySim simulation with the team's operational assumptions.
