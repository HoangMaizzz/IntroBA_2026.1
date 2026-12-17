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

The matched inputs contain 992,823 validation rows, 1,001,386 test rows, and 575,590 OOT rows. Recomputed test AP was 0.904700, which agrees with the published champion contract (reports/ops_capacity_v2.json, reports/modeling_summary.json).

- Validation selected expected-loss priority at **8 analysts** with a **4-hour SLA** and step-up OTP. The ninth analyst would reduce marginal net savings by **2,745.89 USD per staffed hour** in the same validation simulation. The rule compares that marginal benefit against the team assumption of 25 USD per analyst-hour (reports/ops_capacity_v2.json, artifacts/ops_policy.json).
- On test at the selected staffing, expected-loss priority stopped **658** frauds and saved an estimated **33,246,029.74 USD net**, or **69,262.56 USD per analyst-hour**. Ranking by probability stopped **660** frauds and saved **33,172,187.08 USD net**. Expected-loss priority therefore stopped two fewer cases while increasing estimated net savings by **73,842.66 USD**. The two queues use the same champion scores, so score AP is **0.904700** in both (reports/ops_capacity_v2.json).
- The SLA breach rate was **69.22%** on test and **28.58%** on OOT, with a **5-hour** p95 across completed cases in both splits. The staffing recommendation optimizes marginal savings and leaves a substantial queue risk. A pilot should treat wait time and OTP volume as constraints when assessing staffing (reports/ops_capacity_v2.json).
- Lowering the assumed OTP stopping rate from **0.7** to **0.5** raised the recommended headcount from **8** to **64** in validation. This sensitivity makes the OTP rate important to measure before operational use (reports/ops_capacity_v2.json).

## Limitations

Review speed, staffing cost, catch rates, and OTP effects are team assumptions. PaySim gives an hour index without a within-hour timestamp, so simultaneous arrivals are approximated. The observed fraud labels do not respond to decisions. The simulation cannot model customer or attacker behavior after a policy change. PaySim amounts stand in for USD in the model. Treat savings as estimates in the PaySim simulation with the team's operational assumptions.
