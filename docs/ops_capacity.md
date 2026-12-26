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

The release replay uses 992,823 validation, 1,001,386 test and 575,590 OOT rows. Test AP was 0.8667 for the deployed scoring path. The previous archive remains available for historical benchmarking.

- A maximizes expected net savings. Validation selects expected-loss priority and 28 analysts. The validation SLA breach rate is 41.21% and P95 wait is five hours.
- B maximizes expected net savings while requiring validation P95 wait at or below four hours, no terminal backlog and at most 10% SLA breaches. Validation selects FIFO and 50 analysts with 0% breaches and P95 wait of three hours.
- Incremental savings subtract the zero-analyst OTP policy. Validation incremental savings per staffed hour are USD 7,058 for A and USD 3,939 for B. Estimated validation cost of meeting the SLA is USD 39,288.
- The simulation preserves end-of-period backlog. Compare unresolved reviews alongside observed breaches. Catch rates and costs are assumptions. Scenario sensitivity and the 20-seed P5–P95 range quantify selected assumptions.

See the [decision memo](decision_memo.md), [scenario outputs](../reports/ops_capacity_v2.json) and [score audit](../reports/score_source_check.json).

## Next step: use OTP and analysts together

This report describes the deployed queue, where an OTP is only a fallback. The [optimised action policy](optimal_routing.md) sends the OTP at once and lowers simulated operating cost by about 31% on test with the same 28 analysts, if the OTP stops 35% of the frauds analysts miss.
