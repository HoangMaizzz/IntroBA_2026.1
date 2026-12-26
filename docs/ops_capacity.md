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

The simulation reads the saved scores of the deployed model (`artifacts/preds/serving_calibrated_v3.npz`) and the thresholds in `artifacts/champion.json`. It joins them to the step, amount and fraud label in the same row order. It stops before writing results if the rows or the test AP do not match the scoring run.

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

## Results

The replay uses 992,823 validation, 1,001,386 test and 575,590 OOT payments. Priority and headcount are chosen on validation.

| | A. Highest net savings | B. Meets the 4-hour limit |
| --- | ---: | ---: |
| Order of the queue | Highest probability first | First in, first out |
| Analysts per hour | 15 | 28 |
| Cases past four hours, validation / test / OOT | 43% / 32% / 8% | 0% / 0% / 0% |
| 95th percentile wait, validation | 5 h | 4 h |
| Net savings on validation, USD million | 23.93 | 23.91 |
| Extra savings per analyst-hour against no analysts, validation / test | USD 5,952 / 14,830 | USD 3,179 / 7,459 |
| Cases still open at the end of test | 727 | 73 |

![Net savings by staffing](../reports/figures/m6_10_capacity_curve.png)
![Priority rules on test](../reports/figures/m6_11_priority_rules.png)
![Queue by hour on test](../reports/figures/m6_12_queue_backlog_test.png)

- **Order matters more than headcount.** With the riskiest cases first, 5 analysts already reach 99.7% of the best net savings. First in, first out needs 28 analysts to get there.
- **Probability and expected loss are equivalent here.** They differ by 0.2% on validation and 0.3% on test. The demo queue sorts by expected loss, because a dollar value is easier for an analyst to read.
- **Meeting the time limit is cheap.** Option B costs about USD 16,341 more over the 60 validation hours.
- **Analyst accuracy matters most.** Net savings on validation move from USD 21.3 million at an 80% catch rate to USD 26.6 million at 100%. Speed, time limit and OTP rate change them by less than 0.3%.

Reproduce with `python -m src.ops.run_capacity`, then `python -m src.business.kpi_tree`. Outputs are `reports/ops_capacity_v3.json`, `artifacts/ops_policy.json` and the figures above. The JSON also holds scenario results and a range over 20 random seeds.

See the [decision memo](decision_memo.md) and the [score audit](../reports/score_source_check.json).

## Next step: use OTP and analysts together

This report describes the deployed queue, where an OTP is only a fallback. The [optimised action policy](optimal_routing.md) sends the OTP at once and lowers simulated operating cost by about 33% on test with the same 15 analysts, if the OTP stops 35% of the frauds analysts miss.
