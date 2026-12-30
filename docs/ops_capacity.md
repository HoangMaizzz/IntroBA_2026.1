# Analyst capacity and queue priorities

How many analysts should staff each hour, and which eligible transactions should they review to prevent the most fraud loss? The champion score is an input to that decision. The primary KPI is net USD saved per analyst-hour. Compare it with net savings, frauds caught, ranking AP, and value recall before changing staffing or priority.

```mermaid
flowchart LR
    A["Champion score"] --> B{"Score against thresholds"}
    B -->|"Below review threshold"| C["Auto-approve"]
    B -->|"At or above block threshold"| D["Auto-block"]
    B -->|"Between thresholds"| E["Persistent review queue"]
    E -->|"Cases within SLA"| F["Analyst reviews in priority order"]
    E -->|"Cases exceed SLA"| G["Released without a check"]
```

## Inputs and business assumptions

The simulation reads the saved scores of the deployed model (`artifacts/preds/serving_calibrated_v3.npz`) and the thresholds in `artifacts/champion.json`. It joins them to the step, amount and fraud label in the same row order. It stops before writing results if the rows or the test AP do not match the scoring run.

The rows below are team assumptions from `OpsConfig` in `src/config.py`.

| Parameter | Default | Why it matters | Sensitivity values |
| --- | ---: | --- | --- |
| Cases per analyst-hour | 10 | Determines the hourly queue service capacity | 6, 10, 15 |
| Staffing cost | 25 USD per analyst-hour | Hourly cost includes idle scheduled time | fixed |
| Analyst probability of catching a fraud in review | 0.9 | Represents errors in manual review | 0.8, 0.9, 1.0 |
| Review SLA | 4 hours | A queued case is released without a check once its wait exceeds this duration | 2, 4, 8 |

Each PaySim step is one hour. Reaching the block threshold takes precedence over review. In an hour, arrivals enter the queue, cases past their SLA are released without a check, so any fraud in them is lost, and analysts draw at most their staffed capacity. Ties follow arrival order. The four priorities are FIFO, calibrated probability, expected loss `p × (amount + chargeback fee)`, and expected net value `p × (amount + chargeback fee) × analyst catch rate − manual review cost`. Catch rate and review cost are constant across cases here, so expected net value and expected loss yield the same ordering at a positive catch rate.

A pending case earns no savings at the split cutoff. The wait-time p95 covers cases that were reviewed or expired, with pending cases shown separately. The review rate is the share of transactions entering the queue, and the reviewed rate is the share an analyst processed. Separate splits begin with an empty queue.

## Baseline, outcomes and staffing

The baseline approves every payment below the auto-block threshold and uses no staffing. The policy adds analysts. The cost calculation includes fraud loss (amount plus the chargeback fee), review cost, false-decline friction, and staffed analyst-hours. Net savings is baseline cost less policy cost. Fraud value stopped and value recall count fraudulent principal. Net savings also accounts for chargeback fees and operating costs.

For each priority, sweep staffed headcount from zero to enough to review the busiest candidate hour immediately. Take the headcount and priority with the highest net savings on validation. Net savings already includes payroll. Freeze priority and headcount for test and OOT. Test tables compare the four priorities at the same val-selected headcount. At zero analyst-hours, the ratio per analyst-hour is undefined and is emitted as JSON null.

## Results

The replay uses 992,823 validation, 1,001,386 test and 575,590 OOT payments. Priority and headcount are chosen on validation. The block threshold is 2%. It was 70% in an earlier version, when analysts received more of the large frauds and saved about 20 times as much on validation.

| | Recommended team |
| --- | ---: |
| Order of the queue | First in, first out |
| Analysts per hour | 27 |
| Cases past four hours, validation / test / OOT | 0% / 0% / 0% |
| 95th percentile wait, validation / test | 3 h / 1 h |
| Net savings on validation / test / OOT, USD million | 1.116 / 4.999 / 16.540 |
| Net savings per analyst-hour, validation / test | USD 689 / 3,086 |
| Cases still open at the end of test | 44 |

This team gives the highest net savings on validation and also keeps every case within four hours.

![Net savings by staffing](../reports/figures/m6_10_capacity_curve.png)
![Priority rules on test](../reports/figures/m6_11_priority_rules.png)
![Queue by hour on test](../reports/figures/m6_12_queue_backlog_test.png)

- **Order matters when the team is small.** With 13 analysts, taking the highest probability first saves USD 1.076 million on validation. First in, first out saves USD 0.596 million.
- **With enough analysts, order hardly matters.** Highest probability first peaks at 29 analysts with USD 1.114 million, almost the same as the recommended team. On test, the four orders differ by less than USD 200 with 27 analysts.
- **A small team keeps most of the savings.** 13 analysts with the highest probability first reach 96% of the best net savings, but 47% of cases then wait more than four hours and are released without a check.
- **Slow reviews are the main risk.** At 6 cases per analyst-hour, net savings fall from USD 1.116 million to USD 0.751 million, because 27% of cases pass the limit. Faster reviews add nothing.
- **Analyst accuracy also matters.** Net savings move from USD 0.983 million at an 80% catch rate to USD 1.249 million at 100%.

**Why first in, first out.** With 27 analysts it has the highest net savings on validation, and no case passes the four-hour limit in any period. The difference in money is small. On validation it leads expected loss by USD 29,017, about the value of two frauds. On test it is USD 116 behind, and on OOT USD 156 behind, out of millions. So we do not claim that this order always saves more. It is recommended because it is practically as good, no customer waits behind later cases, and it is easy to follow. When the team cannot clear the queue, the highest probability first is better.

The demo queue follows this rule: it reads `priority_rule` from `artifacts/ops_policy.json`. Each case still shows its expected loss, so the analyst sees what is at stake, and the page can switch to the highest probability first for a short-staffed shift.

Reproduce with `python -m src.ops.run_capacity`, then `python -m src.business.kpi_tree`. Outputs are `reports/ops_capacity_v3.json`, `artifacts/ops_policy.json` and the figures above. The JSON also holds scenario results and a range over 20 random seeds.

See the [decision memo](decision_memo.md) and the [score audit](../reports/score_source_check.json).
