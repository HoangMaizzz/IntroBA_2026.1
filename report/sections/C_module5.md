# Module 5 — Which payments should the team review?

**Pilot the FIFO queue with 50 analysts per hour if the four-hour review commitment is binding.** In the 60-hour validation simulation, this option reduced the 95th percentile wait from five to three hours at an estimated additional cost of USD 39,288. The demo uses a leaner expected-loss queue with 28 analysts. That option generated more incremental savings per analyst-hour but missed the deadline for 41.21% of validation candidates. [Capacity simulation](../../reports/ops_capacity_v2.json)

## From model comparison to the deployed decision

The team compared linear, tree, neural and blended classifiers on chronological PaySim splits. The historical comparison selected a blend of 20% XGBoost and 80% TabularResNet by validation cost under two limits. At most 5% of transactions could enter review and at most 1% of legitimate transactions could be blocked. Average precision (AP) measures how well the ranking concentrates rare fraud cases near the top. On the historical test ranking, selecting the highest-scored 5% captured 96.45% of frauds for logistic regression, 99.11% for random forest, 99.85% for XGBoost and 100% for LightGBM. A ranking at one depth alone cannot price missed high-value transactions or false declines. [Training benchmark](../../reports/modeling_summary.json)

![Historical test gain for the four classical models](../../reports/figures/m5_06_gain_chart.png)

When the team rescored the same test rows through the deployment path, 155,201 scores differed from the training archive by more than 0.000001. AP measured 0.9047 from archived scores and **0.8667 from the deployed scorer**. The audit establishes the discrepancy but does not isolate a single cause. All policy results below use the deployed scores. The team minimized simulated validation cost for the fixed blend and froze the resulting thresholds for test and the later out-of-time (OOT) period. [Replay audit](../../reports/score_source_check.json)

Approve below 0.022281% estimated risk, review from that level up to 65%, and auto-block at 65% or above. The API uses the full-precision probabilities in the [champion contract](../../artifacts/champion.json). The static simulation charges the amount plus USD 25 per missed fraud, USD 4 per review and USD 15 per false block. Its baseline assumes reviewers catch every fraud routed to them. [Static assumptions](../../reports/cost_sensitivity_serving_v2.json)

| Split | Fraud prevalence | AP | AP / prevalence | Review | False-block rate | Missed frauds | Simulated cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.0631% | 0.8861 | 1,405.3× | 2.042% | 0.0013% | 1 | 97,600.46 |
| Test | 0.0675% | 0.8667 | 1,283.9× | 1.975% | 0.0021% | 2 | 571,167.30 |
| OOT | 0.6491% | 0.9442 | 145.5× | 2.247% | 0.0045% | 13 | 1,529,400.33 |

Both limits held across all three splits. The fraud base rate changed substantially in the later period, which changes the AP baseline. The cost totals also cover different volumes. Use the same exposure and label maturity when comparing pilot arms. [Split counts](../../reports/modeling_summary.json) · [Serving policies](../../reports/score_source_check.json)

## What happens at the thresholds?

On 1,001,386 test transactions, the policy flagged 674 of 676 frauds. Auto-blocking alone intercepted 438 frauds and declined 21 legitimate transactions. Another 236 frauds depended on review. This distinction matters when analysts are busy or make mistakes. [Decision evidence](../../reports/decision_evidence_v2.json)

| Positive decision | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review or block | 674 | 19,565 | 2 | 981,145 | 3.33% | 99.70% | 98.045% | 0.0645 |
| Block only | 438 | 21 | 238 | 1,000,689 | 95.42% | 64.79% | 99.998% | 0.7718 |

![Test decisions under the two definitions](../../reports/figures/m5_08_serving_confusion.png)

At the tightest measured depth, the top 0.5% by probability captured 96.30% of cases and 99.666% of fraud value. Ranking by probability times amount captured 94.08% of cases and 99.719% of value. The second rule favors high-value exposure. These ranking curves cover all test transactions. The operational queue receives only the transactions between the two thresholds. [Case and value gains](../../reports/decision_evidence_v2.json)

![Case and amount capture under two serving rankings](../../reports/figures/m5_09_serving_gain.png)

## Sensitivity to review quality and loss assumptions

Each of the 36 scenarios re-optimized both thresholds on validation and evaluated the frozen pair on test. The grid varied review cost (USD 4 or 10), false-decline cost (USD 15 or 50), analyst detection (80%, 90% or 100%) and missed-fraud cost (0.6×, 1× or 1.4×). Every pair met both test limits. **The review threshold stayed at 0.022281% throughout. The block threshold was highly sensitive to analyst detection.** [All 36 policies](../../reports/cost_sensitivity_serving_v2.json)

| Analyst detection | Selected block threshold range | Test false-block rate | Test cost range (USD) |
| --- | ---: | ---: | ---: |
| 80% | 0.118–0.223% | 0.610–0.787% | 632,206–1,575,671 |
| 90% | 0.201–0.243% | 0.506–0.674% | 536,331–1,351,963 |
| 100% | 20–85% | 0.0004–0.0101% | 374,474–887,195 |

At USD 4 per review, USD 15 per false decline and 90% detection, raising the missed-fraud multiplier from 0.6 to 1.4 raised test cost from USD 536,331 to USD 1,057,550. With imperfect review, the optimizer moves many more cases into auto-blocking. Retain the deployed 65% block threshold for shadow evaluation and measure false declines, complaints and analyst misses before considering a lower threshold. The grid measures re-optimized policies, so its cost ranges cannot forecast losses at one fixed pair. [Scenario results](../../reports/cost_sensitivity_serving_v2.json)

![Cost sensitivity across the four fee combinations](../../reports/figures/m5_07_cost_sensitivity.png)

## How staffing changes the decision

The queue simulation assumes ten cases per analyst-hour, USD 25 per staffed hour, 90% analyst detection and a four-hour deadline. Overdue cases go to step-up OTP with an assumed 70% stop rate and USD 1 friction per legitimate challenge. The incremental KPI compares adding staffed review with the zero-staff routing policy. The larger total savings figure uses an auto-block-only baseline. PaySim amounts and all savings are simulated currency equivalents. [Queue assumptions and outcomes](../../reports/ops_capacity_v2.json)

| Validation-selected option | Validation incremental USD / analyst-hour | Test p95 wait | Test SLA breaches | Pending at test close | OOT p95 wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · 28 analysts, expected loss | 7,058 | 5 h | 32.77% | 1,513 | 5 h |
| B · 50 analysts, FIFO | 3,939 | 2 h | 0% | 551 | 2 h |

Option B still had 551 unresolved cases at test close. Follow them to completion before interpreting the observed zero breach rate. Check staffing cost for double counting if the case fee already includes labor. Measure real throughput and OTP completion in shadow mode, then compare the pilot with existing rules using mature chargeback labels. [Decision memo](../../docs/decision_memo.md) · [Pilot design](../../docs/pilot_ab.md)

## Slide notes

- The deployed blend flagged 674 of 676 test frauds. Reviewers were responsible for 236 of them.
- The review threshold held across 36 scenarios. The block threshold depended strongly on assumed analyst accuracy.
- With 50 analysts per hour and FIFO, validation p95 wait met the four-hour target at three hours.
- Track unresolved cases and mature losses before expanding the pilot.
