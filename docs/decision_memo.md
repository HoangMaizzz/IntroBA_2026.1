# Fraud decision policy and staffing

**Decision.** Use the calibrated blend of XGBoost and TabularResNet. Review a payment from a fraud probability of **0.0245%** and block it from **70%**. Both thresholds were chosen on validation, before the test and OOT results were read.

| | Validation | Test | OOT |
| --- | ---: | ---: | ---: |
| Payments sent to review (limit 5%) | 1.16% | 1.04% | 1.35% |
| Legitimate payments blocked (limit 1%) | 0.0011% | 0.0016% | 0.0021% |
| Frauds missed | 2 of 626 | 0 of 676 | 5 of 3,736 |
| Average precision | 0.952 | 0.940 | 0.983 |

OOT has ten times more fraud per payment, so its average precision cannot be compared with the other two. See the [monitoring report](monitoring_report.md).

## Staffing

| Target | Queue order | Analysts per hour | Cases past 4 h | P95 wait | Extra savings per analyst-hour |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Highest net savings | Highest probability first | 15 | 43% | 5 h | USD 5,952 |
| B. Highest net savings within the 4-hour limit | First in, first out | 28 | 0% | 4 h | USD 3,179 |

Values are for validation. B costs only about **USD 16,341** more than A over the 60 validation hours, so choose **B** if the 4-hour limit is a promise to customers. Test ended with **727** open cases for A and **73** for B.

## Recommended next policy

Give an OTP at once to every contacted customer who is worth it, and give analyst time to the cases where it adds the most. With 15 analysts, simulated operating cost falls from USD 4.01 million to USD 2.68 million on test. No case waits past its hour. The gain disappears if an OTP never stops a fraud that an analyst missed, so the pilot must measure that rate first. The demo keeps the current policy and shows the advice as `suggested_route` in the API. Details are in the [routing document](optimal_routing.md).

## Assumptions and limits

- PaySim amounts are treated as USD. Analyst speed and accuracy, handling cost and OTP effect are team assumptions.
- The USD 4 per review and the USD 25 per analyst-hour are separate charges. If real accounting already puts labour in the cost of a case, lower the cost per case first.
- Device and customer history comes from our own generator. In a like-for-like test, removing those columns lowers test average precision from 0.91 to 0.84. Treat that part of the result as an assumption until real device data confirms it.
- The pilot should measure OTP completion, false blocks, analyst effort and confirmed fraud. A retrained model runs in shadow mode before promotion.

Sources: [serving evaluation](../reports/score_source_check.json), [capacity results](../reports/ops_capacity_v3.json), [OOT monitoring](../reports/monitoring/oot_windows.json), [test evidence](../reports/decision_evidence_v3.json), [feature groups](../reports/ablation_v3.json).
