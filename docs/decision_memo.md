# Fraud decision policy and staffing

**Decision.** Use the calibrated blend of XGBoost and TabularResNet. Review a payment from a fraud probability of **0.0245%** and block it from **2%**. Both thresholds were chosen on validation. The block threshold was 70% at first. We lowered it after a study of the cost assumptions showed that 70% is right only if analysts never miss a fraud. By then the test and OOT results had been seen, so the pilot has to confirm it. See section 3 of the [modeling report](modeling_report.md#decision-block-from-2-instead-of-70).

| | Validation | Test | OOT |
| --- | ---: | ---: | ---: |
| Payments sent to review (limit 5%) | 1.09% | 0.97% | 1.17% |
| Legitimate payments blocked (limit 1%) | 0.0602% | 0.0521% | 0.0801% |
| Frauds blocked automatically | 96.8% | 95.1% | 95.9% |
| Frauds approved | 2 of 626 | 0 of 676 | 5 of 3,736 |
| Average precision | 0.952 | 0.940 | 0.983 |

OOT has ten times more fraud per payment, so its average precision cannot be compared with the other two. See the [monitoring report](monitoring_report.md).

## Staffing

| Target | Queue order | Analysts per hour | Cases past 4 h | P95 wait | Extra savings per analyst-hour |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Highest net savings | Highest probability first | 13 | 47% | 5 h | USD 271 |
| B. Highest net savings within the 4-hour limit | First in, first out | 27 | 0% | 3 h | USD 119 |

Values are for validation. B costs only about **USD 18,171** more than A over the 60 validation hours, so choose **B** if the 4-hour limit is a promise to customers. Test ended with **747** open cases for A and **44** for B.

## Recommended next policy

Send an OTP to every customer whose payment is reviewed. With the same 13 analysts, simulated operating cost falls from USD 0.62 million to USD 0.43 million on test, and it also falls on validation and OOT. The gain disappears if an OTP never stops a fraud that an analyst missed, so the pilot must measure that rate first. An hourly optimiser that also decides who sees an analyst does not beat this simpler rule. The demo keeps the current policy and shows the optimiser's advice as `suggested_route` in the API. Details are in the [routing document](optimal_routing.md).

## Assumptions and limits

- PaySim amounts are treated as USD. Analyst speed and accuracy, handling cost and OTP effect are team assumptions.
- About half of all automatic blocks hit a legitimate customer (521 of 1,164 on test). Blocked customers need a quick appeal.
- The USD 4 per review and the USD 25 per analyst-hour are separate charges. If real accounting already puts labour in the cost of a case, lower the cost per case first.
- Device and customer history comes from our own generator. In a like-for-like test, removing those columns lowers test average precision from 0.91 to 0.84. Treat that part of the result as an assumption until real device data confirms it.
- The pilot should measure OTP completion, false blocks, analyst effort and confirmed fraud. A retrained model runs in shadow mode before promotion.

Sources: [serving evaluation](../reports/score_source_check.json), [capacity results](../reports/ops_capacity_v3.json), [OOT monitoring](../reports/monitoring/oot_windows.json), [test evidence](../reports/decision_evidence_v3.json), [feature groups](../reports/ablation_v3.json).
