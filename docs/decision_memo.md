# Fraud decision policy and staffing

Use the calibrated hybrid blend for the demo. Review starts at approximately **0.0223%** estimated fraud probability and auto-block starts at **65%**. The thresholds were frozen on validation before the test and OOT evaluation. Review and false-block rates were **1.98% and 0.0021%** on test and **2.25% and 0.0045%** on OOT. All three splits met the static 5% review and 1% false-block guardrails. The serving replay achieved test AP **0.8667**. The earlier training archive achieved **0.9047** and is retained as historical evidence.

| Validation staffing target | Rule | Analysts/hour | SLA breach | P95 wait | Incremental net savings / analyst-hour |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Maximize expected net savings | Expected loss | 28 | 41.21% | 5 h | USD 7,058 |
| B. Maximize net savings under the SLA constraint | FIFO | 50 | 0% | 3 h | USD 3,939 |

Use **B** as the comparison policy for a pilot with a strict 4-hour review SLA. Its modeled validation cost relative to A is about **USD 39,288** over the 60-hour validation period. Use A as the demo's expected-loss queue and a reference point for the value of prioritization. Test ended with **1,513** unresolved reviews for A and **551** for B. Report end-of-period backlog alongside observed SLA breaches. Escalate overdue demo cases to the OTP policy during a live pilot.

## Recommended next policy

Give an OTP at once to contacted customers who are worth it, and give analyst time to the cases where it adds the most. With 28 analysts, simulated operating cost falls from USD 6.79 million to USD 4.72 million on test. No case waits past its hour. The gain disappears if an OTP never stops a fraud that an analyst missed, so the pilot must measure that rate first. The demo keeps the current policy and shows the advice as `suggested_route` in the API. Details are in the [routing document](optimal_routing.md).

## Assumptions

PaySim amounts are currency-equivalent units. Analyst throughput, effectiveness, handling cost and OTP effectiveness are scenario assumptions. The USD 4 case handling cost and USD 25 hourly staffing cost represent separate charges in the simulation. If real accounting already includes labor in the per-case cost, estimate a nonoverlapping per-case charge before using these results. The pilot should measure OTP completion, false declines, analyst effort and fraud outcomes after labels mature. Review any retraining candidate in shadow mode before promotion.

Sources are [serving evaluation](../reports/score_source_check.json), [capacity results](../reports/ops_capacity_v2.json), [OOT monitoring](../reports/monitoring/oot_windows.json) and [test decision evidence](../reports/decision_evidence_v2.json).
