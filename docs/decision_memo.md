# Fraud decision policy and staffing

Use the calibrated hybrid blend for the demo. Review starts at approximately **0.0223%** estimated fraud probability and auto-block starts at **65%**. The thresholds were frozen on validation before the test and OOT evaluation. Review and false-block rates were **1.98% and 0.0021%** on test and **2.25% and 0.0045%** on OOT. All three splits met the static 5% review and 1% false-block guardrails. The serving replay achieved test AP **0.8667**. The earlier training archive achieved **0.9047** and is retained as historical evidence.

| Validation staffing target | Rule | Analysts/hour | SLA breach | P95 wait | Incremental net savings / analyst-hour |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Maximize expected net savings | Expected loss | 28 | 41.21% | 5 h | USD 7,058 |
| B. Maximize net savings under the SLA constraint | FIFO | 50 | 0% | 3 h | USD 3,939 |

Use **B** as the comparison policy for a pilot with a strict 4-hour review SLA. Its modeled validation cost relative to A is about **USD 39,288** over the 60-hour validation period. Use A as the demo's expected-loss queue and a reference point for the value of prioritization. Test ended with **1,513** unresolved reviews for A and **551** for B. Report end-of-period backlog alongside observed SLA breaches. Escalate overdue demo cases to the OTP policy during a live pilot.

PaySim amounts are currency-equivalent units. Analyst throughput, effectiveness, handling cost and OTP effectiveness are scenario assumptions. The USD 4 case handling cost and USD 25 hourly staffing cost represent separate charges in the simulation. If real accounting already includes labor in the per-case cost, estimate a nonoverlapping per-case charge before using these results. The pilot should measure OTP completion, false declines, analyst effort and fraud outcomes after labels mature. Review any retraining candidate in shadow mode before promotion.

**Pilot decision.** Run four weeks of shadow scoring before a 50/50 account-level experiment against existing rules. Track net savings per analyst-hour and mature net loss per 1,000 transactions. Hold the block threshold at 65% during shadow mode. Across 36 simulated scenarios the review threshold stayed fixed, but imperfect analyst detection shifted the cost-optimal block threshold below 0.25%. Measure customer friction before considering that change. [Pilot design](pilot_ab.md) · [KPI tree](business/kpi_tree.md) · [Sensitivity grid](../reports/cost_sensitivity_serving_v2.json)

Sources are [serving evaluation](../reports/score_source_check.json), [capacity results](../reports/ops_capacity_v2.json), [OOT monitoring](../reports/monitoring/oot_windows.json) and [test decision evidence](../reports/decision_evidence_v2.json).
