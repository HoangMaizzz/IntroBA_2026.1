# KPI tree for payment fraud operations

How should a fixed number of analysts spend each hour? Compare the net amount saved per staffed hour with the resulting volume, customer friction and wait times. The model ranks risks, while the thresholds and queue rules turn scores into operating decisions.

```mermaid
flowchart TD
    Outcome["Net USD saved per analyst-hour"]
    Outcome --> Loss["Missed fraud loss"]
    Outcome --> Review["Review and staffing cost"]
    Outcome --> Customer["False-block and OTP friction"]
    Loss --> Count["Fraud recall and value recall at k"]
    Review --> Queue["Review rate, p95 wait, SLA breaches"]
    Customer --> Guard["Auto-block FPR"]
    Priority["Lever: priority rule"] --> Loss
    Staffing["Lever: analyst headcount and review threshold"] --> Review
    OTP["Lever: OTP fallback"] --> Customer
    Block["Main optimised lever: block threshold"] --> Guard
    Block --> Loss
```

## KPI definitions

| Node | Formula or definition | File and key | Owner |
| --- | --- | --- | --- |
| Net USD saved per analyst-hour | Queue baseline cost less policy cost, divided by staffed hours | `reports/kpi_tree.json`, `operations.net_usd_saved_per_analyst_hour` | Finance and Fraud Ops |
| L1 Value recall at k | Fraudulent principal at the top k% of a ranking divided by total fraudulent principal | `operations.value_recall_at_k` | Risk |
| L1 Count recall at k and AP | Fraud cases at the top k% divided by total fraud cases, and AP of the champion score | `operations.value_recall_at_k` | Risk |
| L2a Review rate | Candidates routed for review divided by all transactions | `reports/ops_capacity_v3.json`, `rules.<priority>.<split>.review_rate` | Fraud Ops |
| L2b Queue wait time p95 | 95th percentile of wait time among completed reviews and SLA expirations | `reports/kpi_tree.json`, `splits.<split>.leading.L2b_queue_wait_hours_p95` | Fraud Ops |
| L3 Auto-block FPR | Legitimate payments automatically blocked divided by all legitimate payments | `reports/kpi_tree.json`, `splits.<split>.leading.L3_auto_block_fpr` | Payment Ops |

The model-only KPI results use the replay of the deployed model and its approve-all baseline. `operations` uses a baseline that retains auto-blocks. Differences under the two baselines answer different business questions. The capacity report keeps score AP and fraud prevalence beside the queue results. Preserve both count recall and value recall when evaluating the priority rule.

`python -m src.business.kpi_tree` records the deployed model's results from `reports/score_source_check.json` and imports queue outcomes when `reports/ops_capacity_v3.json` is available. See the [capacity methodology](../ops_capacity.md) for PaySim assumptions and evidence status. Customer complaints and measured production outcomes need live operational data.

The validation-selected policy produces a simulated queue wait p95 of **5 hours** and **USD 2,254 of extra net savings per analyst-hour against no analysts** on test. Read the KPI alongside the SLA breach rate and assumptions before applying it to staffing (reports/kpi_tree.json, reports/ops_capacity_v3.json).

The block threshold is the lever we optimised. Compared with 70% on the 17 days after validation, fraud that depends on an analyst falls by 88%, from USD 205 million to USD 24.6 million. The price is 951 more legitimate payments blocked, 0.06% of the total. See [section 11 of the modeling report](../modeling_report.md#11-threshold-optimisation-measured-on-the-data). Sending an [OTP to reviewed customers](../optimal_routing.md) is a proposal that needs a pilot.
