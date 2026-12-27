# Proposal: analysts and OTP together

> **Status: a proposal, not part of the main result.** The data has no OTP outcomes, so every saving here depends on assumed rates. The main optimisation of the project is the block threshold, in [section 11 of the modeling report](modeling_report.md#11-threshold-optimisation-measured-on-the-data).

**Question.** Each hour we have a limited number of analysts. Which payments should get an OTP, and which should also get an analyst, to save the most money?

**Answer, under our assumptions.** Send an OTP to every reviewed customer. With the same 13 analysts, this cuts simulated operating cost by 31% on test, 17% on validation and 27% on OOT. An hourly optimiser that also chooses who sees an analyst does **not** beat this simpler rule. Both assume that an OTP stops 35% of the frauds that an analyst misses. If it stops none, there is no gain.

**What changed.** An earlier version blocked payments from 70%, and the optimiser then cut test cost by 33%. The block threshold is now 2% (see section 3 of the [modeling report](modeling_report.md#decision-block-from-2-instead-of-70)). Fewer large frauds reach analysts, so there is less left for the optimiser to save. The total is still much lower: on test the deployed queue costs USD 0.62 million instead of USD 4.01 million.

## Method

The deployed queue treats analysts and OTP as alternatives. A case waits for an analyst and gets an OTP only after four hours. The new policy sends the OTP at once to every contacted customer who is worth it, and spends analyst time where it adds the most.

Every payment has one key number, the **USD at risk**: `e = p × (amount + 25)`, where `p` is the calibrated fraud probability. Each hour we solve:

- **Maximise** the expected USD saved, which is the fraud stopped minus review cost and OTP friction.
- **Subject to** the number of reviews being at most analysts × 10.

| Action | Fraud stopped | Cost |
| --- | ---: | --- |
| Approve | 0% | none |
| OTP | 70% | USD 1 if the customer is legitimate |
| Analyst and OTP | 93.5% | USD 4, plus USD 1 if the customer is legitimate |

Every review uses the same capacity. Taking the cases with the largest gain until the hour is full is therefore the exact optimum. No solver is needed. A test compares it with a full search on small cases.

The gain of the first case left out is the **shadow price**: what one more review slot would be worth. We add analysts while a slot is worth more than its wage of USD 2.50. On validation this gives 27 analysts, where the shadow price has fallen to USD 2.23. This step uses scores and amounts only, never fraud labels.

The rule for a single payment is simple. Payments below the review threshold are approved and payments above the block threshold are blocked, as today. Of the rest, an OTP pays off from USD 1.43 at risk and an analyst from USD 26.51 at risk.

## Results

Total cost in USD million, including payroll. Every case is followed until it is resolved.

| Policy | Analysts per hour | Val | Test | OOT | Test difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| Deployed queue | 13 | 0.226 | 0.621 | 2.335 | reference |
| **Deployed queue, plus OTP for every reviewed customer** | 13 | 0.188 | 0.429 | 1.695 | -0.192 (-0.305 to -0.102) |
| Optimised routing, same analysts | 13 | 0.232 | 0.476 | 1.714 | -0.145 (-0.261 to -0.046) |
| Optimised routing, best staffing | 27 | 0.212 | 0.459 | 1.783 | -0.162 (-0.282 to -0.071) |

![Cost by staffing level, and sensitivity to the OTP assumption](../reports/figures/m6_13_optimal_routing.png)

- **The simple rule wins on every period** with 13 analysts. On validation the optimiser costs 2% more than the deployed queue, and the interval runs from 20% less to 28% more.
- **No waiting past the hour.** This is what the optimiser still offers. In the deployed queue, the 95th percentile wait is 5 hours and 47% of validation cases pass the four-hour limit.
- **Very few analysts change the picture.** With 5 analysts on test, the optimiser costs USD 0.65 million, against 0.74 million for the simple rule and 0.89 million for the deployed queue.
- **The same customers are contacted.** Thresholds do not change, so the 5% review limit still holds.

## What the gain depends on

The gain comes from giving reviewed customers an OTP as well. The optimiser has a hard limit each hour and does not carry cases over, so with 13 analysts some risky cases get only an OTP. For the optimiser with the same analysts:

| OTP stops this share of the frauds an analyst misses | Test cost change (95% interval) |
| ---: | --- |
| 0% | +7.2% (+1.6% to +14.1%) |
| 10% | -1.6% (-9.2% to +6.7%) |
| 20% | -10.3% (-21.7% to +0.5%) |
| 35% | -23.4% (-42.1% to -7.4%) |
| 50% | -36.5% (-62.5% to -14.6%) |
| 70% | -53.9% (-89.5% to -25.1%) |

- The 35% is a team assumption: half of the 70% we assume for an OTP alone. Someone who fools an analyst may also control the phone.
- Intervals show sampling error only. They do not cover the assumed rates.
- The deployed decision has not changed. The API returns the optimiser's advice as `suggested_route`. Use the [pilot](pilot_ab.md) to measure the OTP rate before switching.

## Ideas we tested and dropped

- **Choosing whom to contact by USD at risk instead of probability.** Tested on the earlier data version. With the same number of contacts and the same actions, cost rose slightly on all three splits.
- **Weighting training by amount.** See section 9 of the [modeling report](modeling_report.md).

Reproduce with `python -m src.ops.optimal_routing`. It takes about 20 seconds. Numbers are in `reports/optimal_routing_v3.json` and the policy is in `artifacts/routing_policy.json`.
