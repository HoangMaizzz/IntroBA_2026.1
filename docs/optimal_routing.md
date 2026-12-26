# Optimised action policy

**Question.** Each hour we have a limited number of analysts. Which payments should get an OTP, and which should also get an analyst, to save the most money?

**Answer.** With the same 15 analysts, the optimised policy cuts simulated operating cost by 33% on test, 32% on validation and 34% on OOT. This assumes that an OTP stops 35% of the frauds that an analyst misses. If it stops none, there is no gain.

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

The gain of the first case left out is the **shadow price**: what one more review slot would be worth. We add analysts while a slot is worth more than its wage of USD 2.50. On validation this gives 29 analysts, where the shadow price has fallen to USD 2.23. This step uses scores and amounts only, never fraud labels.

The rule for a single payment is simple. Payments below the review threshold are approved and payments above the block threshold are blocked, as today. Of the rest, an OTP pays off from USD 1.43 at risk and an analyst from USD 26.51 at risk.

## Results

Total cost in USD million, including payroll. Every case is followed until it is resolved.

| Policy | Analysts per hour | Val | Test | OOT | Test difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| Deployed queue | 15 | 2.76 | 4.01 | 16.98 | reference |
| Deployed queue, plus OTP for every reviewed customer | 15 | 1.83 | 2.63 | 11.20 | -1.38 (-1.70 to -1.07) |
| **Optimised routing, same analysts** | 15 | 1.88 | 2.68 | 11.26 | -1.33 (-1.66 to -1.03) |
| Optimised routing, best staffing | 29 | 1.86 | 2.66 | 11.33 | -1.35 (-1.67 to -1.05) |
| Optimised routing, lean staffing | 5 | 2.03 | 3.03 | 11.33 | -0.98 (-1.34 to -0.61) |

![Cost by staffing level, and sensitivity to the OTP assumption](../reports/figures/m6_13_optimal_routing.png)

- **No waiting past the hour.** In the deployed queue, the 95th percentile wait is 5 hours and 43% of validation cases pass the four-hour limit.
- **Fewer people can do more.** Five analysts with the new policy cost less than 15 analysts today, on all three splits.
- **The same customers are contacted.** Thresholds do not change, so the 5% review limit still holds.

## What the gain depends on

The gain comes from giving reviewed customers an OTP as well. Better ordering adds little: the deployed queue plus an OTP for everyone reviewed costs slightly less with 15 analysts, because the optimiser has a hard limit each hour and does not carry cases over. The optimiser adds the exact cut-offs, the staffing rule and no delays.

| OTP stops this share of the frauds an analyst misses | Test cost change (95% interval) |
| ---: | --- |
| 0% | +1.1% (+0.2% to +2.3%) |
| 10% | -8.7% (-11.2% to -6.3%) |
| 20% | -18.5% (-23.3% to -14.1%) |
| 35% | -33.2% (-41.5% to -25.7%) |
| 50% | -47.9% (-59.5% to -37.2%) |
| 70% | -67.5% (-83.7% to -52.4%) |

- The 35% is a team assumption: half of the 70% we assume for an OTP alone. Someone who fools an analyst may also control the phone.
- Intervals show sampling error only. They do not cover the assumed rates.
- The deployed decision has not changed. The API returns the optimiser's advice as `suggested_route`. Use the [pilot](pilot_ab.md) to measure the OTP rate before switching.

## Ideas we tested and dropped

- **Choosing whom to contact by USD at risk instead of probability.** Tested on the earlier data version. With the same number of contacts and the same actions, cost rose slightly on all three splits.
- **Weighting training by amount.** See section 9 of the [modeling report](modeling_report.md).

Reproduce with `python -m src.ops.optimal_routing`. It takes about 20 seconds. Numbers are in `reports/optimal_routing_v3.json` and the policy is in `artifacts/routing_policy.json`.
