# Optimised action policy

**Question.** Each hour we have a limited number of analysts. Which payments should get an OTP, and which should also get an analyst, to save the most money?

**Answer.** With the same 28 analysts, the optimised policy cuts simulated operating cost by 31% on test, 33% on validation and 32% on OOT. This assumes that an OTP stops 35% of the frauds that an analyst misses. If it stops none, there is no gain.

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

The gain of the first case left out is the **shadow price**: what one more review slot would be worth. We add analysts while a slot is worth more than its wage of USD 2.50. On validation this gives 41 analysts, where the shadow price is USD 2.63. This step uses scores and amounts only, never fraud labels.

The rule for a single payment is simple. Payments below the review threshold are approved and payments above the block threshold are blocked, as today. Of the rest, an OTP pays off from USD 1.43 at risk and an analyst from USD 28.21 at risk.

## Results

Total cost in USD million, including payroll. Every case is followed until it is resolved.

| Policy | Analysts per hour | Val | Test | OOT | Test difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| Deployed queue | 28 | 5.78 | 6.79 | 31.10 | reference |
| Deployed queue, plus OTP for every reviewed customer | 28 | 3.82 | 4.67 | 20.86 | -2.12 (-2.61 to -1.71) |
| **Optimised routing, same analysts** | 28 | 3.90 | 4.72 | 21.07 | -2.08 (-2.56 to -1.67) |
| Optimised routing, best staffing | 41 | 3.83 | 4.62 | 21.18 | -2.17 (-2.69 to -1.73) |
| Optimised routing, lean staffing | 9 | 4.31 | 5.61 | 21.16 | -1.19 (-1.77 to -0.61) |

![Cost by staffing level, and sensitivity to the OTP assumption](../reports/figures/m6_13_optimal_routing.png)

- **No waiting past the hour.** In the deployed queue, the 95th percentile wait is 5 hours and 41% of validation cases pass the four-hour limit.
- **Fewer people can do more.** Nine analysts with the new policy cost less than 28 analysts today, on all three splits.
- **The same customers are contacted.** Thresholds do not change, so the 5% review limit still holds.

## What the gain depends on

The gain comes from giving reviewed customers an OTP as well. Better ordering adds little: the deployed queue plus an OTP for everyone reviewed costs about the same with 28 analysts. The optimiser adds the exact cut-offs, the staffing rule and no delays.

| OTP stops this share of the frauds an analyst misses | Test cost change (95% interval) |
| ---: | --- |
| 0% | +0.8% (+0.0% to +1.8%) |
| 10% | -8.2% (-10.4% to -6.2%) |
| 20% | -17.1% (-21.2% to -13.6%) |
| 35% | -30.6% (-37.7% to -24.6%) |
| 50% | -44.0% (-54.3% to -35.6%) |
| 70% | -61.9% (-76.4% to -50.1%) |

- The 35% is a team assumption: half of the 70% we assume for an OTP alone. Someone who fools an analyst may also control the phone.
- Intervals show sampling error only. They do not cover the assumed rates.
- The deployed decision has not changed. The API returns the optimiser's advice as `suggested_route`. Use the [pilot](pilot_ab.md) to measure the OTP rate before switching.

## Ideas we tested and dropped

- **Choosing whom to contact by USD at risk instead of probability.** With the same number of contacts and the same actions, cost rose slightly on all three splits.
- **Weighting training by amount.** See section 9 of the [modeling report](modeling_report.md).

Reproduce with `python -m src.ops.optimal_routing`. It takes about 20 seconds. Numbers are in `reports/optimal_routing_v2.json` and the policy is in `artifacts/routing_policy.json`.
