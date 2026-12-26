# Module 7: Monitoring report

This report follows the deployed blend through the out-of-time (OOT) stream: 15 windows of 24 hours, steps 401 to 743. Fraud labels arrive one window late, as they would after an investigation. The reference is a sample of 50,000 training payments.

## Summary

- **The rule asks for retraining.** Ranking quality fell below the floor at steps 641, 665, 689. The drop is modest, and later windows partly recover.
- **Raw AP hides this.** It rises from 0.886 on validation to about 0.95 on OOT, only because fraud is ten times more frequent there. At equal fraud rates it falls from 0.886 to 0.826.
- **Drift alerts were mostly false.** The old rule raised a drift alert in 13 of 15 windows. The two features behind it count a customer's recent payments, so they fall when total traffic falls. The new rule corrects for this.
- **The alarm works.** In a drill where fraudsters shrink their payments, the retraining rule fires one window after the change.

## What we track

| Area | Measure | Available |
| --- | --- | --- |
| Data drift | PSI of seven features against training, and an [Evidently report](../reports/monitoring/evidently_oot_report.html) | At once |
| Score drift | PSI of the fraud score | At once |
| Operations | Review rate, waiting time, backlog | At once |
| Performance | Precision, recall and false-block rate per window. AP over a rolling three windows | One window late |

### Correcting drift for traffic

`prior_tx_count_24h` and `velocity_burst_score` depend on how many payments the platform handles. On training data, the average prior count is 3.10 per million payments in the previous 24 hours. That single ratio predicts the OOT averages closely. When the observed average is within 25% of the prediction, both features are reported as a traffic change and do not count as drift.

### Comparing AP between windows

AP rises with the fraud rate. We reweight legitimate payments so that each window has the validation fraud rate of 0.0631%, and only then compare. One window holds about 250 frauds, too few to judge a 5% drop, so we pool three windows and use a bootstrap upper bound.

## When we act

| Level | Rule | Action |
| --- | --- | --- |
| **Retrain** | The 95% upper bound of rolling AP is below 95% of the validation AP (0.842) | Retrain on confirmed labels. Compare in shadow mode before promotion. |
| **Investigate** | Rolling AP is below 0.842 but not confirmed, or two features drift for two windows, or score PSI is above 0.20, or the false-block rate is above 1% | Check inputs and missed frauds. Prepare a candidate model. |
| **Operate** | Review rate above 5%, over 10% of cases past four hours, or a backlog that grows for three windows | Change staffing or thresholds. The model is not the problem. |
| **Info** | Counter features moved as traffic predicts | None. |

Drift and score rules need at least 1,000 payments in the window. The performance rule needs at least 20 confirmed frauds. The rules were revised after seeing the OOT stream, so OOT cannot prove how they behave on new data. The rule also looks at 14 overlapping windows, so an occasional false alert is possible.

## Results by window

The performance columns show what is known at the start of the window, so they describe earlier payments.

| Steps | Payments | Highest PSI, other features | Score PSI | Review rate | Precision / recall, flagged | Raw AP | Rolling AP at equal fraud rate (upper bound) | Level |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 401–424 | 209,359 | 0.02 | 0.002 | 2.06% | pending / pending | pending | pending (pending) | operate |
| 425–448 | 17,118 | 0.02 | 0.027 | 2.82% | 0.068 / 0.997 | 0.891 | 0.845 (0.883) | info |
| 449–472 | 16,601 | 0.02 | 0.006 | 2.87% | 0.379 / 1.000 | 0.972 | 0.853 (0.881) | info |
| 473–496 | 25,549 | 0.02 | 0.010 | 2.39% | 0.383 / 1.000 | 0.972 | 0.846 (0.875) | info |
| 497–520 | 26,350 | 0.03 | 0.012 | 2.06% | 0.302 / 1.000 | 0.954 | 0.800 (0.860) | investigate |
| 521–544 | 59,283 | 0.03 | 0.010 | 1.79% | 0.364 / 1.000 | 0.968 | 0.808 (0.866) | investigate |
| 545–568 | 45,497 | 0.03 | 0.015 | 2.04% | 0.200 / 0.996 | 0.929 | 0.834 (0.860) | investigate |
| 569–592 | 45,713 | 0.04 | 0.015 | 2.31% | 0.234 / 0.989 | 0.952 | 0.853 (0.880) | info |
| 593–616 | 33,795 | 0.04 | 0.024 | 2.78% | 0.210 / 1.000 | 0.948 | 0.842 (0.870) | info |
| 617–640 | 11,729 | 0.04 | 0.011 | 2.96% | 0.231 / 0.992 | 0.928 | 0.830 (0.858) | investigate |
| 641–664 | 14,324 | 0.06 | 0.013 | 3.31% | 0.530 / 0.996 | 0.974 | 0.799 (0.833) | retrain |
| 665–688 | 36,519 | 0.06 | 0.014 | 2.08% | 0.417 / 1.000 | 0.950 | 0.776 (0.810) | retrain |
| 689–712 | 29,199 | 0.06 | 0.028 | 2.29% | 0.255 / 0.991 | 0.946 | 0.809 (0.839) | retrain |
| 713–736 | 4,474 | 0.64 | 0.074 | 5.23% | 0.326 / 1.000 | 0.967 | 0.832 (0.855) | investigate |
| 737–743 | 80 | 3.22 | 8.368 | 50.00% | 0.677 / 0.989 | 0.982 | 0.858 (0.878) | operate |

Levels: 3 retrain, 5 investigate, 2 operate, 5 info. The last window has 80 payments, so its drift values mean nothing.

![Performance over time](../reports/figures/m7_03_oot_performance.png)
![Share of cases past the time limit](../reports/figures/m7_04_oot_sla.png)

## Drill: fraudsters shrink their payments

The model relies on amount and balance. We simulated the obvious response. From step 569, each of the 1,926 later frauds moves only a share of its original amount. The real model scores them again. Everything else is unchanged.

| Fraud moves | Frauds flagged | Frauds blocked automatically | Lowest rolling AP | First retraining alert at step |
| --- | ---: | ---: | ---: | ---: |
| No change | 99.6% | 63.2% | 0.776 | 641 |
| 50% of the amount | 84.3% | 15.1% | 0.256 | 593 |
| 25% of the amount | 71.0% | 2.0% | 0.065 | 593 |
| 10% of the amount | 49.8% | 0.3% | 0.018 | 593 |

![Drill](../reports/figures/m7_05_adaptive_fraud_drill.png)

- The rule fires at step 593, as soon as the first changed labels arrive.
- **This is the model's main weakness.** With payments at half size, automatic blocking nearly stops working. Analysts still see most of these frauds.
- Each fraud also steals less money, so the loss does not rise in the same proportion.
- A retrained model should include such cases, and should be tested on them before promotion.

## Reproduce

```bash
python -m src.monitoring.run_oot_monitoring   # about 45 seconds
```

Outputs: `reports/monitoring/oot_windows.json`, the [dashboard](../reports/monitoring/oot_dashboard.html) and the Evidently report. The app shows the same windows in the **OOT Monitoring** tab. An earlier [simulation with XGBoost](monitoring_simulation_v1.md) is kept for reference.
