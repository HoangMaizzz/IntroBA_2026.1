# Module 7: Monitoring report

This report follows the deployed blend through the out-of-time (OOT) stream: 15 windows of 24 hours, steps 401 to 743. Fraud labels arrive one window late, as they would after an investigation. The reference is a sample of 50,000 training payments.

## Summary

- **No retraining is needed yet.** Ranking quality dips below the floor at steps 641 and 665, but the drop is not confirmed and it recovers. The level is "investigate".
- **Raw AP hides the small decline.** It stays between 0.945 and 0.997 on OOT, because fraud is ten times more frequent there. At equal fraud rates AP falls from 0.952 on validation to 0.937 on test and 0.928 on OOT.
- **Traffic explains the drift.** Two features count a customer's recent payments, so they fall when the platform is quieter. After correcting for traffic, no window with enough data has two drifted features.
- **The alarm works.** In a drill where fraudsters halve their payments, the retraining rule fires two windows after the change. For larger changes it needs one window.

## What we track

| Area | Measure | Available |
| --- | --- | --- |
| Data drift | PSI of nine features against training, and an [Evidently report](../reports/monitoring/evidently_oot_report.html) | At once |
| Score drift | PSI of the fraud score | At once |
| Operations | Review rate, waiting time, backlog | At once |
| Performance | Precision, recall and false-block rate per window. AP over a rolling three windows | One window late |

Columns that grow with the calendar, such as `cust_hist_tx_count`, are left out. They always drift, because every customer has a longer history later in the data.

### Correcting drift for traffic

`prior_tx_count_24h` and `velocity_burst_score` depend on how many payments the platform handles. On training data we fit a straight line: a customer's average prior count is 0.21, plus 3.58 for each million payments in the previous 24 hours. The constant comes from payments made together in one session. When the observed average is within 25% of the line, both features are reported as a traffic change and do not count as drift. This holds in every OOT window with enough data.

### Comparing AP between windows

AP rises with the fraud rate. We reweight legitimate payments so that each window has the validation fraud rate of 0.0631%, and only then compare. One window holds about 250 frauds, too few to judge a 5% drop, so we pool three windows and use a bootstrap upper bound.

## When we act

| Level | Rule | Action |
| --- | --- | --- |
| **Retrain** | The 95% upper bound of rolling AP is below 95% of the validation AP (0.905) | Retrain on confirmed labels. Compare in shadow mode before promotion. |
| **Investigate** | Rolling AP is below 0.905 but not confirmed, or two features drift for two windows, or score PSI is above 0.20, or the false-block rate is above 1% | Check inputs and missed frauds. Prepare a candidate model. |
| **Operate** | Review rate above 5%, over 10% of cases past four hours, or a backlog that grows for three windows | Change staffing or thresholds. The model is not the problem. |
| **Info** | Counter features moved as traffic predicts | None. |

Drift and score rules need at least 1,000 payments in the window. The performance rule needs at least 20 confirmed frauds. The rules were revised after seeing the OOT stream, so OOT cannot prove how they behave on new data.

## Results by window

The performance columns show what is known at the start of the window, so they describe earlier payments.

| Steps | Payments | Highest PSI, other features | Score PSI | Review rate | Precision / recall, flagged | Raw AP | Rolling AP at equal fraud rate (upper bound) | Level |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 401–424 | 209,359 | 0.02 | 0.043 | 1.08% | pending / pending | pending | pending (pending) | operate |
| 425–448 | 17,118 | 0.02 | 0.047 | 2.23% | 0.114 / 0.990 | 0.945 | 0.920 (0.937) | info |
| 449–472 | 16,601 | 0.01 | 0.094 | 1.08% | 0.387 / 1.000 | 0.992 | 0.933 (0.948) | info |
| 473–496 | 25,549 | 0.01 | 0.066 | 1.59% | 0.582 / 1.000 | 0.993 | 0.940 (0.953) | info |
| 497–520 | 26,350 | 0.01 | 0.095 | 1.06% | 0.348 / 0.996 | 0.982 | 0.937 (0.953) | info |
| 521–544 | 59,283 | 0.01 | 0.103 | 1.07% | 0.485 / 1.000 | 0.992 | 0.942 (0.954) | info |
| 545–568 | 45,497 | 0.01 | 0.129 | 0.94% | 0.270 / 1.000 | 0.975 | 0.932 (0.946) | info |
| 569–592 | 45,713 | 0.02 | 0.103 | 1.32% | 0.371 / 1.000 | 0.990 | 0.943 (0.957) | info |
| 593–616 | 33,795 | 0.03 | 0.101 | 1.25% | 0.288 / 1.000 | 0.983 | 0.936 (0.949) | info |
| 617–640 | 11,729 | 0.02 | 0.118 | 0.94% | 0.362 / 1.000 | 0.979 | 0.918 (0.944) | info |
| 641–664 | 14,324 | 0.02 | 0.049 | 2.28% | 0.702 / 1.000 | 0.996 | 0.901 (0.936) | investigate |
| 665–688 | 36,519 | 0.02 | 0.128 | 0.94% | 0.430 / 1.000 | 0.985 | 0.876 (0.928) | investigate |
| 689–712 | 29,199 | 0.03 | 0.148 | 0.92% | 0.397 / 1.000 | 0.980 | 0.919 (0.937) | info |
| 713–736 | 4,474 | 0.64 | 0.233 | 1.41% | 0.492 / 0.996 | 0.987 | 0.917 (0.934) | investigate |
| 737–743 | 80 | 3.22 | 12.750 | 5.00% | 0.843 / 1.000 | 0.997 | 0.929 (0.945) | healthy |

Levels: 0 retrain, 3 investigate, 1 operate, 10 info, 1 healthy. Step 713 is marked for score drift in a window of 4,474 payments. The first window asks for more analysts because traffic is still high. The last window has 80 payments, so its values mean nothing, including the level "healthy".

![Performance over time](../reports/figures/m7_03_oot_performance.png)
![Share of cases past the time limit](../reports/figures/m7_04_oot_sla.png)

## Drill: fraudsters shrink their payments

The model relies on amount and balance. We simulated the obvious response. From step 569, each of the 1,926 later frauds moves only a share of its original amount. The real model scores them again. Everything else is unchanged.

| Fraud moves | Frauds flagged | Frauds blocked automatically | Lowest rolling AP | First retraining alert at step |
| --- | ---: | ---: | ---: | ---: |
| No change | 99.9% | 96.3% | 0.876 | none |
| 50% of the amount | 99.0% | 85.7% | 0.724 | 617 |
| 25% of the amount | 95.4% | 71.0% | 0.498 | 593 |
| 10% of the amount | 87.2% | 52.9% | 0.288 | 593 |

![Drill](../reports/figures/m7_05_adaptive_fraud_drill.png)

- **Most of these frauds still reach an analyst.** The device and customer history does not depend on the amount, so it keeps pointing at them.
- **Automatic blocking weakens.** With the block at 2% it still stops 86% when payments are halved. With the earlier 70% it stopped 57%. Analysts would carry more of the work, so staffing has to follow.
- Each fraud also steals less money, so the loss does not rise in the same proportion.
- A retrained model should include such cases, and should be tested on them before promotion.

## Reproduce

```bash
python -m src.monitoring.run_oot_monitoring   # about 45 seconds
```

Outputs: `reports/monitoring/oot_windows.json`, the [dashboard](../reports/monitoring/oot_dashboard.html) and the Evidently report. The app shows the same windows in the **Monitoring** tab.
