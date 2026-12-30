# Exploratory data analysis

6,362,620 payments over 743 hours, 30 columns. 8,213 payments are fraud, or 0.129%. Eleven columns come from PaySim and 19 are [synthetic](synthetic_data_design.md).

---

<!-- P2:EDA-QUESTIONS:START -->
## EDA Questions (Task 7)

The EDA starts from four questions, each tied to a node of the KPI tree (`docs/business/kpi_tree.md`). Every finding in the log at the end of this report answers one of them.

| # | KPI node | Question | Findings |
|---|---|---|---|
| **Q1** | D1 missed fraud loss | Where is fraud concentrated by transaction type and by amount, counted both in cases and in money? | F01, F02, F11 |
| **Q2** | D1, L1 drift | How do the fraud rate and traffic change over time, and is there a change of regime? | F04, F05, F12 |
| **Q3** | D3 false-decline friction (and D2 review cost) | Which signals separate fraud without blocking more genuine customers, and does the existing rule already do this? | F06, F10 |
| **Q4** | Data quality and leakage | Are there data errors, or fields only known after the payment, that would make the model look better than it is? | F03, F07, F08, F09 |

Formal tests for Q1 and Q2 are in `reports/eda_tests.json` (H-a, H-b, H-c). The RFM analysis for Q3 is in `docs/rfm_analysis.md`.
<!-- P2:EDA-QUESTIONS:END -->


## Summary

| What we found | What we did about it |
| --- | --- |
| Fraud is 1 payment in 775, but 1.05% of the money. | Compare models by average precision, and choose thresholds by cost in USD. |
| All fraud is in TRANSFER and CASH_OUT. | Report results for these two types as well. |
| 99% of frauds come in pairs: a TRANSFER and a CASH_OUT of the same amount in the same hour. | The synthetic columns treat each pair as one attack on one customer. |
| Frauds stay near 11 an hour, day and night and all month. Legitimate traffic does not. | Do not block by hour. Split the data by time and keep the last period for monitoring. |
| Balances after the payment almost reveal the label. | Exclude them. They do not exist yet when the payment is approved. |
| No synthetic column is strong alone. The best one has a ROC-AUC of 0.72. | Use a model that combines signals, not single rules. |

## 1. Data quality

- **Duplicates:** 0 exact duplicates.
- **Missing values:** the IP location is missing in 86,669 rows (1.36%) and the browser in 60,379 (0.95%).
- **Error values:** account age is -1 in 5,064 rows and the IP distance is -999 in 4,350.
- **Spelling:** 25,553 rows write the channel with other capitals or spaces.
- **Zero amounts:** 16 payments have an amount of 0, and 16 of them are fraud. Deleting them as invalid would delete real fraud examples, so we keep them.

![Data quality](../reports/figures/eda_01_data_quality_missing_invalid.png)

## 2. Where the fraud and the money are

| Type | Payments | Frauds | Fraud rate | Fraud amount, USD |
| --- | ---: | ---: | ---: | ---: |
| CASH_OUT | 2,237,500 | 4,116 | 0.184% | 5.99 billion |
| PAYMENT | 2,151,495 | 0 | 0.000% | 0 |
| CASH_IN | 1,399,284 | 0 | 0.000% | 0 |
| TRANSFER | 532,909 | 4,097 | 0.769% | 6.07 billion |
| DEBIT | 41,432 | 0 | 0.000% | 0 |

- The two risky types have almost the same number of frauds, but the rate is 4.2 times higher for TRANSFER.
- The other three types are 56% of payments and have no fraud. A model that only learns the type already looks good, so section 4 also measures each signal inside the two risky types.
- The median fraud is 441,423 USD and the mean is 1,467,967. One missed large fraud costs more than thousands of reviews at 4 USD. This is why thresholds are chosen by cost in USD and every review case shows its expected loss.

![Imbalance and exposure](../reports/figures/eda_02_imbalance_and_type_exposure.png)

## 3. Distributions and outliers

| Column | Valid | Median | Mean | 95th percentile | 99th percentile | Maximum | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `amount` | 100.00% | 74,871.94 | 179,861.90 | 518,634.20 | 1,615,979.47 | 92,445,516.64 | 31.0 |
| `oldbalanceOrg` | 100.00% | 14,208.00 | 833,883.10 | 5,823,702.28 | 16,027,256.13 | 59,585,040.37 | 5.2 |
| `newbalanceOrig` | 100.00% | 0.00 | 855,113.67 | 5,980,262.34 | 16,176,160.56 | 49,585,040.37 | 5.2 |
| `oldbalanceDest` | 100.00% | 132,705.67 | 1,100,701.67 | 5,147,229.71 | 12,371,819.15 | 356,015,889.35 | 19.9 |
| `newbalanceDest` | 100.00% | 214,661.44 | 1,224,996.40 | 5,515,715.90 | 13,137,866.94 | 356,179,278.92 | 19.4 |
| `account_age_days` | 99.92% | 261.69 | 416.44 | 1,371.71 | 2,500.00 | 2,500.00 | 2.4 |
| `ip_to_billing_distance_km` | 98.57% | 28.70 | 416.67 | 318.45 | 13,084.88 | 18,231.04 | 5.8 |
| `failed_payment_attempts_24h` | 100.00% | 0.00 | 0.18 | 1.00 | 2.00 | 8.00 | 3.0 |
| `prior_tx_count_1h` | 100.00% | 0.00 | 0.31 | 2.00 | 3.00 | 12.00 | 2.5 |
| `prior_tx_count_24h` | 100.00% | 1.00 | 1.51 | 5.00 | 8.00 | 27.00 | 2.0 |
| `device_age_hours` | 100.00% | 174.00 | 181.75 | 395.00 | 606.00 | 728.00 | 0.6 |
| `time_since_last_tx_hours` | 100.00% | 16.00 | 175.53 | 2,160.00 | 2,160.00 | 2,160.00 | 3.4 |
| `tx_hour_of_day` | 100.00% | 16.00 | 15.32 | 22.00 | 23.00 | 23.00 | -0.6 |

Most columns have a long right tail. We checked whether the tail is an error or a signal. The table shows the fraud rate divided by the average rate:

| Column | Below 95th percentile | 95th to 99th | Above 99th |
| --- | ---: | ---: | ---: |
| `amount` | 0.57x | 5.58x | 23.97x |
| `oldbalanceOrg` | 0.97x | 1.71x | 0.93x |
| `ip_to_billing_distance_km` | 0.80x | 4.78x | 5.25x |
| `failed_payment_attempts_24h` | 0.77x | 1.70x | 27.45x |

- **Large amounts are a signal.** The top 1% has 24.0 times the average fraud rate. Cleaning keeps every outlier.
- **The sender balance is not monotonic.** The fraud rate is 1.7 times the average between the 95th and 99th percentile and only 0.9 times above it. A linear model cannot follow that shape. Trees and a network can.
- **Linear and neural models need compressed inputs.** They get a log transform and robust scaling.

![Distributions](../reports/figures/eda_03_univariate_distributions_skew.png)

## 4. Signals that separate fraud

### 4.1 One signal at a time

| Column | Group | Share of payments | Fraud rate | Lift |
| --- | --- | ---: | ---: | ---: |
| `channel_clean` | mobile_app | 36.5% | 0.118% | 0.91x |
| `channel_clean` | mobile_web | 19.6% | 0.118% | 0.91x |
| `channel_clean` | web | 43.9% | 0.143% | 1.11x |
| `browser_family` | Chrome | 43.9% | 0.124% | 0.96x |
| `browser_family` | Edge | 5.3% | 0.115% | 0.89x |
| `browser_family` | Firefox | 2.6% | 0.136% | 1.05x |
| `browser_family` | MISSING | 0.9% | 0.118% | 0.91x |
| `browser_family` | MobileWebView | 36.5% | 0.118% | 0.91x |
| `browser_family` | Other_Headless | 2.5% | 0.448% | 3.47x |
| `browser_family` | Safari | 8.4% | 0.117% | 0.91x |
| `is_new_device` | 0_known_device | 92.0% | 0.093% | 0.72x |
| `is_new_device` | 1_new_device | 8.0% | 0.540% | 4.18x |
| `shipping_billing_mismatch` | 0_match | 88.6% | 0.101% | 0.78x |
| `shipping_billing_mismatch` | 1_mismatch | 11.4% | 0.348% | 2.70x |
| `ip_billing_mismatch` | 0_match | 94.5% | 0.103% | 0.80x |
| `ip_billing_mismatch` | 1_mismatch | 4.2% | 0.728% | 5.64x |
| `ip_billing_mismatch` | MISSING | 1.4% | 0.108% | 0.84x |
| `account_age_bucket` | 0-7d | 0.6% | 0.176% | 1.36x |
| `account_age_bucket` | 7-30d | 4.3% | 0.405% | 3.14x |
| `account_age_bucket` | 30-90d | 11.1% | 0.223% | 1.73x |
| `account_age_bucket` | 90-365d | 46.8% | 0.105% | 0.81x |
| `account_age_bucket` | >365d | 37.1% | 0.099% | 0.77x |
| `failed_attempts_bucket` | 0 | 85.0% | 0.099% | 0.77x |
| `failed_attempts_bucket` | 1 | 12.8% | 0.156% | 1.21x |
| `failed_attempts_bucket` | 2-3 | 2.2% | 0.870% | 6.74x |
| `failed_attempts_bucket` | >=4 | 0.1% | 9.771% | 75.70x |
| `ip_distance_bucket` | 0-50km | 69.3% | 0.103% | 0.80x |
| `ip_distance_bucket` | 50-300km | 24.2% | 0.101% | 0.79x |
| `ip_distance_bucket` | 300-2000km | 1.3% | 0.317% | 2.46x |
| `ip_distance_bucket` | >2000km | 3.8% | 0.722% | 5.59x |
| `prior_tx_1h_bucket` | 0 | 76.7% | 0.083% | 0.64x |
| `prior_tx_1h_bucket` | 1 | 17.2% | 0.372% | 2.88x |
| `prior_tx_1h_bucket` | >=2 | 6.1% | 0.030% | 0.23x |

A new device has 4.2 times the average fraud rate, but 99.5% of payments from a new device are still legitimate. The same holds for every signal here. Blocking on one of them would mostly hit honest customers.

![Lift of single signals](../reports/figures/eda_04_bivariate_risk_lift.png)

### 4.2 Strength of each column alone

| Column | Origin | ROC-AUC, all payments | Information value | ROC-AUC inside TRANSFER and CASH_OUT |
| --- | --- | ---: | ---: | ---: |
| `oldbalanceOrg` | PaySim | 0.811 | 2.017 | 0.928 |
| `amount` | PaySim | 0.789 | 1.288 | 0.683 |
| `device_age_hours` | synthetic | 0.716 | 1.302 | 0.715 |
| `is_merchant_dest` | PaySim | 0.669 | 3.051 | constant |
| `oldbalanceDest` | PaySim | 0.633 | 0.270 | 0.786 |
| `is_new_device` | synthetic | 0.628 | 0.451 | 0.628 |
| `prior_tx_count_1h` | synthetic | 0.624 | 0.535 | 0.623 |
| `is_night_tx` | PaySim | 0.613 | 0.658 | 0.617 |
| `failed_payment_attempts_24h` | synthetic | 0.609 | 0.515 | 0.608 |
| `account_age_days` | synthetic | 0.599 | 0.211 | 0.599 |
| `ip_billing_mismatch` | synthetic | 0.598 | 0.385 | 0.598 |
| `time_since_last_tx_hours` | synthetic | 0.597 | 0.570 | 0.596 |
| `shipping_billing_mismatch` | synthetic | 0.597 | 0.239 | 0.597 |
| `ip_to_billing_distance_km` | synthetic | 0.592 | 0.227 | 0.592 |
| `prior_tx_count_24h` | synthetic | 0.561 | 0.225 | 0.563 |

The balance and the amount from PaySim are the strongest columns. The synthetic ones are weaker, as planned. Their strength comes from our assumptions, so these lifts test the system. They are not findings about real fraud.

### 4.3 Two signals together

- A new device alone has a lift of 3.2, another address alone 1.9, and both together 12.0.
- Payments above 500,000 have a lift of 6.8 without failed attempts and 401.8 with four or more. Below 10,000, four failed attempts give only 16.8.

Risk grows when signals meet, so we added interaction features such as `new_device_x_shipping_mismatch`.

![Two signals at a time](../reports/figures/eda_05_feature_interactions_heatmap.png)

### 4.4 How attacks look

8,153 of 8,213 frauds share their hour and amount with a fraud of the other type. The money is moved, then taken out. This is a fact of PaySim. An earlier version of our synthetic data missed it and gave the two halves of one attack to two different customers.

In the synthetic layer, some attackers reuse a device on several accounts:

| Customers on the device in the month | Payments | Frauds | Fraud rate | Lift |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6,167,649 | 5,595 | 0.091% | 0.70x |
| 2 | 113,196 | 183 | 0.162% | 1.25x |
| 3-4 | 73,469 | 517 | 0.704% | 5.45x |
| 5 or more | 8,306 | 1,918 | 23.092% | 178.89x |

Families and offices also share devices, so sharing alone is not proof. The feature `dev_other_customers` counts only customers seen before the payment.

![Attack structure](../reports/figures/eda_09_attack_structure.png)

## 5. Leakage

- **Balances after the payment.** The gap between the old balance, the amount and the new balance ranks fraud with a ROC-AUC of 0.889 alone. These balances exist only after the payment, so `newbalanceOrig` and `newbalanceDest` are excluded.
- **The old rule.** `isFlaggedFraud` catches 16 of 8,213 frauds. It is excluded too.
- **A PaySim shortcut.** Almost every fraud moves exactly the whole balance. We do not build a feature from that. See the [feature report](feature_engineering_report.md).
- **Synthetic columns.** Generation stops if one of them alone passes a ROC-AUC limit. The highest is `device_age_hours` at 0.716.

![Leakage check](../reports/figures/eda_06_leakage_and_signal_audit.png)

## 6. Correlation and encoding

Pairs with a rank correlation of 0.8 or more:

| Column | Column | Spearman |
| --- | --- | ---: |
| `oldbalanceDest` | `newbalanceDest` | 0.93 |

Tree models are not harmed by such pairs. For the linear model they make single coefficients unreliable, so we do not read them.

The network learns an embedding for each category:

| Category | Values | Embedding size |
| --- | ---: | ---: |
| `type` | 5 | 4 |
| `channel_cleaned` | 3 | 4 |
| `browser_family` | 6 | 4 |
| `billing_country` | 15 | 7 |
| `shipping_country` | 15 | 7 |
| `ip_country` | 15 | 7 |

![Correlation](../reports/figures/eda_07_correlation_matrix.png)

## 7. Time

![Payments and frauds over time](../reports/figures/eda_08_temporal_dynamics_and_splits.png)

- **Over the month.** Traffic falls from 14,468 to 1,678 payments an hour after step 400. Frauds stay at about 11 an hour. The fraud rate therefore rises from 0.077% to 0.649%, although fraudsters did not change.
- **Over the day.** Each hour of the day has between 274 and 375 frauds in total. Midnight to 6 am has 1.8% of payments and 24% of frauds. The night looks risky because honest customers sleep. PaySim does not model that attackers might prefer some hours.

### Why the split is by time

| Split | Steps | Payments | Frauds | Fraud rate |
| --- | --- | ---: | ---: | ---: |
| Train | 1 to 280 | 3,792,821 | 3,175 | 0.084% |
| Validation | 281 to 340 | 992,823 | 626 | 0.063% |
| Test | 341 to 400 | 1,001,386 | 676 | 0.068% |
| Out-of-time | 401 to 743 | 575,590 | 3,736 | 0.649% |

A random split would mix past and future payments of one customer. A plain 70/15/15 split by time would put both traffic levels in the test period, with a fraud rate of 0.059% on validation and 0.420% on test, so thresholds would be tested on another situation than they were chosen for. We end the test at step 400 and keep the rest as an out-of-time stream for monitoring.

### Do the inputs drift?

Population stability index against train. Below 0.1 is stable.

| Column | Validation | Test | Out-of-time |
| --- | ---: | ---: | ---: |
| `amount` | 0.0192 | 0.0160 | 0.0023 |
| `oldbalanceOrg` | 0.0015 | 0.0009 | 0.0033 |
| `ip_to_billing_distance_km` | 0.0001 | 0.0001 | 0.0001 |
| `account_age_days` | 0.0017 | 0.0035 | 0.0090 |
| `failed_payment_attempts_24h` | 0.0000 | 0.0000 | 0.0000 |
| `prior_tx_count_24h` | 0.0039 | 0.0036 | 0.2730 |
| `device_age_hours` | 2.0783 | 2.4579 | 3.5195 |

Two kinds of column behave differently:

- **What a payment looks like is stable.** Amount, balance, location and account age stay at or below 0.019.
- **Columns that count or measure the past move by themselves:** `device_age_hours` (3.52), `prior_tx_count_24h` (0.27). Customers pay less often when traffic falls, and a device can only be old once the month has gone on. This is not a change in behaviour. The features therefore cap device age at one week, and monitoring corrects payment counts for traffic.

### Who can we follow over time?

| Id | Different values | Payments whose id appears more than once |
| --- | ---: | ---: |
| `nameOrig` | 6,353,307 | 0.3% |
| `nameDest` | 2,722,362 | 64.4% |
| `device_id` | 966,555 | 95.2% |
| `customer_id` | 472,062 | 100.0% |

PaySim senders almost never return, so their history is empty. Recipients do return. Customer and device history exist only because we added a customer layer.

## 8. Limits

- PaySim has no fraud in card payments, no fraud above 10,000,000 USD and no attackers who adapt.
- Synthetic columns follow our assumptions, listed with their sources in the [design document](synthetic_data_design.md).
- With millions of rows almost every difference is statistically significant, so we judge by the size of the effect. The [tests](../reports/eda_tests.json) report both.

---

<!-- P2:FINDING-LOG:START -->
## Finding Log (Task 7)

Generated by `python -m src.eda.finding_log` from the raw PaySim CSV, `reports/eda_tests.json` and `reports/rfm_summary.json`. The same rows are in `reports/eda_findings.csv`. The v3 refresh also reads fraud value and hourly volume from the validation and test cleaned splits.

| ID | Q | Fact (with denominator) | Data-quality issue | Business meaning | Open question | Next action |
|---|---|---|---|---|---|---|
| F01 | Q1 | All 8,213 frauds are TRANSFER (4,097/532,909 = 0.7688%) or CASH_OUT (4,116/2,237,500 = 0.1840%). CASH_IN, DEBIT, PAYMENT (3,592,211/6,362,620 = 56.46% of rows) have 0 fraud. H-a: TRANSFER rate is 4.18x CASH_OUT (Cramer's V 0.0424, reports/eda_tests.json). | PaySim only simulates fraud on two mobile-money rails; card or checkout fraud on PAYMENT does not exist in this data. | Review capacity should go to TRANSFER and CASH_OUT, with TRANSFER weighted more per transaction. | Would a real checkout see fraud on ordinary card payments, which here are always clean? | Report metrics overall and within TRANSFER + CASH_OUT; list the PAYMENT gap under Limitations. |
| F02 | Q1 | Fraud is 0.1291% of transactions but 1.05% of money (12,056,415,428/1,144,392,944,760). H-b: median fraud 441,423 vs legit 74,685 (r = +0.5798). Top 1% of amounts (> 1,615,979, n = 63,627) hold 1,969 frauds, 23.97x the average rate. | Amount is extremely right-skewed; the review cost (4 USD) and false-decline cost (15 USD) are tiny next to it. | Missed fraud dominates the cost, so thresholds are chosen by cost and each review case shows its expected loss (probability x amount). | Do the thresholds still hold if amounts are scaled to typical e-commerce order values? | Keep high-amount outliers (they are signal); pass to P4 for the cost sensitivity with an amount cap (task 13). |
| F03 | Q4 | The largest fraud amount is 10,000,000 and 287/8,213 frauds (3.49%) sit exactly at it. | Simulator cap: fraud never goes above 10,000,000, while 2,443 legit transactions do (largest 92,445,517). | A model can learn 'amount = 10M means fraud', which would not transfer to real data. | How much of the model's recall on large frauds comes from this cap? | Flag to P3 for the leakage checklist (task 18); mention in Limitations. |
| F04 | Q2 | Steps 1-400: 14,468 tx and 11.19 frauds per hour. Steps 401-743: 1,678 tx and 10.89 frauds per hour. H-c: fraud rate 0.0774% -> 0.6491% (8.39x, Cramer's V 0.0457). | Legitimate traffic collapses after step 400 while fraud keeps its pace: a simulator change, not a market event. | Thresholds tuned on the first period will see a much higher fraud share later; the review queue fills faster. | Does the 5% review cap still hold on steps 401-743? | Keep the time split (train 1-280, val 281-340, test 341-400) and use 401-743 for monitoring (task 14). |
| F05 | Q2 | Hours 0-5 (step mod 24) hold 112,605/6,362,620 = 1.77% of transactions but 1,996/8,213 = 24.3% of fraud. | PaySim almost stops legitimate traffic at night while fraud continues: partly a simulator artefact. | Night is a strong risk signal here, but blocking on time alone would hit genuine night shoppers. | Would night still be this risky on a platform with real 24-hour traffic? | Use hour of day only as a model feature, never as a stand-alone block rule. |
| F06 | Q3 | The existing rule isFlaggedFraud flags 16 transactions and catches 16/8,213 frauds (0.19%). Used as the only control on the test split (steps 341-400), it would cost 1,155,529,633 USD (1/676 frauds blocked). The deployed model costs 41,756 USD on the same split (reports/cost_champion_v3.json). | The rule is described as flagging transfers above 200,000, yet it fired only on these few rows. | The current rule protects close to nothing, so the approve-everything baseline is the realistic comparison. | Are there other existing controls (limits, velocity rules) not visible in PaySim? | Fill in the 'beats the legacy rule' line of the CRISP-DM evaluation gate; drop isFlaggedFraud from features. |
| F07 | Q4 | amount = oldbalanceOrg (within 1) for 8,034/8,213 = 97.82% of frauds vs 81/6,354,407 = 0.0013% of legit. | Simulator shortcut: PaySim fraud always empties the account to the cent. | A feature built on it gives near-perfect scores that would not exist in real payments. | Does the model rebuild this shortcut from amount and oldbalanceOrg anyway (top SHAP features)? | Keep the 3 shortcut features excluded; P3 tests a no-balance model in the ablation (task 11). |
| F08 | Q4 | The post-payment field \|newbalanceOrig + amount - oldbalanceOrg\| alone reaches ROC-AUC 0.9061 on all 6,362,620 rows (fraud rows have the smaller error). Sender balances do not add up in 5,000,784/6,362,620 = 78.60% of rows. | newbalanceOrig and newbalanceDest are only known after the payment settles (leakage), and balances are often inconsistent. | A model using them would look strong offline and fail at checkout, where these fields do not exist yet. | Would a real gateway even know the sender's balance before the payment (oldbalanceOrg)? | Exclude newbalance* from features (done in cleaning); mark oldbalance* as 'needs attention' in the leakage checklist. |
| F09 | Q4 | 16 transactions have amount <= 0 and 16/16 of them are fraud. Merchant recipients (M*): 2,151,495 transactions, 0 fraud, 0 with a non-zero recipient balance. | Zero-amount fraud rows are a simulator artefact; merchant balances are never recorded. | Dropping 'invalid' zero-amount rows during cleaning would delete real fraud examples. | How would a real system log a 0-value authorisation? | Keep amount <= 0 rows with a flag (cleaning); keep the merchant flag as a feature. |
| F10 | Q3 | Senders (nameOrig) repeat in 0.29% of rows, recipients (nameDest) in 64.44%. RFM on recipients: one-shot high-value recipients have a fraud rate 776.48x the train average, but 'one-shot' is only known afterwards. The real-time version (new recipient AND amount above the train M5 cutoff) flags 0.15% of validation transactions and covers 8.95% of fraud cases and 42.29% of fraud amount (reports/rfm_summary.json). | Sender IDs are almost unique, so sender history cannot be built from PaySim. | Recipient history is the usable behaviour signal: first payments to a new recipient with a large amount deserve review. | Do the model's counterparty features already capture this, or does the rule add something? | Share with P3 (dest_is_new_counterparty, dest_hist_* features); offer the rule to Fraud Ops as an explainable check. |
| F11 | Q1 | The largest 5% of 676 confirmed fraud cases hold 29.21% of fraudulent amount in the in-regime test split. | Amounts reflect the simulator. The denominator is confirmed fraud only. | Case count and financial exposure can favor different review priorities. | Will prioritizing expected losses save more USD for the same analyst hours? | Compare case recall and value recall at equal review capacity. |
| F12 | Q2 | Test has 16,690 transactions/hour on average, 37,843 at p95 and 44,787 at the peak across 60 hours. | PaySim gives hourly steps, without within-hour arrival times. | Queue assessment should carry unresolved review candidates across hours. | How often does an hourly arrival peak exhaust review slots? | Simulate the queue with a staffing curve and an SLA fallback. |
<!-- P2:FINDING-LOG:END -->
