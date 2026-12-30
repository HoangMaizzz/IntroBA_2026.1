# Feature engineering and class imbalance

## 1. Summary

- We built 49 candidate features and kept 49. Each one is known before the payment is approved. The [leakage checklist](feature_leakage_checklist.md) gives the reason for each.
- Best way to handle the imbalance: **Unweighted (Baseline)**, with an average precision (AP) of 0.9450.
- These choices use the training period only. Models are fitted on steps 1 to 240 and compared on steps 241 to 280. Validation is not read here, so it stays clean for calibration and thresholds.

## 2. Features by group

| Group | Features | Question they answer |
| --- | --- | --- |
| Customer history | `cust_hist_tx_count`, `cust_hist_amount_mean`, `cust_amount_ratio_to_hist`, `is_first_customer_tx`, `account_age_days` | Is this payment normal for this customer? |
| Device | `is_new_device`, `device_age_hours`, `dev_other_customers`, `dev_hist_tx_count`, `dev_hist_amount_mean`, `dev_amount_ratio_to_hist`, `dev_tx_prev_step` | Is the device new, and do other customers use it? |
| Recipient | `dest_hist_tx_count`, `dest_hist_amount_mean`, `dest_is_new_counterparty`, `is_merchant_dest` | Has the recipient been paid before? |
| Address and location | `ip_billing_mismatch`, `shipping_country_mismatch`, `new_device_x_shipping_mismatch`, `ip_mismatch_div_account_age` | Do the countries agree? |
| Payment | `amount`, `type`, `is_high_risk_type`, `is_extreme_amount`, `oldbalanceOrg`, `oldbalanceDest` and their zero flags | How large is the payment, and of what kind? |
| Time and pace | `hour_sin`, `hour_cos`, `prior_tx_count_1h`, `prior_tx_count_24h`, `time_since_last_tx_hours`, `failed_payment_attempts_24h`, `velocity_burst_score` | Is the customer paying at an unusual pace or hour? |

**History uses the past only.** Totals for a customer, device or recipient stop at the hour before the payment. `prior_tx_count_1h` also counts earlier payments in the same session. A ratio to past spending is 1 when there is no history, because there is nothing to compare with.

**One PaySim shortcut is left out.** In PaySim, 99% of frauds move exactly the whole balance, against 0.0008% of legitimate payments. A flag for that rule alone reaches an AP of 0.9999. It describes how the simulator was written, not how fraud works, so we excluded it and the two ratios that encode it.

## 3. Encoding and scaling

- **Tree models** read integer-coded categories and unscaled numbers.
- **Logistic regression and the network** use `log1p` on 21 skewed features, then robust scaling fitted on train and clipped to -10 to 10.
- **Categories** are one-hot encoded for logistic regression. The network learns an embedding for each one:

| Category | Values in train | Embedding size |
| --- | ---: | ---: |
| `type` | 5 | 4 |
| `channel` | 3 | 4 |
| `browser_family` | 7 | 5 |
| `billing_country` | 15 | 7 |
| `shipping_country` | 15 | 7 |
| `ip_country` | 16 | 8 |

## 4. Handling the imbalance

The fraud rate in the tuning window is 0.0757%. All four strategies use the same LightGBM settings, the same early-stopping rule and the same tuning window.

| Strategy | Training rows | AP | Recall at 1% FPR | Brier score | Mean score | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted (Baseline) | 3,190,681 | 0.9450 | 0.9934 | 0.000143 | 0.00062 | 638 |
| Class Weights (scale_pos_weight) | 3,190,681 | 0.9406 | 0.9912 | 0.000153 | 0.00085 | 118 |
| Controlled Undersampling (1:20) | 57,099 | 0.9245 | 0.9890 | 0.000550 | 0.00217 | 15 |
| SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10) | 119,636 | 0.9270 | 0.9912 | 0.000368 | 0.00159 | 22 |

![Comparison of imbalance strategies](../reports/figures/m4_imbalance_comparison.png)

Weights and resampling change the mean score, so raw scores are not probabilities. Every model is calibrated on validation before a threshold is chosen.

An earlier version of this table gave wrong conclusions because of two training defects. Early stopping followed log-loss instead of AP, and leaves with only legitimate rows received extreme values. Both are fixed for every strategy.

This table covers LightGBM only. [The imbalance matrix](imbalance_matrix.md) repeats the comparison for six models and six strategies. The best strategy depends on the model: a single tree and a random forest need help with the imbalance, while boosted trees, logistic regression and the network are as good or better without it.

## 5. Feature selection

A feature is a candidate for removal only if the model never gains from it and shuffling it does not lower AP. We then retrain without the candidates and accept the change if AP falls by less than 0.002.

- Removed: none.
- AP before 0.9450, after 0.9425.

| Feature | Split gain | AP lost when shuffled |
| --- | ---: | ---: |
| `oldbalanceOrg` | 83,516 | 0.5275 |
| `is_high_risk_type` | 58,158 | 0.1728 |
| `amount` | 49,489 | 0.3210 |
| `tx_hour_of_day` | 26,471 | 0.0068 |
| `type` | 22,036 | 0.0685 |
| `device_age_hours` | 19,355 | 0.0182 |
| `time_since_last_tx_hours` | 16,133 | 0.0436 |
| `oldbalanceDest` | 10,732 | 0.0388 |
| `cust_amount_ratio_to_hist` | 9,559 | 0.0010 |
| `dev_other_customers` | 9,220 | 0.0026 |
| `is_zero_oldbalance_org` | 8,861 | 0.0010 |
| `cust_hist_tx_count` | 8,393 | 0.0071 |
| `account_age_days` | 5,654 | 0.0044 |
| `dest_hist_tx_count` | 5,432 | 0.0192 |
| `failed_attempts_x_log_amount` | 4,115 | 0.0010 |
| `hour_sin` | 4,014 | 0.0027 |
| `cust_hist_amount_mean` | 3,615 | 0.0010 |
| `ip_to_billing_distance_km` | 3,486 | -0.0004 |
| `velocity_burst_score` | 2,772 | 0.0059 |
| `dest_hist_amount_mean` | 2,535 | 0.0035 |

![Feature importance](../reports/figures/m4_feature_importance_selection.png)

Importance describes this model on simulated data. It does not show what causes fraud.
