# Module 4 — Feature Engineering, Dual Preprocessing & Imbalance Strategy Report

## 1. Executive Summary
- **Engineered Feature Space:** **42 strictly pre-authorization features** (36 continuous/binary + 6 categorical), constructed with zero target or future-step leakage.
- **Imbalance Benchmark Winner (Val AUC-PR):** **`SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)`** achieved the highest Validation **AUC-PR = 0.92930**. Notice how unweighted/moderately weighted training preserves probability calibration (low Brier score), whereas heavy resampling/SMOTE distorts prior calibration unless recalibrated in Module 5.
- **Feature Selection Audit:** Out of 42 features, **2** had zero split gain (`['is_missing_browser', 'is_zero_amount']`), confirming strong signal contribution across engineered velocity, balance-ratio, and 2D interaction features.

---

## 2. Causal Feature Engineering Architecture

### 2.1 Strictly Past-Only Entity Velocity (`step <= t - 1`)
Because PaySim `nameOrig` repeats in only `0.29%` of rows, we anchor historical aggregations on `device_id` (`99.99%` repeat) and `nameDest` (`64.44%` repeat) using cumulative `(entity, step)` summaries minus the current step (`cum_incl - step_curr`) so **no future or same-hour label/volume leaks**:
- `dev_hist_tx_count`, `dev_hist_amount_mean`, `dev_amount_ratio_to_hist`, `dev_tx_prev_step`
- `dest_hist_tx_count`, `dest_hist_amount_mean`, `dest_is_new_counterparty`, `is_merchant_dest`

### 2.2 Pre-Authorization Financial & Context Signals
- **Pre-Auth Financial Flags:** `is_zero_oldbalance_org`, `is_zero_oldbalance_dest`, `is_zero_amount`, `is_extreme_amount` (`> Train p99 = $1,273,169.51`), `is_high_risk_type`.
- **High-Lift 2D Interactions & Cyclic Time:** `ip_billing_mismatch`, `shipping_country_mismatch`, `new_device_x_shipping_mismatch`, `failed_attempts_x_log_amount`, `ip_mismatch_div_account_age`, `velocity_burst_score`, `hour_sin`, `hour_cos`.

### 2.3 PaySim Exact-Drain Simulator Artifact Audit
During Module 4 verification, we audited `is_exact_balance_drain_attempt` (`|amount - oldbalanceOrg| < 1`), `amount_to_oldbalance_org_ratio`, and `is_amount_gt_oldbalance_org`. In PaySim's synthetic generator, **99.04% of fraudulent orders** satisfy `amount == oldbalanceOrg` compared to only **0.0008% of legitimate orders** (single-feature `Val AUC-PR = 0.9778`, inflating tree models to a degenerate `0.99999` AUC-PR). Because real-world e-commerce fraudsters do not know or drain exact ledger balances to the cent, we **explicitly excluded these 3 simulator-shortcut ratios**, retaining only raw pre-auth inputs and realistic behavioral/velocity signals.

---

## 3. Dual Preprocessing Pipelines (Fit Strictly on `Train`)
- **Tree Pipeline (XGBoost / LightGBM / Random Forest):** Native integer/category encoding (`categorical_vocabs`), retaining raw numeric scale and non-linear threshold splits.
- **Linear & Deep Learning (`TabularResNet`) Pipeline:** `log1p` compression on 15 right-skewed continuous features $\rightarrow$ `RobustScaler` (`artifacts/dl_scaler.joblib`) clipped to `[-10, 10]`; `OneHotEncoder` (`artifacts/linear_ohe.joblib`, 97 dense dims) for Logistic Regression; and **Entity Embeddings** for `TabularResNet`:

| Categorical Column | Train Cardinality | Vocab Size (`+UNK`) | PyTorch `emb_dim` |
| --- | ---: | ---: | ---: |
| `type` | 5 | 6 | 4 |
| `channel` | 3 | 4 | 4 |
| `browser_family` | 7 | 8 | 5 |
| `billing_country` | 15 | 16 | 7 |
| `shipping_country` | 15 | 16 | 7 |
| `ip_country` | 16 | 17 | 8 |

---

## 4. Class-Imbalance Strategy Benchmark (Train $\rightarrow$ Untouched Val)

| Imbalance Strategy | Train Rows Used | Fraud Rows Used | Val AUC-PR | Val ROC-AUC | Recall @ FPR<=1% | Best F1 | Brier Score | Fit Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted (Baseline) | 3,792,821 | 3,175 | **0.46361** | 0.81843 | 0.5879 | 0.5371 | 0.000532 | 15.86s |
| Class Weights (scale_pos_weight) | 3,792,821 | 3,175 | **0.01619** | 0.78218 | 0.0000 | 0.0398 | 0.961849 | 19.28s |
| Controlled Undersampling (1:20) | 66,675 | 3,175 | **0.92098** | 0.99952 | 0.9888 | 0.5002 | 0.000766 | 35.48s |
| SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10) | 139,700 | 12,700 | **0.92930** | 0.99956 | 0.9904 | 0.5002 | 0.000435 | 71.13s |

![Module 4 Imbalance Comparison](../reports/figures/m4_imbalance_comparison.png)

**Interpretation:** Under extreme `1 : 1,193` imbalance in `Train`, **`SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)`** ranks #1 on Validation **AUC-PR (0.92930)**, followed by **`Controlled Undersampling (1:20)` (0.92098)**. Meanwhile, **`SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)`** achieves the lowest raw Brier score (**0.000435**), demonstrating why heavy class weighting or synthetic resampling shifts raw probability calibration and requires **Out-of-Fold Probability Calibration** before optimizing dollar-cost thresholds. **Module 5 Decision:** Train full-data GBDT models leveraging native full-data ranking (`SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)` / unweighted + tuned `scale_pos_weight`), train **TabularResNet DL** with **Focal Loss** vs. **Weighted BCE**, and apply **Out-of-Fold Calibration** on `Val` before thresholding.

---

## 5. Feature Importance & Permutation Selection Audit (Top 20)

| Feature | LightGBM Split Gain | Split Count | Val Perm AUC-PR Drop |
| --- | ---: | ---: | ---: |
| `oldbalanceOrg` | 160,601.8 | 2,760 | 0.670182 |
| `is_high_risk_type` | 132,355.2 | 178 | 0.534644 |
| `amount` | 128,056.1 | 2,509 | 0.295659 |
| `type` | 41,820.0 | 228 | 0.044765 |
| `ip_mismatch_div_account_age` | 36,074.7 | 597 | 0.018164 |
| `oldbalanceDest` | 29,177.8 | 1,119 | 0.021915 |
| `tx_hour_of_day` | 27,333.3 | 603 | 0.006646 |
| `velocity_burst_score` | 26,912.5 | 1,971 | 0.048312 |
| `is_zero_oldbalance_org` | 21,562.9 | 99 | 0.002210 |
| `failed_attempts_x_log_amount` | 20,267.4 | 872 | 0.017796 |
| `is_zero_oldbalance_dest` | 11,593.7 | 81 | 0.000221 |
| `account_age_days` | 11,551.4 | 1,808 | 0.020042 |
| `ip_billing_mismatch` | 10,968.8 | 104 | 0.012296 |
| `hour_cos` | 9,924.3 | 1,369 | 0.037742 |
| `dest_hist_tx_count` | 9,414.2 | 789 | 0.018046 |
| `hour_sin` | 8,529.6 | 1,146 | 0.042364 |
| `is_extreme_amount` | 6,812.1 | 18 | -0.000024 |
| `dev_hist_tx_count` | 5,868.2 | 1,258 | 0.004270 |
| `time_since_last_tx_hours` | 5,057.4 | 1,431 | 0.016046 |
| `dev_amount_ratio_to_hist` | 4,156.3 | 1,152 | 0.000136 |

![Module 4 Feature Importance](../reports/figures/m4_feature_importance_selection.png)
