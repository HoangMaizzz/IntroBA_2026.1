# Module 4 — Feature Engineering, Dual Preprocessing & Imbalance Strategy Report (`v2`)

## 1. Executive Summary
- **Engineered Feature Space:** **43 candidate pre-authorization features** evaluated -> **42 active features** (36 numeric/binary + 6 categorical; see [Feature Leakage Checklist](feature_leakage_checklist.md)).
- **Imbalance Benchmark Winner (Val AUC-PR):** **`SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)`** achieved the highest Validation **AUC-PR = 0.87251** (`Controlled Undersampling (1:20)` = `0.85838`).
- **Why Brier Score vs. Mean Predicted Probability Differ (Resolving Calibration Nuance):** Actual Validation fraud prevalence is **0.00063 (`0.0631%`)**. **`Unweighted (Baseline)`** matches this empirical prior most closely (`mean_pred_prob = 0.00150`), whereas **`Unweighted (Baseline)`** achieves the lowest raw Brier score (`0.000457`) partly because Brier decomposes into *Calibration + Refinement* (a slightly stronger ranker with small refinement gain can post a marginally lower MSE even when `mean_pred_prob` shifts away from `0.00063`, while heavy class weights / oversampling strongly inflate `mean_pred_prob`). Therefore, Module 5 applies **5-fold OOF Probability Calibration on Val** across *every* candidate model before thresholding.
- **Zero-Gain Pruning Audit (`Việc 18`):** Zero/non-positive candidates = `['is_zero_amount']`; Val AUC-PR before = `0.87251`, after = `0.87251` (`delta = +0.00000`, `keep_pruned = True`, pruned = `['is_zero_amount']`).

---

## 2. Causal Feature Engineering Architecture

### 2.1 Strictly Past-Only Entity Velocity (`step <= t - 1`)
Because PaySim sender IDs (`nameOrig`) repeat in only **`0.29%`** of rows, sender-based velocity is nearly non-existent (`99.7%` cold-start). We therefore anchor historical aggregations on **`device_id` (`92.83%` repeat in `v2`)** and **`nameDest` (`64.44%` repeat)** using cumulative `(entity, step)` summaries minus the current step (`cum_incl - step_curr`) so no same-hour or future step leaks (`customer_id` is dropped after cleaning):
- `dev_hist_tx_count`, `dev_hist_amount_mean`, `dev_amount_ratio_to_hist`, `dev_tx_prev_step`
- `dest_hist_tx_count`, `dest_hist_amount_mean`, `dest_is_new_counterparty`, `is_merchant_dest`

### 2.2 Pre-Authorization Financial, Missingness & Context Signals
- **Pre-Auth Financial & Missingness Flags:** `is_zero_oldbalance_org`, `is_zero_oldbalance_dest`, `is_zero_amount`, `is_extreme_amount` (`> Train p99 = $1,273,169.51`), `is_high_risk_type`, `is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`, `is_first_customer_tx` (`7.75%` first customer transactions).
- **High-Lift 2D Interactions & Cyclic Time:** `ip_billing_mismatch`, `shipping_country_mismatch`, `new_device_x_shipping_mismatch`, `failed_attempts_x_log_amount`, `ip_mismatch_div_account_age`, `velocity_burst_score`, `hour_sin`, `hour_cos`.

### 2.3 PaySim Exact-Drain Simulator Artifact Exclusion
We explicitly exclude `is_exact_balance_drain_attempt`, `amount_to_oldbalance_org_ratio`, and `is_amount_gt_oldbalance_org` because PaySim hard-codes `amount == oldbalanceOrg` on 99.04% of frauds vs. 0.0008% of legit rows (`AUC-PR = 0.99999` shortcut). All remaining features are audited in [docs/feature_leakage_checklist.md](feature_leakage_checklist.md).

---

## 3. Dual Preprocessing Pipelines (Fit Strictly on `Train`)
- **Tree Pipeline (XGBoost / LightGBM / Random Forest / Shallow DT):** Native integer/category encoding (`categorical_vocabs`).
- **Linear & Deep Learning (`TabularResNet`) Pipeline:** `log1p` compression on 15 right-skewed continuous features -> `RobustScaler` (`artifacts/dl_scaler.joblib`) clipped to `[-10, 10]`; `OneHotEncoder` (`artifacts/linear_ohe.joblib`, 97 dense dims); and **Entity Embeddings** for `TabularResNet`:

| Categorical Column | Train Cardinality | Vocab Size (`+UNK`) | PyTorch `emb_dim` |
| --- | ---: | ---: | ---: |
| `type` | 5 | 6 | 4 |
| `channel` | 3 | 4 | 4 |
| `browser_family` | 7 | 8 | 5 |
| `billing_country` | 15 | 16 | 7 |
| `shipping_country` | 15 | 16 | 7 |
| `ip_country` | 16 | 17 | 8 |

---

## 4. Class-Imbalance Strategy Benchmark (Train -> Untouched Val, Prevalence = 0.0631%)

| Imbalance Strategy | Train Rows Used | Fraud Rows Used | Val AUC-PR | Val ROC-AUC | Recall @ FPR<=1% | Best F1 | Brier Score | Mean Pred Prob | Fit Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted (Baseline) | 3,792,821 | 3,175 | **0.57827** | 0.86921 | 0.7157 | 0.6251 | 0.000457 | 0.00150 | 14.01s |
| Class Weights (scale_pos_weight) | 3,792,821 | 3,175 | **0.01984** | 0.98160 | 0.0000 | 0.0392 | 0.033519 | 0.03572 | 15.56s |
| Controlled Undersampling (1:20) | 66,675 | 3,175 | **0.85838** | 0.99930 | 0.9760 | 0.4778 | 0.001249 | 0.00498 | 19.07s |
| SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10) | 139,700 | 12,700 | **0.87251** | 0.99943 | 0.9872 | 0.4811 | 0.000595 | 0.00195 | 60.52s |

The baseline and class-weight rows are not proof that those settings always fail. LightGBM is unstable on all 3.8 million rows with so few frauds, and early stopping can keep almost no trees. Undersampling and SMOTE avoid this. The feature-group test in the [modeling report](modeling_report.md) repeats undersampling over five draws and varies by less than 0.01 AP for the main groups.

![Module 4 Imbalance Comparison](../reports/figures/m4_imbalance_comparison.png)

---

## 5. Feature Importance & Permutation Selection Audit (Top 20)

| Feature | LightGBM Split Gain | Split Count | Val Perm AUC-PR Drop |
| --- | ---: | ---: | ---: |
| `oldbalanceOrg` | 161,519.8 | 2,780 | 0.826001 |
| `amount` | 131,129.0 | 2,722 | 0.597356 |
| `is_high_risk_type` | 125,276.1 | 167 | 0.594220 |
| `oldbalanceDest` | 50,323.5 | 1,382 | 0.061380 |
| `type` | 40,120.6 | 281 | 0.164074 |
| `tx_hour_of_day` | 38,447.3 | 588 | 0.012498 |
| `hour_cos` | 31,179.1 | 1,267 | 0.095037 |
| `is_zero_oldbalance_org` | 26,914.7 | 74 | 0.005011 |
| `hour_sin` | 23,265.3 | 1,154 | 0.094342 |
| `is_extreme_amount` | 18,990.3 | 31 | -0.000001 |
| `dest_hist_tx_count` | 9,904.8 | 791 | 0.031189 |
| `dev_amount_ratio_to_hist` | 8,883.2 | 1,313 | 0.000973 |
| `failed_attempts_x_log_amount` | 7,952.8 | 659 | 0.035931 |
| `account_age_days` | 6,976.4 | 1,797 | 0.013864 |
| `failed_payment_attempts_24h` | 6,591.2 | 185 | 0.021907 |
| `dest_hist_amount_mean` | 6,063.7 | 1,021 | 0.003170 |
| `ip_mismatch_div_account_age` | 4,488.1 | 274 | 0.006940 |
| `ip_billing_mismatch` | 3,199.2 | 77 | 0.006698 |
| `dev_hist_amount_mean` | 3,036.3 | 1,180 | 0.001288 |
| `time_since_last_tx_hours` | 2,936.0 | 970 | 0.005379 |

![Module 4 Feature Importance](../reports/figures/m4_feature_importance_selection.png)
