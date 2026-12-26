# Pre-Authorization Feature Leakage Checklist & Selection Audit (`v2`)

Auto-generated from `artifacts/feature_spec.json` (`43` candidate model features evaluated -> **42 active features** kept, `1` pruned).

- **Decision-Time Rule ($T$):** Every active feature must be knowable **strictly prior to authorization at step $t$**, using only checkout inputs, Train-fit cutoffs, or past-only history (`step <= t - 1`).
- **Zero-Gain Pruning Test:** Candidates with `split_gain <= 0` and `perm_auc_pr_drop <= 0`: `['is_zero_amount']` | Val AUC-PR: `0.87251` -> `0.87251` (`delta = +0.00000`, `keep_pruned = True`).
- **Domain Cautions Explicitly Flagged:**
  1. `oldbalanceOrg`, `oldbalanceDest`, `is_zero_oldbalance_org`, `is_zero_oldbalance_dest` depend on processor bank-balance visibility rarely available to retail checkout gateways.
  2. Behavioral `v2` features are generated from persistent `customer_id` history without reading `isFraud`, yet remain simulation design inputs (*Caution*).

| Feature | Source | Time Window | Available Pre-Auth ($T$)? | API Input vs. Computed | Risk Level | Decision & Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| `amount` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `oldbalanceOrg` | PaySim Raw | At step t (pre-tx) | Depends on processor | API Input | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `oldbalanceDest` | PaySim Raw | At step t (pre-tx) | Depends on processor | API Input | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `account_age_days` | Synthetic v2 Design | Created -> t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `is_new_device` | Synthetic v2 Design | Customer device history < t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `shipping_billing_mismatch` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `ip_to_billing_distance_km` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `failed_payment_attempts_24h` | Synthetic v2 Design | Rolling 24h < t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `prior_tx_count_24h` | Synthetic v2 Design | Rolling 24h < t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `time_since_last_tx_hours` | Synthetic v2 Design | step(t) - step(prev) | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `tx_hour_of_day` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `is_night_tx` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `is_missing_geoip` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `is_missing_browser` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `is_missing_age_sentinel` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `is_first_customer_tx` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `dev_hist_tx_count` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dev_hist_amount_mean` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dev_amount_ratio_to_hist` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dev_tx_prev_step` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dest_hist_tx_count` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dest_hist_amount_mean` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `dest_is_new_counterparty` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod). |
| `is_merchant_dest` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_zero_oldbalance_org` | Derived (Pre-Auth) | At step t (pre-tx) | Depends on processor | API Computed | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `is_zero_oldbalance_dest` | Derived (Pre-Auth) | At step t (pre-tx) | Depends on processor | API Computed | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `is_zero_amount` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Pruned (Zero-Gain / <=0 Perm)** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_extreme_amount` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_high_risk_type` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `ip_billing_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `shipping_country_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `new_device_x_shipping_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `failed_attempts_x_log_amount` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `ip_mismatch_div_account_age` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `velocity_burst_score` | Derived (Mixed/Synth) | 24h prior + t | Yes | API Computed | **Caution** (Synth v2) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v2 design assumptions. |
| `hour_sin` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `hour_cos` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `type` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `channel` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `browser_family` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `billing_country` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `shipping_country` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `ip_country` | Synthetic v2 Design | Session at step t | Yes | API Input | **Caution** (Synth v2) | **Keep** — Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889). |
| `newbalanceOrig` | PaySim Raw | Post-settlement (> T) | **No** | Not in API | **LEAKAGE** | **Dropped** — Only known after settlement. |
| `newbalanceDest` | PaySim Raw | Post-settlement (> T) | **No** | Not in API | **LEAKAGE** | **Dropped** — Only known after settlement. |
| `isFlaggedFraud` | PaySim Raw | Legacy post-rule | **No** | Not in API | **LEAKAGE** | **Dropped** — Legacy system flag (0.19% recall). |
| `is_exact_balance_drain_attempt` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Hard-coded PaySim rule (99.04% fraud vs 0.0008% legit). |
| `amount_to_oldbalance_org_ratio` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Encodes PaySim exact-balance-drain shortcut. |
| `is_amount_gt_oldbalance_org` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Encodes PaySim exact-balance-drain shortcut. |
| `nameOrig` | PaySim Raw ID | At step t | Yes (ID) | Dropped | Identifier | **Dropped** — Raw sender ID (0.29% repeat). |
| `nameDest` | PaySim Raw ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Used strictly for past-only RFM/velocity, never raw. |
| `device_id` | Synthetic v2 ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Used strictly for past-only velocity, never raw. |
| `customer_id` | Synthetic v2 ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Entity history anchor only, never fed directly to models. |
