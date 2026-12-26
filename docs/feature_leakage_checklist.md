# Pre-Authorization Feature Leakage Checklist & Selection Audit (`v3`)

Auto-generated from `artifacts/feature_spec.json` (`49` candidate model features evaluated -> **49 active features** kept, `0` pruned).

- **Decision-Time Rule ($T$):** Every active feature must be knowable **strictly prior to authorization at step $t$**, using only checkout inputs, Train-fit cutoffs, or past-only history (`step <= t - 1`).
- **Zero-Gain Pruning Test:** Candidates with `split_gain <= 0` and `perm_auc_pr_drop <= 0`: `['is_missing_browser', 'is_zero_amount']` | Tuning AP: `0.94501` -> `0.94251` (`delta = -0.00250`, `keep_pruned = False`).
- **Domain Cautions Explicitly Flagged:**
  1. `oldbalanceOrg`, `oldbalanceDest`, `is_zero_oldbalance_org`, `is_zero_oldbalance_dest` depend on processor bank-balance visibility rarely available to retail checkout gateways.
  2. Behavioral `v3` features are generated from persistent `customer_id` history without reading `isFraud`, yet remain simulation design inputs (*Caution*).

| Feature | Source | Time Window | Available Pre-Auth ($T$)? | API Input vs. Computed | Risk Level | Decision & Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| `amount` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `oldbalanceOrg` | PaySim Raw | At step t (pre-tx) | Depends on processor | API Input | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `oldbalanceDest` | PaySim Raw | At step t (pre-tx) | Depends on processor | API Input | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `account_age_days` | Synthetic v3 Design | Created -> t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `is_new_device` | Synthetic v3 Design | Customer device history < t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `shipping_billing_mismatch` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `ip_to_billing_distance_km` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `failed_payment_attempts_24h` | Synthetic v3 Design | Rolling 24h < t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `prior_tx_count_24h` | Synthetic v3 Design | Rolling 24h < t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `time_since_last_tx_hours` | Synthetic v3 Design | step(t) - step(prev) | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `tx_hour_of_day` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `is_night_tx` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `is_missing_geoip` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `is_missing_browser` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `is_missing_age_sentinel` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `is_first_customer_tx` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `prior_tx_count_1h` | Synthetic v3 Design | Earlier payments in the last hour | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `device_age_hours` | Synthetic v3 Design | First use of the device -> t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `cust_hist_tx_count` | Derived (Synthetic customer_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `cust_hist_amount_mean` | Derived (Synthetic customer_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `cust_amount_ratio_to_hist` | Derived (Synthetic customer_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dev_other_customers` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dev_hist_tx_count` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dev_hist_amount_mean` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dev_amount_ratio_to_hist` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dev_tx_prev_step` | Derived (Synthetic device_id) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | **Caution** (Synth entity) | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dest_hist_tx_count` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dest_hist_amount_mean` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `dest_is_new_counterparty` | Derived (PaySim nameDest) | step <= t - 1 (past-only) | Yes (via online store) | API Computed / Store | Safe | **Keep** — Summary of history from before the payment. Production needs an online store. |
| `is_merchant_dest` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_zero_oldbalance_org` | Derived (Pre-Auth) | At step t (pre-tx) | Depends on processor | API Computed | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `is_zero_oldbalance_dest` | Derived (Pre-Auth) | At step t (pre-tx) | Depends on processor | API Computed | **Caution** | **Keep** — Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist. |
| `is_zero_amount` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_extreme_amount` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `is_high_risk_type` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `ip_billing_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `shipping_country_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `new_device_x_shipping_mismatch` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `failed_attempts_x_log_amount` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `ip_mismatch_div_account_age` | Derived (Mixed/Synth) | At step t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `velocity_burst_score` | Derived (Mixed/Synth) | 24h prior + t | Yes | API Computed | **Caution** (Synth v3) | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. Inherits Synthetic v3 design assumptions. |
| `hour_sin` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `hour_cos` | Derived (PaySim Raw) | At step t | Yes | API Computed | Safe | **Keep** — Computed strictly from pre-auth inputs / Train cutoffs. |
| `type` | PaySim Raw | At step t | Yes | API Input | Safe | **Keep** — Standard pre-authorization checkout attribute. |
| `channel` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `browser_family` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `billing_country` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `shipping_country` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `ip_country` | Synthetic v3 Design | Session at step t | Yes | API Input | **Caution** (Synth v3) | **Keep** — Generated from customer behaviour and the attack step. See synthetic_data_design.md for its strength. |
| `newbalanceOrig` | PaySim Raw | Post-settlement (> T) | **No** | Not in API | **LEAKAGE** | **Dropped** — Only known after settlement. |
| `newbalanceDest` | PaySim Raw | Post-settlement (> T) | **No** | Not in API | **LEAKAGE** | **Dropped** — Only known after settlement. |
| `isFlaggedFraud` | PaySim Raw | Legacy post-rule | **No** | Not in API | **LEAKAGE** | **Dropped** — Legacy system flag (0.19% recall). |
| `is_exact_balance_drain_attempt` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Hard-coded PaySim rule (99.04% fraud vs 0.0008% legit). |
| `amount_to_oldbalance_org_ratio` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Encodes PaySim exact-balance-drain shortcut. |
| `is_amount_gt_oldbalance_org` | Derived Simulator Shortcut | At step t | Simulator artifact | Excluded | **LEAKAGE / Artifact** | **Dropped** — Encodes PaySim exact-balance-drain shortcut. |
| `nameOrig` | PaySim Raw ID | At step t | Yes (ID) | Dropped | Identifier | **Dropped** — Raw sender ID (0.29% repeat). |
| `nameDest` | PaySim Raw ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Used strictly for past-only RFM/velocity, never raw. |
| `device_id` | Synthetic v3 ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Used strictly for past-only velocity, never raw. |
| `customer_id` | Synthetic v3 ID | At step t | Yes (ID) | Lookup only | Identifier | **Dropped** — Entity history anchor only, never fed directly to models. |
