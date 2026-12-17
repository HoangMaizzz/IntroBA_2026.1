# Exploratory Data Analysis (EDA) Report & Downstream Engineering Specification

**Project:** Real-Time Payment Fraud Detection for an E-Commerce Platform  
**Historical full EDA baseline (v1):** `paysim_enriched.parquet` — **6,362,620 transactions × 26 columns** (3629.22 MB in RAM) across **743 hourly steps (30 days)**

**Global Target Balance:** **8,213 Fraud (0.1291%)** vs. **6,354,407 Legitimate** (Imbalance Ratio **1 : 773.7**)  
**Total Financial Exposure:** **$12,056,415,427.84** fraudulent volume (**1.0535%** of $1,144,392,944,759.77 total platform volume)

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


## 0. Executive Summary (Key Findings)

1. **Extreme Class Imbalance Coupled with Asymmetric Dollar Exposure:** Fraud accounts for only **0.1291%** of transactions (`1 : 773.7`), yet represents **1.0535%** of gross payment value (**$12,056,415,427.84**), with median fraudulent order size of **$441,423.44** and mean of **$1,467,967.30**. Consequently, accuracy is uninformative; model selection and thresholding must rely on **AUC-PR**, **Recall @ FPR <= 1%**, and **dollar-weighted expected cost**.
2. **100% Structural Concentration in Two Transaction Mechanisms:** Every single fraudulent transaction in the dataset occurs in **`TRANSFER`** (4,097 frauds, 0.7688% rate) and **`CASH_OUT`** (4,116 frauds, 0.1840% rate). The remaining three types (`PAYMENT`, `CASH_IN`, `DEBIT`) comprise **3,592,211 rows (56.46%)** with **zero observed fraud**. Conditional analysis inside the `2,770,409` high-risk `TRANSFER + CASH_OUT` segment raises the baseline fraud rate to **0.2965%** (`1 : 336.3`).
3. **High-Value Tail Outliers & Zero-Amount Records Are Fraud Signals, Not Noise:** Transactions above the 99th percentile of `amount` carry a **23.97x** fraud risk lift (**3.0946%**), while all **16** records with `amount <= 0` are confirmed **100.0%** fraudulent (`CASH_OUT: 16 (16 fraud)`). Dropping outliers or zero-amount rows during cleaning would directly discard real fraud.
4. **Two Critical Data Traps Uncovered (Post-Settlement Leakage & Temporal Regime Shift):**
   - *Post-settlement leakage:* `isFlaggedFraud` catches only **16/8,213** frauds, whereas `newbalanceOrig`/`newbalanceDest` (and derived `errorBalanceOrig`, AUC **0.8893**) encode post-settlement outcomes unavailable at pre-authorization checkout. Both must be excluded from real-time inference.
   - *Two-regime temporal collapse:* After `step 400`, legitimate hourly volume collapses from **14,468 tx/hr** (`step 1..400`) to **1,678 tx/hr** (`step 401..743`), inflating the apparent fraud rate **7.2x** (`0.0774%` $\rightarrow$ `0.6491%`) without feature distribution drift (`PSI < 0.02`). A naive 70/15/15 split therefore introduces severe label-prior shift between Validation and Test.
5. **Non-Linear & Multiplicative Signals Justify GBDT and Deep Learning (`Tabular ResNet`):** Individual synthetic contextual signals deliver realistic, non-leaking single-feature power (`0.61–0.76` ROC-AUC), while `oldbalanceOrg` exhibits a **non-monotonic** relationship (global AUC `0.81`, yet `0.93x` lift above `p99`). Combining risk signals creates strong super-linear lift (`is_new_device=1 × shipping_mismatch=1`: **11.69x**; `amount > 500k × failed_attempts >= 4`: **122.12x**; `ip_mismatch=1 × account_age 0–7d`: **32.98x**).
6. **Velocity & Deep Learning Readiness:** Raw `nameOrig` repeats in only **0.29%** of transactions, whereas `device_id` (**99.99%**) and `nameDest` (**64.44%**) support rich historical velocity engineering in Module 4. Exact embedding dimensions and heavy-tail `log1p + RobustScaler` specifications are established for the Module 5 PyTorch Tabular ResNet branch.

---

## 1. Dataset Overview & Descriptive Profile

### 1.1 Business & Structural Taxonomy
This dataset merges the PaySim mobile/e-commerce payment simulation log (11 base columns across 30 simulated days, `step = 1..743`) with 15 Faker-seeded and domain-engineered behavioral/contextual features (26 columns total). From a real-time production risk perspective, columns partition into four strict operational roles:

| Operational Role | Columns | Real-Time Pre-Auth Availability | Downstream Policy |
| --- | --- | --- | --- |
| **Base Pre-Auth Transaction & Balance** | `step`, `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest` | Yes (at checkout) | Core numeric/categorical inputs |
| **Synthetic Contextual & Behavioral** | `account_age_days`, `device_id`, `is_new_device`, `browser_family`, `channel`, `billing_country`, `shipping_country`, `shipping_billing_mismatch`, `ip_country`, `ip_to_billing_distance_km`, `failed_payment_attempts_24h`, `prior_tx_count_24h`, `time_since_last_tx_hours`, `tx_hour_of_day`, `is_night_tx` | Yes (session & pre-auth history) | Core contextual features + velocity keys |
| **Entity Identifiers** | `nameOrig`, `nameDest` | Yes (lookup keys) | Drop raw IDs; engineer `is_merchant_dest` & historical `nameDest`/`device_id` velocity |
| **Post-Settlement & Legacy Target/Rules** | `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`, `isFraud` (target) | **No** (post-tx / target) | Exclude `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest` from real-time API |

### 1.2 Global Univariate Descriptive Statistics (All Numeric Features, Valid Non-Sentinel Values)

| Feature | Valid % | Min | Median | Mean | p95 | p99 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `amount` | 100.00% | 0.00 | 74,871.94 | 179,861.90 | 518,634.20 | 1,615,979.47 | 92,445,516.64 | 30.99 |
| `oldbalanceOrg` | 100.00% | 0.00 | 14,208.00 | 833,883.10 | 5,823,702.28 | 16,027,256.13 | 59,585,040.37 | 5.25 |
| `newbalanceOrig` | 100.00% | 0.00 | 0.00 | 855,113.67 | 5,980,262.34 | 16,176,160.56 | 49,585,040.37 | 5.18 |
| `oldbalanceDest` | 100.00% | 0.00 | 132,705.67 | 1,100,701.67 | 5,147,229.71 | 12,371,819.15 | 356,015,889.35 | 19.92 |
| `newbalanceDest` | 100.00% | 0.00 | 214,661.44 | 1,224,996.40 | 5,515,715.90 | 13,137,866.94 | 356,179,278.92 | 19.35 |
| `account_age_days` | 99.92% | 0.10 | 164.35 | 275.01 | 905.20 | 1,824.85 | 2,500.00 | 3.19 |
| `ip_to_billing_distance_km` | 98.43% | 1.00 | 29.92 | 657.25 | 6,800.04 | 14,419.46 | 18,231.04 | 4.36 |
| `failed_payment_attempts_24h` | 100.00% | 0.00 | 0.00 | 0.32 | 2.00 | 3.00 | 11.00 | 2.83 |
| `prior_tx_count_24h` | 100.00% | 0.00 | 0.00 | 0.55 | 2.00 | 3.00 | 10.00 | 1.37 |
| `time_since_last_tx_hours` | 100.00% | 0.04 | 33.06 | 86.30 | 331.11 | 862.61 | 2,160.00 | 6.14 |
| `tx_hour_of_day` | 100.00% | 0.00 | 16.00 | 15.32 | 22.00 | 23.00 | 23.00 | -0.61 |

**Interpretation:** Monetary and spatial variables exhibit extreme positive skewness (`amount` skewness = **30.99**, `oldbalanceDest` = **19.92**, `time_since_last_tx_hours` = **6.14**, `ip_to_billing_distance_km` = **4.36**). Mean `amount` (**$179,861.90**) is **2.4x** its median (**$74,871.94**), and mean `ip_to_billing_distance_km` (**657.25 km**) is **22.0x** its median (**29.92 km**) due to domestic vs. cross-border bimodality. Linear and neural models (Logistic Regression and **Tabular ResNet**) therefore require `log1p` compression plus `RobustScaler` in Module 4, whereas tree ensembles remain scale-invariant.

---

## 2. Stage 1 — Data Integrity, Telemetry Imperfections & Zero-Amount Audit

- **Exact Duplicates:** **0** duplicate rows across all 26 columns.
- **Controlled Upstream Telemetry Missingness:** `ip_country` and `ip_to_billing_distance_km` share **95,667 missing values (1.504%)** representing GeoIP lookup timeouts; `browser_family` has **50,461 missing values (0.793%)** representing privacy-blocked user agents.
- **Sentinels & Category Formatting Drift:** `account_age_days < 0` (`-1.0` sentinel) occurs in **4,988** rows; `ip_to_billing_distance_km < 0` (`-999.0` sentinel) occurs in **4,492** rows; non-canonical `channel` casing/whitespace (`'Web'`, `'MOBILE_APP'`, `'mobile_web '`) affects **25,577** rows (`7` raw unique values collapsing cleanly to `3` canonical channels).
- **Critical Finding — Zero-Amount Audit (`amount <= 0`):** Exactly **16** rows have `amount == 0.00` (CASH_OUT: 16 (16 fraud)). **100% (16/16) of zero-amount transactions are confirmed fraudulent `CASH_OUT` records** (a known PaySim artifact of drained/cancelled fraud attempts).
- **Entity Cardinality (`nameDest`):** Out of **6,362,620** transactions, **4,211,125** target `C*` customer accounts and **2,151,495** target `M*` merchants, with **0 frauds** targeting `M*` merchants.

![Stage 1 Data Quality](../reports/figures/eda_01_data_quality_missing_invalid.png)

**Downstream Implication (Module 3):** Cleaning must normalize `channel`, convert negative sentinels to `NaN` *before* Train-median imputation, preserve explicit missingness flags (`is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`), and **retain** `amount == 0` rows rather than filtering `amount <= 0`.

---

## 3. Stage 2 — Target Imbalance, Transaction-Type Concentration & Financial Exposure

| Type | Transactions | Share of Volume | Fraud Count | Fraud Rate | Fraud Dollar Volume ($) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CASH_OUT` | 2,237,500 | 35.17% | 4,116 | 0.1840% | $5,989,202,243.83 |
| `PAYMENT` | 2,151,495 | 33.81% | 0 | 0.0000% | $0.00 |
| `CASH_IN` | 1,399,284 | 21.99% | 0 | 0.0000% | $0.00 |
| `TRANSFER` | 532,909 | 8.38% | 4,097 | 0.7688% | $6,067,213,184.01 |
| `DEBIT` | 41,432 | 0.65% | 0 | 0.0000% | $0.00 |

- **Fraud Amount Quantiles ($):** `p10` = **$37,720.99**, `p25` = **$127,091.33**, `Median` = **$441,423.44**, `Mean` = **$1,467,967.30**, `p75` = **$1,517,771.48**, `p90` = **$4,521,723.51**, `p95` = **$8,006,429.04**, `p99` = **$10,000,000.00**, `Max` = **$10,000,000.00**.

![Stage 2 Imbalance and Type Exposure](../reports/figures/eda_02_imbalance_and_type_exposure.png)

**Interpretation (What $\rightarrow$ Why $\rightarrow$ So What):**  
While `CASH_OUT` and `TRANSFER` split total fraud counts nearly evenly (`4,116` vs. `4,097`), `TRANSFER` has more than **4x higher fraud density** (`0.7688%` vs. `0.1840%`) because PaySim models account takeover via a two-step *transfer-then-cash-out* laundering chain. Furthermore, the right panel of Figure 2 demonstrates that transactions **above \$1M** represent the majority of total platform fraud dollar exposure (**> \$10B**) and carry a **2.07%** fraud rate — **16x** the global baseline. This heavy-tailed financial exposure directly motivates Module 5's asymmetric cost matrix: missing one high-value fraud (`amount + \$25` chargeback) dwarfs the `\$4` manual review cost or `\$15` false-decline friction cost, justifying a **3-tier policy (`Auto-Approve` / `Manual Review` / `Auto-Block`)** and prioritizing high-dollar alerts in the analyst review queue.

---

## 4. Stage 3 — Univariate Distributions, Heavy Tails & Quantile-Subcolumn Outlier Audit

To test whether statistical outliers represent data errors or high-risk fraud behavior, we partition valid records into three empirical quantile regimes (`< p95`, `p95–p99`, `> p99`) across key risk variables:

<table>
  <thead>
    <tr>
      <th rowspan="2">Feature</th>
      <th rowspan="2">p95 / p99 Cutoff</th>
      <th colspan="2">&lt; p95 (Bulk 95%)</th>
      <th colspan="2">p95 – p99 (Upper 4%)</th>
      <th colspan="2">&gt; p99 (Extreme Top 1%)</th>
    </tr>
    <tr>
      <th>Fraud Rate</th><th>Lift</th>
      <th>Fraud Rate</th><th>Lift</th>
      <th>Fraud Rate</th><th>Lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>amount</code></td>
      <td>$518.6k / $1.62M</td>
      <td>0.0730%</td><td>0.57x</td>
      <td>0.7206%</td><td>5.58x</td>
      <td><b>3.0946%</b></td><td><b>23.97x</b></td>
    </tr>
    <tr>
      <td><code>oldbalanceOrg</code></td>
      <td>$5.82M / $16.03M</td>
      <td>0.1253%</td><td>0.97x</td>
      <td>0.2208%</td><td>1.71x</td>
      <td><b>0.1194%</b></td><td><b>0.93x</b></td>
    </tr>
    <tr>
      <td><code>ip_to_billing_distance_km</code></td>
      <td>6,800 km / 14,419 km</td>
      <td>0.1044%</td><td>0.81x</td>
      <td>0.6080%</td><td>4.71x</td>
      <td><b>0.5573%</b></td><td><b>4.32x</b></td>
    </tr>
    <tr>
      <td><code>failed_payment_attempts_24h</code></td>
      <td>2 / 3</td>
      <td>0.0848%</td><td>0.66x</td>
      <td>0.3648%</td><td>2.83x</td>
      <td><b>2.1370%</b></td><td><b>16.56x</b></td>
    </tr>
  </tbody>
</table>

![Stage 3 Univariate Distributions](../reports/figures/eda_03_univariate_distributions_skew.png)

**Interpretation (What $\rightarrow$ Why $\rightarrow$ So What):**  
1. **Tail Risk Concentration (`amount`, `ip_to_billing_distance_km`, `failed_payment_attempts_24h`):** Moving from the bulk 95% to the top 1% (`> p99`) raises fraud risk **23.97x** for `amount`, **4.32x** (`4.71x` in `p95–p99`) for `ip_to_billing_distance_km`, and **16.56x** for `failed_payment_attempts_24h` (reflecting card-testing retries and proxy/cross-border attacks). **Module 3 must keep all extreme values** and expose them via `log1p` transformations and tail flags (`is_extreme_amount`).
2. **The Non-Monotonic `oldbalanceOrg` Paradox:** Although `oldbalanceOrg` achieves the highest global single-feature ROC-AUC (`0.8112` in Stage 4), its fraud lift **drops below baseline (`0.93x`) above `p99`** (`> $16.03M`) while peaking in `p95–p99` (`1.71x`). This occurs because most legitimate PaySim transfers have zero or tiny originating balances, whereas fraud targets mid-to-high active balances below the mega-account tier (`p99`). This **non-monotonic U-shaped behavior** explains why linear models (Logistic Regression) underfit without spline/bucket features, whereas GBDT and **Tabular ResNet** naturally capture such thresholds.

---

## 5. Stage 4 — Bivariate Fraud Patterns, Conditional Risk-Segment EDA & 2D Interactions

### 5.1 Categorical & Contextual Risk Signal Breakdown (Full 6.36M Dataset)
| Feature | Subgroup | Transactions (% Share) | Fraud Count | Fraud Rate | Risk Lift |
| --- | --- | ---: | ---: | ---: | ---: |
| `channel_clean` | `mobile_app` | 3,173,387 (49.88%) | 2,411 | 0.0760% | **0.59x** |
| `channel_clean` | `mobile_web` | 1,147,647 (18.04%) | 2,152 | 0.1875% | **1.45x** |
| `channel_clean` | `web` | 2,041,586 (32.09%) | 3,650 | 0.1788% | **1.39x** |
| `browser_family` | `Chrome` | 2,777,204 (43.65%) | 2,841 | 0.1023% | **0.79x** |
| `browser_family` | `Edge` | 504,911 (7.94%) | 591 | 0.1171% | **0.91x** |
| `browser_family` | `Firefox` | 378,338 (5.95%) | 612 | 0.1618% | **1.25x** |
| `browser_family` | `MISSING` | 50,461 (0.79%) | 57 | 0.1130% | **0.88x** |
| `browser_family` | `MobileWebView` | 1,010,169 (15.88%) | 1,868 | 0.1849% | **1.43x** |
| `browser_family` | `Other_Headless` | 127,236 (2.00%) | 1,059 | 0.8323% | **6.45x** |
| `browser_family` | `Safari` | 1,514,301 (23.80%) | 1,185 | 0.0783% | **0.61x** |
| `is_new_device` | `0_known_device` | 5,468,082 (85.94%) | 4,270 | 0.0781% | **0.60x** |
| `is_new_device` | `1_new_device` | 894,538 (14.06%) | 3,943 | 0.4408% | **3.41x** |
| `shipping_billing_mismatch` | `0_match` | 5,546,802 (87.18%) | 4,535 | 0.0818% | **0.63x** |
| `shipping_billing_mismatch` | `1_mismatch` | 815,818 (12.82%) | 3,678 | 0.4508% | **3.49x** |
| `ip_billing_mismatch` | `0_match` | 5,829,947 (91.63%) | 5,460 | 0.0937% | **0.73x** |
| `ip_billing_mismatch` | `1_mismatch` | 437,006 (6.87%) | 2,629 | 0.6016% | **4.66x** |
| `ip_billing_mismatch` | `MISSING` | 95,667 (1.50%) | 124 | 0.1296% | **1.00x** |
| `is_night_tx` | `0_daytime` | 6,250,015 (98.23%) | 6,217 | 0.0995% | **0.77x** |
| `is_night_tx` | `1_night_00_05` | 112,605 (1.77%) | 1,996 | 1.7726% | **13.73x** |
| `account_age_bucket` | `0-7d` | 174,315 (2.74%) | 1,695 | 0.9724% | **7.53x** |
| `account_age_bucket` | `7-30d` | 316,676 (4.98%) | 2,303 | 0.7272% | **5.63x** |
| `account_age_bucket` | `30-90d` | 1,341,874 (21.09%) | 1,677 | 0.1250% | **0.97x** |
| `account_age_bucket` | `90-365d` | 3,110,043 (48.88%) | 1,845 | 0.0593% | **0.46x** |
| `account_age_bucket` | `>365d` | 1,414,724 (22.23%) | 684 | 0.0483% | **0.37x** |
| `failed_attempts_bucket` | `0` | 5,279,242 (82.97%) | 4,227 | 0.0801% | **0.62x** |
| `failed_attempts_bucket` | `1` | 461,870 (7.26%) | 640 | 0.1386% | **1.07x** |
| `failed_attempts_bucket` | `2-3` | 560,628 (8.81%) | 2,045 | 0.3648% | **2.83x** |
| `failed_attempts_bucket` | `>=4` | 60,880 (0.96%) | 1,301 | 2.1370% | **16.56x** |
| `ip_distance_bucket` | `0-50km` | 4,194,704 (65.93%) | 3,914 | 0.0933% | **0.72x** |
| `ip_distance_bucket` | `50-300km` | 1,567,167 (24.63%) | 1,482 | 0.0946% | **0.73x** |
| `ip_distance_bucket` | `300-2000km` | 108,905 (1.71%) | 259 | 0.2378% | **1.84x** |
| `ip_distance_bucket` | `>2000km` | 391,685 (6.16%) | 2,430 | 0.6204% | **4.81x** |

**Interpretation of Contextual Drivers:**  
- **New-Account & Velocity Signals:** Newly registered accounts (`0–7d`) show **7.53x** risk lift (`0.9724%` fraud rate) while still representing `2.74%` of traffic (`172,620` legitimate orders), avoiding trivial separation. High failed payment attempts (`>= 4` in 24h) signal card-testing bursts with **16.56x** lift, and `is_new_device=1` carries **3.41x** lift.
- **Session & GeoIP Signals:** `Other_Headless` browser user-agents (`6.45x` lift) and `ip_billing_mismatch=1` (**4.66x** lift) reflect automated scripts and VPN/cross-border attacker sessions. Note that missing GeoIP (`ip_billing_mismatch = MISSING`) tracks close to baseline (`1.0x`), confirming non-leaking lookup timeouts.

![Stage 4 Bivariate Risk Lift](../reports/figures/eda_04_bivariate_risk_lift.png)

### 5.2 Global vs. High-Risk Segment (`TRANSFER + CASH_OUT`) Statistical Predictive Audit
Because `PAYMENT`, `CASH_IN`, and `DEBIT` contain **0 frauds** (`56.46%` of rows), evaluating single-feature strength solely on the full dataset can overstate balance/type discriminability. Below we compare **Global** predictive power (500k stratified sample) against **Conditional** predictive power strictly within **`TRANSFER + CASH_OUT`** (`2,770,409` rows, `0.2965%` fraud rate):

| Feature | Global ROC-AUC | Global Sample AUC-PR | Global IV | Global KS | Cond. (`TRANSFER+CASH_OUT`) ROC-AUC | Cond. Sample AUC-PR | Cond. IV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oldbalanceOrg` | 0.8112 | 0.0449 | 2.0165 | 0.5423 | 0.9277 | 0.5673 | 3.6595 |
| `amount` | 0.7894 | 0.1632 | 1.2884 | 0.4438 | 0.6828 | 0.1712 | 0.7897 |
| `account_age_days` | 0.7594 | 0.0695 | 1.0767 | 0.4340 | 0.7596 | 0.1425 | 1.0937 |
| `prior_tx_count_24h` | 0.7097 | 0.1054 | 0.9431 | 0.3109 | 0.7099 | 0.1671 | 0.9442 |
| `time_since_last_tx_hours` | 0.6871 | 0.0649 | 0.5532 | 0.3129 | 0.6879 | 0.1328 | 0.5621 |
| `failed_payment_attempts_24h` | 0.6768 | 0.0977 | 0.8327 | 0.3162 | 0.6769 | 0.1616 | 0.8294 |
| `is_new_device` | 0.6700 | 0.0345 | 0.5897 | 0.3400 | 0.6698 | 0.0749 | 0.5883 |
| `is_merchant_dest` | 0.6689 | 0.0246 | 3.0515 | 0.3379 | N/A (constant) | N/A | N/A |
| `shipping_billing_mismatch` | 0.6597 | 0.0337 | 0.5449 | 0.3194 | 0.6600 | 0.0735 | 0.5472 |
| `oldbalanceDest` | 0.6328 | 0.0237 | 0.2701 | 0.2454 | 0.7858 | 0.1261 | 1.2314 |
| `ip_billing_mismatch` | 0.6278 | 0.0346 | 0.4765 | 0.2556 | 0.6281 | 0.0748 | 0.4803 |
| `ip_to_billing_distance_km` | 0.6276 | 0.0404 | 0.3984 | 0.2556 | 0.6274 | 0.0866 | 0.4126 |
| `is_night_tx` | 0.6130 | 0.0590 | 0.6585 | 0.2259 | 0.6168 | 0.1489 | 0.8221 |

**Key Insight:** Restricting to `TRANSFER + CASH_OUT` preserves the strong ranking of `oldbalanceOrg` (`0.81+` $\rightarrow$ even sharper within active cash-out/transfer flows), `amount`, and all synthetic behavioral features (`account_age_days`, `prior_tx_count_24h`, `failed_payment_attempts_24h`), while `is_merchant_dest` drops out (since `M*` merchants only appear in `PAYMENT`). This confirms our contextual signals genuinely separate fraud *within* the hardest high-risk transactions rather than merely acting as proxies for `type`.

### 5.3 Multi-Dimensional Feature Interactions (2D Risk Lift Heatmaps)

![Stage 4 2D Interactions](../reports/figures/eda_05_feature_interactions_heatmap.png)

**Interpretation of Multiplicative Synergy:**
1. **`is_new_device × shipping_billing_mismatch`:** Individually, a new device (`~3.4x`) or address mismatch (`~3.6x`) is common enough among legitimate buyers. When both co-occur, risk surges to **11.69x** (`~1.6%` fraud rate), justifying an explicit interaction feature and manual-review rule.
2. **`amount × failed_payment_attempts_24h`:** Repeated failed attempts (`>= 4`) on small orders (`<= 10k`) show moderate lift, but pairing `>= 4` failures with high-value orders (`> 500k`) spikes risk to **122.12x** — a classic high-loss ATO/card-testing signature.
3. **`ip_billing_mismatch × account_age_days`:** Mature accounts (`> 365d`) with a foreign IP (`ip_mismatch=1`) carry modest risk (`~1.7x`, e.g., travelers), whereas a brand-new account (`0–7d`) *plus* foreign IP reaches **32.98x** lift (vs. `5.59x` when IP matches). Explicit ratio/product terms (`ip_mismatch / (account_age + 1)`) will help linear and neural models capture this boundary cleanly.

---

## 6. Stage 5 — Leakage & PaySim Post-Settlement Audit

- **Legacy Rule `isFlaggedFraud`:** Confusion matrix on 6.36M rows yields **TP = 16**, **FP = 0**, **FN = 8,197** (`0.19%` recall). **Policy:** Drop immediately to avoid legacy-rule dependency.
- **Post-Settlement Balance Leakage (`newbalanceOrig`, `newbalanceDest`):**
  - When `oldbalanceOrg > 0` and `newbalanceOrig == 0` (`1,520,581` transactions), the fraud rate jumps to **0.5269%** (**4.08x** vs. `0.0042%` when not drained).
  - Deriving `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg` yields an artificial single-feature ROC-AUC of **0.8893** (`IV = 5.37`). In real-time checkout (Module 6 API), post-transaction balances do **not exist** prior to authorization. **Policy:** Exclude `newbalanceOrig`, `newbalanceDest`, and any derived `errorBalance*` features from all production real-time models (optionally logging an offline post-settlement ablation in Module 5 solely for academic comparison).
- **Anti-Leakage Guardrail:** All 15 synthetic contextual/derived variables stay strictly below the `0.85` single-feature ROC-AUC ceiling (Figure 6).

![Stage 5 Leakage Audit](../reports/figures/eda_06_leakage_and_signal_audit.png)

---

## 7. Stage 6 — Multicollinearity & Deep Learning (`Tabular ResNet`) Representation Readiness

### 7.1 Spearman Rank Correlation & Collinearity Audit
| Feature 1 | Feature 2 | Spearman r | Downstream Handling |
| --- | --- | ---: | --- |
| `oldbalanceDest` | `newbalanceDest` | 0.9316 | Excluded post-settlement (`newbalanceDest`) in real-time API |

Among all pre-authorization features, **no pair exceeds `|Spearman r| >= 0.80`** (the strongest legitimate link is `ip_billing_mismatch` vs. `ip_to_billing_distance_km` at `r = 0.45`), indicating low redundancy across the behavioral and monetary feature space.

![Stage 6 Correlation Matrix](../reports/figures/eda_07_correlation_matrix.png)

### 7.2 PyTorch `Tabular ResNet` Specification (Module 5 DL Branch)
To represent the Deep Learning branch cleanly without bloating deployment memory, Module 5 will implement a **Tabular ResNet with Entity Embeddings** (`src/models/tabular_resnet.py`, exportable to ONNX Runtime for Module 6):

| Categorical Feature | Cleaned Cardinality | Vocab Size (`+UNK`) | Recommended `emb_dim` |
| --- | ---: | ---: | ---: |
| `type` | 5 | 6 | 4 |
| `channel_cleaned` | 3 | 4 | 4 |
| `browser_family` | 6 | 7 | 4 |
| `billing_country` | 15 | 16 | 7 |
| `shipping_country` | 15 | 16 | 7 |
| `ip_country` | 15 | 16 | 7 |

| Continuous Feature | Observed Skewness | Preprocessing Schedule (`Module 4`) |
| --- | ---: | --- |
| `amount` | 30.99 | `log1p + RobustScaler` |
| `oldbalanceOrg` | 5.25 | `log1p + RobustScaler` |
| `oldbalanceDest` | 19.92 | `log1p + RobustScaler` |
| `account_age_days` | 3.19 | `log1p + RobustScaler` |
| `ip_to_billing_distance_km` | 4.36 | `log1p + RobustScaler` |
| `failed_payment_attempts_24h` | 2.83 | `log1p + RobustScaler` |
| `prior_tx_count_24h` | 1.37 | `StandardScaler / Cyclic` |
| `time_since_last_tx_hours` | 6.14 | `log1p + RobustScaler` |
| `tx_hour_of_day` | -0.61 | `StandardScaler / Cyclic` |

- **Imbalance Loss Calibration:** With global imbalance `1 : 773.7`, Focal Loss (`gamma = 2.0`, `alpha` tuned on Validation around `0.75–0.90` vs. `BCEWithLogitsLoss(pos_weight)` baseline) will be benchmarked against unweighted training + post-hoc calibration.

---

## 8. Stage 7 — Temporal Dynamics, Two-Regime Shift & Monitoring Drift Baseline

### 8.1 Two-Regime Structural Shift & Circadian Artifact
![Stage 7 Temporal Dynamics and Splits](../reports/figures/eda_08_temporal_dynamics_and_splits.png)

1. **Two-Regime Volume Collapse (`step 1..400` vs. `401..743`):**
   - **Regime 1 (`step 1..400`, High-Volume Steady Operations):** **5,787,030 transactions (90.95%)**, averaging **14,468 tx/hr** and **11.19 frauds/hr** (fraud rate = **0.0774%**).
   - **Regime 2 (`step 401..743`, Post-Collapse Sparse Volume):** **575,590 transactions (9.05%)**, collapsing **4.8x** in traffic to **1,678 tx/hr**, while fraud agents persist at **10.89 frauds/hr** (apparent fraud rate spikes to **0.6491%**).
2. **Circadian Volume Artifact (`00h–05h`):** Hours `00:00–05:59` account for only **1.77%** of transaction volume (112,605 rows) yet contain **24.3%** of frauds (`1,996` cases, apparent rate **1.7726%** vs. `0.0995%` daytime) because simulated legitimate shoppers pause overnight. **Risk Policy Caution (Module 8):** Do *not* auto-block late-night orders purely on `is_night_tx`; instead combine `is_night_tx` with behavioral risk scores or apply mild Step-up OTP.

### 8.2 Chronological Split Comparison: Why Option B Replaces Naive 70/15/15 (Option A)

| Protocol | Split | Step Range | Transactions (% Vol) | Fraud Count (% Frauds) | Fraud Rate |
| --- | --- | --- | ---: | ---: | ---: |
| `Option A` | `TRAIN` | 1..322 | 4,433,703 (69.68%) | 3,633 (44.23%) | 0.0819% |
| `Option A` | `VAL` | 323..377 | 973,173 (15.3%) | 570 (6.94%) | 0.0586% |
| `Option A` | `TEST` | 378..743 | 955,744 (15.02%) | 4,010 (48.83%) | 0.4196% |
| `Option B (Recommended)` | `TRAIN` | 1..280 | 3,792,821 (59.61%) | 3,175 (38.66%) | 0.0837% |
| `Option B (Recommended)` | `VAL` | 281..340 | 992,823 (15.6%) | 626 (7.62%) | 0.0631% |
| `Option B (Recommended)` | `TEST_IN_REGIME` | 341..400 | 1,001,386 (15.74%) | 676 (8.23%) | 0.0675% |
| `Option B (Recommended)` | `OOT_DRIFT_STREAM` | 401..743 | 575,590 (9.05%) | 3,736 (45.49%) | 0.6491% |

- **Why Option A Fails Calibration:** Under naive 70/15/15 (`val_start = 323`, `test_start = 378`), `TEST` straddles Regime 2, causing fraud prevalence to jump **7.2x** (`0.0586%` $\rightarrow$ `0.4196%`) even though feature distributions hardly move. Thresholds (`tau_review`, `tau_block`) tuned on `VAL` would be systematically miscalibrated on `TEST`.
- **Why Option B (Recommended) Solves Both Modeling & Monitoring:** Training (`1..280`), Validation (`281..340`), and In-Regime Test (`341..400`) all evaluate strictly forward in time under comparable operating traffic, while **`step 401..743` (`OOT_DRIFT_STREAM`) becomes a realistic production monitoring & prior-shift stress test for Module 7 (Evidently)**!

### 8.3 Entity Repeat Feasibility & Baseline PSI Drift (Option B Reference = `Train 1..280`)

| Entity Key | Unique Entities | Entities with >= 2 Tx | % Tx on Repeat Entity | Max Tx / Entity |
| --- | ---: | ---: | ---: | ---: |
| `nameOrig` | 6,353,307 | 9,298 | 0.29% | 3 |
| `nameDest` | 2,722,362 | 459,658 | 64.44% | 113 |
| `device_id` | 353,604 | 353,086 | 99.99% | 800 |

| Drift-Monitored Feature | Train vs. Val PSI | Train vs. Test In-Regime PSI | Train vs. OOT Drift Stream PSI |
| --- | ---: | ---: | ---: |
| `amount` | 0.01919 | 0.01602 | 0.00234 |
| `oldbalanceOrg` | 0.00154 | 0.00094 | 0.00330 |
| `ip_to_billing_distance_km` | 0.00001 | 0.00001 | 0.00003 |
| `account_age_days` | 0.00001 | 0.00001 | 0.00007 |

All baseline covariate PSI values remain far below the `0.10` warning threshold (`< 0.03`), meaning Module 7 must monitor **both covariate PSI and prediction/prior-shift drift** (rolling predicted fraud rate & review-queue volume) to catch regime collapses like `step > 400`.

---

## 9. Stage 8 — Downstream Engineering Handoff Matrix (Modules 3–8)

| Downstream Module | Concrete Decisions & Specifications Grounded in EDA |
| --- | --- |
| **Module 3 — Data Cleaning** | 1. Normalize `channel` (`strip().lower()` $\rightarrow$ 3 canonical values).<br>2. Replace negative sentinels (`account_age_days < 0`, `ip_to_billing_distance_km < 0`) with `NaN` and preserve explicit flags (`is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`).<br>3. Impute numeric nulls via **Train-fit median**; categorical nulls via `'Unknown'`.<br>4. **Retain** `amount == 0` rows (100% fraud) and extreme `> p99` tail outliers (high fraud lift).<br>5. Drop `isFlaggedFraud` and exclude `newbalanceOrig`/`newbalanceDest` from real-time features. |
| **Module 4 — Feature Engineering & Imbalance** | 1. Apply **Option B Temporal Split** (`Train: 1..280`, `Val: 281..340`, `Test_In_Regime: 341..400`, `OOT_Drift_Stream: 401..743`).<br>2. Engineer leakage-free expanding/rolling historical velocity & aggregation features keyed on `device_id` (99.99% repeat) and `nameDest` (64.44% repeat) — **never** rely on `nameOrig` alone (0.29% repeat).<br>3. Add pre-auth ratios (`amount / (oldbalanceOrg + 1)`), `is_merchant_dest`, `log1p` transforms, and key 2D interactions (`is_new_device * shipping_mismatch`, `failed_attempts * log_amount`, `ip_mismatch / (account_age + 1)`).<br>4. Dual preprocessing: Tree pipeline vs. Linear/DL (`log1p + RobustScaler` + Entity Embeddings).<br>5. Benchmark Class Weights / Focal Loss vs. Controlled Undersampling vs. SMOTE strictly on `Train`. |
| **Module 5 — Modeling (ML + Tabular ResNet DL)** | 1. Benchmark 4 model families: Logistic Regression, Random Forest, XGBoost / LightGBM, and **PyTorch Tabular ResNet (Entity Embeddings + Focal Loss)**.<br>2. Evaluate with **AUC-PR** (primary), `Recall @ FPR <= 1%`, Brier Score, Latency (ms/tx), and **Total Business Cost**.<br>3. Calibrate probabilities on `Val` (Isotonic / Platt) and optimize 2 cost thresholds (`tau_review`, `tau_block`) for 3-tier decisioning. |
| **Module 6 — Real-Time Deployment** | 1. FastAPI `/predict` accepts strictly pre-authorization transaction + session telemetry and serves LightGBM champion + **Tabular ResNet (ONNX Runtime)** challenger.<br>2. Streamlit Fraud Analyst Queue ranks `MANUAL_REVIEW` cases by Expected Dollar Risk (`fraud_prob * amount`). |
| **Module 7 — Model Monitoring** | 1. Compare rolling windows from `OOT_DRIFT_STREAM` (`step 401..743`) + synthetic drift scenario against `Train` reference in Evidently.<br>2. Define retrain triggers across **Covariate PSI (`> 0.20`)**, **Prediction/Prior Drift (`review_rate > 5%`)**, and **Rolling Performance (`AUC-PR drop > 5%` or `FPR > 1.5%`)**. |
| **Module 8 — Risk Policy & Final Report** | Combine model probabilities with high-lift interpretable rules (`failed_attempts >= 4 & amount > 500k`, `new_device & shipping_mismatch`, `TRANSFER/CASH_OUT` balance-drain ratio) into Step-up OTP, Manual Review, and Auto-Block playbooks while avoiding naive night-time blocking. |

---

<!-- P2:FINDING-LOG:START -->
## Finding Log (Task 7)

Generated by `python -m src.eda.finding_log` from the raw PaySim CSV, `reports/eda_tests.json` and `reports/rfm_summary.json`. The same rows are in `reports/eda_findings.csv`. The v2 refresh also reads fraud value and hourly volume from the validation and test cleaned splits.

| ID | Q | Fact (with denominator) | Data-quality issue | Business meaning | Open question | Next action |
|---|---|---|---|---|---|---|
| F01 | Q1 | All 8,213 frauds are TRANSFER (4,097/532,909 = 0.7688%) or CASH_OUT (4,116/2,237,500 = 0.1840%). CASH_IN, DEBIT, PAYMENT (3,592,211/6,362,620 = 56.46% of rows) have 0 fraud. H-a: TRANSFER rate is 4.18x CASH_OUT (Cramer's V 0.0424, reports/eda_tests.json). | PaySim only simulates fraud on two mobile-money rails; card or checkout fraud on PAYMENT does not exist in this data. | Review capacity should go to TRANSFER and CASH_OUT, with TRANSFER weighted more per transaction. | Would a real checkout see fraud on ordinary card payments, which here are always clean? | Report metrics overall and within TRANSFER + CASH_OUT; list the PAYMENT gap under Limitations. |
| F02 | Q1 | Fraud is 0.1291% of transactions but 1.05% of money (12,056,415,428/1,144,392,944,760). H-b: median fraud 441,423 vs legit 74,685 (r = +0.5798). Top 1% of amounts (> 1,615,979, n = 63,627) hold 1,969 frauds, 23.97x the average rate. | Amount is extremely right-skewed; the review cost (4 USD) and false-decline cost (15 USD) are tiny next to it. | Missed fraud dominates the cost, so the queue should be ranked by expected loss (probability x amount). | Do the thresholds still hold if amounts are scaled to typical e-commerce order values? | Keep high-amount outliers (they are signal); pass to P4 for the cost sensitivity with an amount cap (task 13). |
| F03 | Q4 | The largest fraud amount is 10,000,000 and 287/8,213 frauds (3.49%) sit exactly at it. | Simulator cap: fraud never goes above 10,000,000, while 2,443 legit transactions do (largest 92,445,517). | A model can learn 'amount = 10M means fraud', which would not transfer to real data. | How much of the model's recall on large frauds comes from this cap? | Flag to P3 for the leakage checklist (task 18); mention in Limitations. |
| F04 | Q2 | Steps 1-400: 14,468 tx and 11.19 frauds per hour. Steps 401-743: 1,678 tx and 10.89 frauds per hour. H-c: fraud rate 0.0774% -> 0.6491% (8.39x, Cramer's V 0.0457). | Legitimate traffic collapses after step 400 while fraud keeps its pace: a simulator change, not a market event. | Thresholds tuned on the first period will see a much higher fraud share later; the review queue fills faster. | Does the 5% review cap still hold on steps 401-743? | Keep the time split (train 1-280, val 281-340, test 341-400) and use 401-743 for monitoring (task 14). |
| F05 | Q2 | Hours 0-5 (step mod 24) hold 112,605/6,362,620 = 1.77% of transactions but 1,996/8,213 = 24.3% of fraud. | PaySim almost stops legitimate traffic at night while fraud continues: partly a simulator artefact. | Night is a strong risk signal here, but blocking on time alone would hit genuine night shoppers. | Would night still be this risky on a platform with real 24-hour traffic? | Use hour of day only as a model feature, never as a stand-alone block rule. |
| F06 | Q3 | The existing rule isFlaggedFraud flags 16 transactions and catches 16/8,213 frauds (0.19%). Used as the only control on the test split (steps 341-400), it would cost 1,155,529,633 USD (1/676 frauds blocked). The benchmark champion costs 85,005 USD on the same split (reports/modeling_summary.json). | The rule is described as flagging transfers above 200,000, yet it fired only on these few rows. | The current rule protects close to nothing, so the approve-everything baseline is the realistic comparison. | Are there other existing controls (limits, velocity rules) not visible in PaySim? | Fill in the 'beats the legacy rule' line of the CRISP-DM evaluation gate; drop isFlaggedFraud from features. |
| F07 | Q4 | amount = oldbalanceOrg (within 1) for 8,034/8,213 = 97.82% of frauds vs 81/6,354,407 = 0.0013% of legit. | Simulator shortcut: PaySim fraud always empties the account to the cent. | A feature built on it gives near-perfect scores that would not exist in real payments. | Does the model rebuild this shortcut from amount and oldbalanceOrg anyway (top SHAP features)? | Keep the 3 shortcut features excluded; P3 tests a no-balance model in the ablation (task 11). |
| F08 | Q4 | The post-payment field \|newbalanceOrig + amount - oldbalanceOrg\| alone reaches ROC-AUC 0.9061 on all 6,362,620 rows (fraud rows have the smaller error). Sender balances do not add up in 5,000,784/6,362,620 = 78.60% of rows. | newbalanceOrig and newbalanceDest are only known after the payment settles (leakage), and balances are often inconsistent. | A model using them would look strong offline and fail at checkout, where these fields do not exist yet. | Would a real gateway even know the sender's balance before the payment (oldbalanceOrg)? | Exclude newbalance* from features (done in cleaning); mark oldbalance* as 'needs attention' in the leakage checklist. |
| F09 | Q4 | 16 transactions have amount <= 0 and 16/16 of them are fraud. Merchant recipients (M*): 2,151,495 transactions, 0 fraud, 0 with a non-zero recipient balance. | Zero-amount fraud rows are a simulator artefact; merchant balances are never recorded. | Dropping 'invalid' zero-amount rows during cleaning would delete real fraud examples. | How would a real system log a 0-value authorisation? | Keep amount <= 0 rows with a flag (cleaning); keep the merchant flag as a feature. |
| F10 | Q3 | Senders (nameOrig) repeat in 0.29% of rows, recipients (nameDest) in 64.44%. RFM on recipients: one-shot high-value recipients have a fraud rate 776.48x the train average, but 'one-shot' is only known afterwards. The real-time version (new recipient AND amount above the train M5 cutoff) flags 0.15% of validation transactions and covers 8.95% of fraud cases and 42.29% of fraud amount (reports/rfm_summary.json). | Sender IDs are almost unique, so sender history cannot be built from PaySim. | Recipient history is the usable behaviour signal: first payments to a new recipient with a large amount deserve review. | Do the model's counterparty features already capture this, or does the rule add something? | Share with P3 (dest_is_new_counterparty, dest_hist_* features); offer the rule to Fraud Ops as an explainable check. |
| F11 | Q1 | The largest 5% of 676 confirmed fraud cases hold 29.21% of fraudulent amount in the in-regime test split. | Amounts reflect the simulator. The denominator is confirmed fraud only. | Case count and financial exposure can favor different review priorities. | Will prioritizing expected losses save more USD for the same analyst hours? | Compare case recall and value recall at equal review capacity. |
| F12 | Q2 | Test has 16,690 transactions/hour on average, 37,843 at p95 and 44,787 at the peak across 60 hours. | PaySim gives hourly steps, without within-hour arrival times. | Queue assessment should carry unresolved review candidates across hours. | How often does an hourly arrival peak exhaust review slots? | Simulate the queue with a staffing curve and an SLA fallback. |
<!-- P2:FINDING-LOG:END -->

## v1 → v2 comparison

The historical full EDA above describes the v1 enriched dataset. The v2 notebook reruns the original-column analysis and adds operating evidence from the cleaned v2 validation and in-regime test splits.

| Measure | v1 baseline | v2 refresh | Source |
| --- | --- | --- | --- |
| Original PaySim rows and fraud cases | 6,362,620 and 8,213 | Unchanged | `reports/eda_findings_facts.json` |
| TRANSFER vs. CASH_OUT risk ratio | 4.18× | 4.18× | `reports/eda_tests.json` |
| Validation RFM rule, case recall and fraud amount recall | 8.95% and 42.29% | 8.95% and 42.29% | `reports/rfm_summary.json` |
| Largest 5% of confirmed fraud cases, share of fraudulent amount | Not in baseline | Validation 33.59%, test 29.21% | `reports/eda_findings_facts.json` |
| Hourly traffic, mean / p95 / peak | Not in baseline at this split granularity | Validation 16,547 / 37,143 / 46,968. Test 16,690 / 37,843 / 44,787. | `reports/eda_findings_facts.json` |

![Share of fraudulent USD by largest confirmed fraud cases](../reports/figures/m2_10_fraud_value_concentration.png)
![Hourly traffic in the validation and test splits](../reports/figures/m2_11_hourly_volume.png)

The value concentration motivates evaluating case recall and value recall together. Hourly traffic counts all transactions. The number sent to review depends on the policy, and queued reviews can carry over across hours.
