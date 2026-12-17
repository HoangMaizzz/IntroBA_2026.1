# Data Dictionary — Real-Time E-Commerce Payment Fraud Detection

Total Columns: **26** (11 Base Kaggle PaySim + 15 Synthetic / Derived Contextual Fields)

## A. Base Kaggle PaySim Columns

| column_name | source | data_type | unit | valid_range | generation_logic_and_assumptions |
| --- | --- | --- | --- | --- | --- |
| step | Base (Kaggle PaySim) | int32 | hours | 1 to 743 (30-day simulation) | Hourly simulation time index from raw PaySim log (1 step = 1 hour). Used for chronological Temporal Split (Train/Val/Test) and velocity windows. |
| type | Base (Kaggle PaySim) | string | categorical | {PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN} | Payment/transaction mechanism from PaySim. Fraud in PaySim concentrates in TRANSFER and CASH_OUT. |
| amount | Base (Kaggle PaySim) | float64 | USD-equivalent currency | > 0.00 (up to ~92.4M) | Transaction monetary amount in local/platform currency units. Heavily right-skewed; drives direct financial exposure in the cost-based evaluation matrix. |
| nameOrig | Base (Kaggle PaySim) | string | identifier | C<digits> (customer ID) | Originating customer account ID from PaySim. High-cardinality identifier; dropped as raw feature, audited for account repeat velocity. |
| oldbalanceOrg | Base (Kaggle PaySim) | float64 | USD-equivalent currency | >= 0.00 | Originating account balance immediately before the transaction (pre-authorization safe). |
| newbalanceOrig | Base (Kaggle PaySim) | float64 | USD-equivalent currency | >= 0.00 | Originating account balance after transaction settlement. Audited in Module 2 for post-settlement leakage risk before deciding real-time serving exclusion. |
| nameDest | Base (Kaggle PaySim) | string | identifier | C<digits> (customer) or M<digits> (merchant) | Recipient account/merchant ID from PaySim. Prefix 'M' denotes merchants; 'C' denotes customer/counterparty accounts (supports counterparty velocity/risk). |
| oldbalanceDest | Base (Kaggle PaySim) | float64 | USD-equivalent currency | >= 0.00 (0 for M* merchants) | Recipient balance before transaction (pre-authorization safe; 0 when recipient is M* merchant). |
| newbalanceDest | Base (Kaggle PaySim) | float64 | USD-equivalent currency | >= 0.00 | Recipient balance after transaction settlement. Audited in Module 2 for post-settlement leakage. |
| isFraud | Base (Kaggle PaySim) | int8 | binary label | {0, 1} | Ground-truth fraud target (1 = fraudulent transaction, 0 = legitimate). |
| isFlaggedFraud | Base (Kaggle PaySim) | int8 | binary legacy rule | {0, 1} | PaySim legacy heuristic flag (>200,000 single transfer attempt). Audited in Module 2 and MUST be excluded from model features to prevent target/rule leakage. |

## B. Synthetic Contextual & Behavioral Columns

| column_name | source | data_type | unit | valid_range | generation_logic_and_assumptions |
| --- | --- | --- | --- | --- | --- |
| account_age_days | Synthetic (NumPy LogNormal Mixture) | float32 | days | 0.1 to 2500.0 (sentinel -1.0 ~0.08% noise) | Legit accounts follow a 2-component mixture: 3.5% genuine new shoppers via Exponential(scale=5d, <=30d) and 96.5% returning shoppers via LogNormal(mu=5.15, sigma=1.02). Fraud blends 3 archetypes: New-Account (40%, LogNormal(2.0, 1.05)), Account Takeover (40%, LogNormal(5.0, 1.05)), and Velocity (20%, LogNormal(3.5, 1.10)). |
| device_id | Synthetic (Faker + BLAKE2b Pool) | string | hashed fingerprint | DEV_<10-hex-chars> | Hashed device fingerprint seeded via Faker user-agent & UUID pools (350k general devices + 6k shared/household/emulator pool). Legit uses shared pool 6%; fraud 26% (heavy-head geometric sampling) to enable realistic device-velocity features in Module 4. |
| is_new_device | Synthetic (Bernoulli by Archetype) | int8 | binary flag | {0, 1} | 1 if device_id has not been previously linked to the customer account. Probabilities: 14% legit, 62% ATO fraud, 42% New-Account fraud, 34% Velocity fraud. |
| browser_family | Synthetic (Faker UA Distribution) | string | categorical | {Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless} (~0.8% NaN) | Client browser/runtime family. Legit skewed to Chrome/Safari (68%); fraud has elevated Other_Headless (13% vs 2%) and MobileWebView (23% vs 16%). ~0.8% missing simulates UA blocking. |
| channel | Synthetic (Categorical Sampling) | string | categorical | {mobile_app, web, mobile_web} (~0.4% casing/whitespace noise) | Checkout channel: legit favors mobile_app (50%); fraud shifts toward web (44%) and mobile_web (26%). Includes ~0.4% casing/whitespace drift ('Web', 'MOBILE_APP') for Module 3. |
| billing_country | Synthetic (Weighted Country Pool) | string | ISO-3166 alpha-2 | 15 e-commerce markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID) | Cardholder billing country sampled from realistic global e-commerce market share weights (identical prior for legit & fraud so country alone is non-leaking). |
| shipping_country | Synthetic (Conditional Country Match) | string | ISO-3166 alpha-2 | 15 e-commerce markets (same pool as billing_country) | Order shipping destination. Matches billing_country in 94% of legit orders and 72% of fraud orders; cross-border mismatches sample from market/risk-tilted destination pools. |
| shipping_billing_mismatch | Synthetic (Composite Risk Flag) | int8 | binary flag | {0, 1} | 1 if shipping_country != billing_country OR domestic shipping/billing street mismatch (8% legit gift/office deliveries vs 26% fraud drop-address divergence). |
| ip_country | Synthetic (Conditional GeoIP) | string | ISO-3166 alpha-2 | 15 e-commerce markets (~1.5% NaN) | GeoIP country of checkout session. Matches billing_country 92% for legit (8% travel/VPN) and 65% for fraud (35% proxy/foreign attacker). ~1.5% NaN simulates GeoIP lookup timeout. |
| ip_to_billing_distance_km | Synthetic (Haversine + Jitter) | float32 | kilometers | 1.0 to 19500.0 (~1.5% NaN, ~0.07% sentinel -999.0) | Great-circle Haversine distance between ip_country and billing_country centroids plus intra-country log-normal jitter (1–450 km when same country). Missing when ip_country is NaN. |
| failed_payment_attempts_24h | Synthetic (Zero-Inflated Poisson) | int16 | count (24h) | 0 to 20 | Declined payment attempts in prior 24h. Zero for 83% of legit orders (17% draw 1 + Poisson(0.85)) vs 55% New/ATO and 32% Velocity/Card-Testing fraud; positive fraud counts drawn from shifted Poisson(1.6 / 3.2). |
| prior_tx_count_24h | Synthetic (Poisson Velocity) | int16 | count (24h) | 0 to 30 | Pre-transaction 24h order frequency on account: Poisson(0.55) for legit; Poisson(0.9 / 1.4 / 3.1) for ATO / New-Account / Velocity fraud. |
| time_since_last_tx_hours | Synthetic (LogNormal Recency) | float32 | hours | 0.02 to 2160.0 | Elapsed hours since customer's prior transaction. Short bursts in Velocity fraud (median ~2.5h) vs dormant spike in ATO fraud (median ~45h) vs legit (median ~33h). |
| tx_hour_of_day | Derived from Base (step % 24) | int8 | hour (0-23) | 0 to 23 | Circadian hour derived deterministically as step % 24 to capture time-of-day patterns. |
| is_night_tx | Derived from Base (tx_hour_of_day) | int8 | binary flag | {0, 1} | 1 if tx_hour_of_day is in [0, 5] (late-night window), else 0. |

## C. Simulated Telemetry Imperfections & Synthetic Assumptions

| aspect | assumption_and_justification |
| --- | --- |
| Fraud Archetype Mixture | Fraudulent orders are split 40% New-Account Fraud, 40% Account Takeover (established accounts), and 20% Velocity/Card-Testing so no single synthetic attribute trivially separates fraud. |
| Anti-Leakage Guardrail | The generator checks individual synthetic columns. A separate model checks their joint signal on steps 341–400 and excludes out-of-time data. See [the test-window report](../reports/leakage_multivariate.json). The Synthetic_Parameters workbook sheet identifies base-behaviour assumptions and fraud-event assumptions. |
| Telemetry Noise Injection | Realistic production flaws (~1.5% GeoIP NaN, ~0.8% UA NaN, ~0.4% channel casing drift, ~0.15% sentinel -1/-999) are explicitly injected and audited in Module 2 -> cleaned in Module 3. |
| Temporal Consistency | Pre-transaction counters (prior_tx_count_24h, failed_payment_attempts_24h, time_since_last_tx_hours) represent strictly pre-authorization history available before approval. |

## D. Business Problem & Key Performance Indicators (KPIs)

| kpi_or_parameter | target_or_value | definition_and_rationale |
| --- | --- | --- |
| Primary ML Metric — AUC-PR (Average Precision) | Maximize (baseline random ~0.0013) | Area under the Precision-Recall curve; robust under extreme class imbalance (<0.2% fraud), unlike ROC-AUC which can appear artificially inflated by massive true negatives. |
| Operational Detection Metric — Recall @ FPR <= 1.0% | FPR <= 1.0% | Share of fraudulent transactions caught while keeping false-positive rate on legitimate orders below 1.0%. |
| Queue Capacity Constraint — Manual Review Rate | <= 5.0% of traffic | Upper bound on transactions routed to human fraud analysts in the Streamlit review queue. |
| Cost Matrix — Missed Fraud (FN) | amount + $25.00 chargeback fee | Direct financial loss of undetected fraudulent order plus processor chargeback/dispute fee. |
| Cost Matrix — Manual Review Cost | $4.00 / reviewed order | Analyst labor and tooling cost for transactions in [tau_review, tau_block). |
| Cost Matrix — False Decline Friction (FP Auto-Block) | $15.00 / blocked legit order | Lost margin and customer churn/insult cost from incorrectly auto-blocking a legitimate buyer. |
| Primary Business KPI — Net Financial Loss Avoided | Maximize vs. Do-Nothing & Legacy Rule Baseline | Total fraud dollar exposure prevented minus review and false-decline friction costs. |
