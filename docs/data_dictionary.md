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
| account_age_days | Synthetic (computed from customer history) | float32 | days | 0.1 to 2500.0 (sentinel -1.0 ~0.08% noise) | Step of the row minus the account creation time of its synthetic customer. 3.5% of customers start young (exponential, mean 5 days, at most 30). The rest are LogNormal(5.15, 1.02). A new-account fraud makes its customer young: LogNormal(3.5, 1.05) days. 0.08% of rows get the parsing error -1. |
| device_id | Synthetic (customer layer) | string | hashed fingerprint | DEV_<12-hex-chars> | Hashed code of the device used. Each customer has 1, 2 or 3 known devices (shares [0.6, 0.3, 0.1]) and 6% of device slots come from 6,000 shared devices. Any payment has a 7% chance of a one-off device. Fraud uses an unknown device with probability 15% (account takeover), 20% (new account) or 12% (card testing). |
| is_new_device | Synthetic (computed from customer history) | int8 | binary flag | {0, 1} | 1 if this customer has earlier rows and none of them used this device_id. 0 for the customer's first row. It is never drawn from the label. |
| browser_family | Synthetic (customer layer) | string | categorical | {Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless} (~0.8% NaN) | Each customer has a preferred browser, used in 85% of payments. Otherwise it is drawn from [0.44, 0.24, 0.16, 0.08, 0.06, 0.02] (Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless). Same rule for fraud and legitimate rows. 0.8% are missing, as if the user agent was blocked. |
| channel | Synthetic (customer layer) | string | categorical | {mobile_app, web, mobile_web} (~0.4% casing/whitespace noise) | Each customer has a preferred channel, used in 85% of payments. Otherwise it is drawn from [0.5, 0.32, 0.18] (mobile_app, web, mobile_web). Same rule for fraud and legitimate rows. 0.4% get casing or whitespace errors for Module 3 to clean. |
| billing_country | Synthetic (customer layer) | string | ISO-3166 alpha-2 | 15 e-commerce markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID) | One fixed country per customer, drawn from market weights in src/config.py. Same rule for fraud and legitimate rows. |
| shipping_country | Synthetic (customer layer) | string | ISO-3166 alpha-2 | 15 e-commerce markets (same pool as billing_country) | Equals the billing country, but 6% of rows redraw it from the market weights. New-account fraud redraws it from the higher-risk weights with probability 15% (drop address). |
| shipping_billing_mismatch | Synthetic (derived flag) | int8 | binary flag | {0, 1} | 1 if shipping_country differs from billing_country, or if a domestic address mismatch was drawn (8% of rows, such as gifts and office deliveries). |
| ip_country | Synthetic (customer layer) | string | ISO-3166 alpha-2 | 15 e-commerce markets (~1.5% NaN) | Equals the billing country, but 8% of rows redraw it from the market weights (travel, VPN). Account takeover redraws it from the higher-risk weights with probability 10%. 1.5% are missing, as if the lookup timed out. |
| ip_to_billing_distance_km | Synthetic (haversine distance plus noise) | float32 | kilometers | 1.0 to 19500.0 (~1.5% NaN, ~0.07% sentinel -999.0) | Great-circle distance between the centres of ip_country and billing_country plus noise. Inside one country it is LogNormal(3.3, 1.05) km, from 1 to 450. Missing when ip_country is missing. 0.07% of rows get the parsing error -999. |
| failed_payment_attempts_24h | Synthetic (zero-inflated Poisson) | int16 | count (24h) | 0 to 20 | 17% of rows have 1 + Poisson(0.85) failed attempts, the others have 0. Card-testing fraud draws 1 + Poisson(1.5) with probability 30%. |
| prior_tx_count_24h | Synthetic (computed from customer history) | int16 | count (24h) | 0 to 30 | Number of the same customer's payments in the 24 steps before this one, at most 30. It is counted, not drawn, so it rises and falls with total traffic. Monitoring corrects for this. |
| time_since_last_tx_hours | Synthetic (computed from customer history) | float32 | hours | 0.05 to 2160.0 | Hours since the same customer's previous payment, at least 0.05. For a first payment it is the account age in hours, at most 2160. |
| tx_hour_of_day | Derived from Base (step % 24) | int8 | hour (0-23) | 0 to 23 | Circadian hour derived deterministically as step % 24 to capture time-of-day patterns. |
| is_night_tx | Derived from Base (tx_hour_of_day) | int8 | binary flag | {0, 1} | 1 if tx_hour_of_day is in [0, 5] (late-night window), else 0. |

## C. Simulated Telemetry Imperfections & Synthetic Assumptions

| aspect | assumption_and_justification |
| --- | --- |
| Customer Layer | Rows are assigned at random to synthetic customers with 5 to 30 payments each. History columns are then computed from those payments, so they agree with each other. PaySim itself has almost no repeat senders. |
| Fraud Archetype Mixture | Fraud rows are 40% account takeover, 40% new account and 20% card testing. Each type changes a few events, such as the device or the failed attempts. This is the only step that reads isFraud. |
| Anti-Leakage Guardrail | Generation stops if a single drawn numeric column, or all synthetic columns together, exceeds ROC-AUC 0.85. A separate model checks their joint signal on steps 341-400 and excludes out-of-time data. See [the test-window report](../reports/leakage_multivariate.json). |
| Telemetry Noise Injection | Missing GeoIP (1.5%), missing user agent (0.8%), channel casing errors (0.4%) and the values -1 and -999 are added without reading the label. Module 2 audits them and Module 3 cleans them. |
| Temporal Consistency | prior_tx_count_24h, failed_payment_attempts_24h and time_since_last_tx_hours describe the period before the payment, so they are known before approval. |
| Source of the Parameters | All rates are team assumptions listed in [synthetic_parameters.csv](../reports/synthetic_parameters.csv). Lifts on these columns test the system. They are not findings about real fraud. See [the design document](synthetic_data_design.md). |

## D. Business Problem & Key Performance Indicators (KPIs)

| kpi_or_parameter | target_or_value | definition_and_rationale |
| --- | --- | --- |
| Primary ML Metric — AUC-PR (Average Precision) | Maximize (baseline random ~0.0013) | Area under the Precision-Recall curve; robust under extreme class imbalance (<0.2% fraud), unlike ROC-AUC which can appear artificially inflated by massive true negatives. |
| Operational Detection Metric — Recall @ FPR <= 1.0% | FPR <= 1.0% | Share of fraudulent transactions caught while keeping false-positive rate on legitimate orders below 1.0%. |
| Queue Capacity Constraint — Manual Review Rate | <= 5.0% of traffic | Upper bound on transactions routed to human fraud analysts in the Streamlit review queue. |
| Cost Matrix — Missed Fraud (FN) | amount + $25.00 chargeback fee | Direct financial loss of undetected fraudulent order plus processor chargeback/dispute fee. |
| Cost Matrix — Manual Review Cost | $4.00 / reviewed order | Analyst labor and tooling cost for transactions in [tau_review, tau_block). |
| Cost Matrix — False Decline Friction (FP Auto-Block) | $15.00 / blocked legit order | Lost margin and customer churn/insult cost from incorrectly auto-blocking a legitimate buyer. |
| Operations KPI — Net USD Saved per Analyst-Hour | Maximize on validation | Net savings against no analysts, divided by paid analyst hours. It shows whether one more analyst pays off. |
| Operations Assumption — Analyst Capacity | 10 cases per hour at $25.00 per hour, decision within 4 hours | Limits how many cases people can check each hour in the queue simulation. |
| Operations Assumption — One-Time Password (OTP) | stops 70% of fraud alone, 35% of the fraud an analyst missed | Team assumption. A pilot must measure it before the routing optimiser is used on real payments. |
| Primary Business KPI — Net Financial Loss Avoided | Maximize vs. Do-Nothing & Legacy Rule Baseline | Total fraud dollar exposure prevented minus review and false-decline friction costs. |
