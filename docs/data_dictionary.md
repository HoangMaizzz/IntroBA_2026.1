# Data Dictionary — Real-Time E-Commerce Payment Fraud Detection

Total Columns: **30** (11 Base Kaggle PaySim + 19 Synthetic / Derived Contextual Fields)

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
| customer_id | Synthetic (customer layer) | string | identifier | CUS_<7 digits> | Synthetic customer who makes the payment. PaySim has almost no repeat senders, so payments of the same hour are grouped into sessions of 1 to 3 (shares [0.88, 0.09, 0.03]) and each session goes to a customer. Customers differ in activity and spending level. Used only to look up history, never as a model input. |
| account_age_days | Synthetic (computed from customer history) | float32 | days | 0.1 to 2500.0 (about 0.08% have the error value -1.0) | Hours since the account was created, divided by 24. 5% of customers start young (exponential, mean 10 days, at most 30). The rest follow LogNormal(5.6, 1.0). Mule accounts are young: LogNormal(3.0, 1.0) days at their first payment. |
| device_id | Synthetic (customer layer) | string | hashed fingerprint | DEV_<12 hex characters> | Hashed code of the device used. A customer has 1, 2 or 3 devices (shares [0.35, 0.45, 0.2]). 5% of device slots are shared with other customers, 2.6% of customers switch to a new main device in the month, and 4% of sessions use a device never seen again. Stolen-credential attacks come from the attacker's device in 75% of cases. 50% of attacker sessions reuse one of 300 ring devices. Lookup key only. |
| is_new_device | Synthetic (computed from customer history) | int8 | binary flag | {0, 1} | 1 if this customer has earlier payments and none of them used this device. 0 for the customer's first payment. Computed, never drawn. |
| device_age_hours | Synthetic (computed from customer history) | float32 | hours | 0 to 742 | Hours since this customer first used this device in the data. 0 for a first use. Computed, never drawn. |
| browser_family | Synthetic (customer layer) | string | categorical | {Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless}, some missing | Set by the device: phones use shares [0.7, 0.26, 0.0, 0.0, 0.0, 0.04] and computers [0.7, 0.08, 0.0, 0.12, 0.06, 0.04], in the order of the valid values. The app reports MobileWebView. 15% of attacker devices report an unusual or automated browser. 1.5% of web payments have no user agent. |
| channel | Synthetic (customer layer) | string | categorical | {mobile_app, web, mobile_web} (about 0.4% have casing or spacing errors) | Computers use the web. Phones use the app in 65% of sessions and the mobile site otherwise. 56% of devices are phones. 0.4% get casing or spacing errors for Module 3 to clean. |
| billing_country | Synthetic (customer layer) | string | ISO 3166 alpha-2 | 15 markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID) | One fixed country per customer, drawn from the market weights in src/config.py. Fraud uses the same customers, so the country itself carries no fraud signal. |
| shipping_country | Synthetic (customer layer) | string | ISO 3166 alpha-2 | Same 15 markets | The billing country, except in 3% of sessions. Attackers send goods to another address in 25% (stolen credentials) and 30% (mule account) of attacks. |
| shipping_billing_mismatch | Synthetic (derived flag) | int8 | binary flag | {0, 1} | 1 if the shipping country differs from the billing country, or if the address differs inside the country (9% of sessions, such as gifts and offices). |
| ip_country | Synthetic (customer layer) | string | ISO 3166 alpha-2 | Same 15 markets, some missing | The billing country, except on trips (5% of customers travel 3 to 10 days) and VPN sessions (4%). Stolen-credential attacks redraw it with probability 40%. The lookup fails in 2% of app payments and 1% of web payments. |
| ip_to_billing_distance_km | Synthetic (great-circle distance plus noise) | float32 | kilometres | 1.0 to 19500.0, some missing (about 0.07% have the error value -999.0) | Inside one country: the customer's usual distance, LogNormal(3.3, 0.9), with noise per session, at most 450 km. Between countries: distance between country centres plus noise. Missing when ip_country is missing. |
| failed_payment_attempts_24h | Synthetic (drawn) | int16 | count (24h) | 0 to 20 | Failed attempts before the payment. Each attempt fails with probability 15%, so the count is geometric. In stolen-credential attacks, 35% have 1 + Poisson(1.5) failed attempts. |
| prior_tx_count_1h | Synthetic (computed from customer history) | int16 | count (1h) | 0 to 30 | Earlier payments by the same customer in the same hour. Rows of one hour keep their PaySim order. Counted, never drawn. |
| prior_tx_count_24h | Synthetic (computed from customer history) | int16 | count (24h) | 0 to 60 | Earlier payments by the same customer in the last 24 hours. Counted, never drawn, so it rises and falls with total traffic. |
| time_since_last_tx_hours | Synthetic (computed from customer history) | float32 | hours | 0.25 to 2160.0 | Hours since the same customer's previous payment, at least 0.25. For a first payment it is the account age in hours, at most 2160. |
| is_first_customer_tx | Synthetic (computed from customer history) | int8 | binary flag | {0, 1} | 1 for the customer's first payment in the data, else 0. |
| tx_hour_of_day | Derived from Base (step % 24) | int8 | hour (0-23) | 0 to 23 | Circadian hour derived deterministically as step % 24 to capture time-of-day patterns. |
| is_night_tx | Derived from Base (tx_hour_of_day) | int8 | binary flag | {0, 1} | 1 if tx_hour_of_day is in [0, 5] (late-night window), else 0. |

## C. Simulated Telemetry Imperfections & Synthetic Assumptions

| aspect | assumption_and_justification |
| --- | --- |
| Customers and sessions | Each customer has a spending level, a country, an account age and 1 to 3 devices. History columns are computed from the customer's own payments, so they agree with each other. |
| Fraud attacks | 97% of PaySim frauds are a TRANSFER and a CASH_OUT of the same amount in the same hour. Each pair is one attack on one customer: 60% stolen credentials, 25% mule accounts and 15% manipulated payers. This is the only step that reads isFraud. |
| Honest customers who look unusual | Honest customers also travel, use a VPN, buy new phones, share devices and send gifts. One unusual signal is therefore weak evidence of fraud. |
| Leakage guard | Generation stops if one drawn column alone ranks fraud with a ROC-AUC above 0.8, or if accounts younger than 7 days have a fraud rate more than 20 times the average. |
| Errors in the data | Missing locations, missing browsers, casing errors and the values -1 and -999 are added without reading the label. Module 2 finds them and Module 3 cleans them. |
| Source of the parameters | Rates come from published figures where we found one. The others are team assumptions. Each has its source and reason in [synthetic_parameters.csv](../reports/synthetic_parameters.csv) and [the design document](synthetic_data_design.md). Lifts on these columns test the system. They are not findings about real fraud. |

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
