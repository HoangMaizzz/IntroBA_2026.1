# Module 1-2: Data Foundation (P1: data engineering)

> **Older draft.** Written for data v2 and not updated for v3. The current report is in [report/final](../final/main.tex). Take numbers from the [modeling report](../../docs/modeling_report.md) and the other files in `docs/` when the final report is written.

Data version: **v2**. All numbers are quoted from files in `reports/`; the source is given in brackets.

## 1. Synthetic contextual data

### What was done and why

PaySim is a mobile-money simulator. It has amounts, balances and transaction types, but no device, IP, address or account-age fields, which an e-commerce risk team uses. To give the system an e-commerce schema (API input, analyst console, SHAP reasons, drift monitoring), we generated 15 columns and attached them to the 6,362,620 PaySim rows, which contain 8,213 frauds, a rate of 0.129% (`reports/synthetic_generation_summary.json`).

The first generator drew each column from a different distribution for fraud and legitimate rows, so the columns leaked the label. The v2 generator works differently:

- Customers, devices, geography, browser, channel and failed attempts are generated without the label.
- Fraud enters only through behavioural events (account takeover, new mule account, velocity or card testing). These are injected in one function, `_inject_fraud_events`, and it is the only place `isFraud` is read during generation.
- History columns (`account_age_days`, `prior_tx_count_24h`, `time_since_last_tx_hours`, `is_new_device`) are computed from each customer's history.
- Every parameter is recorded with its source. All are team assumptions (`reports/synthetic_parameters.csv`, `docs/synthetic_data_design.md`).

This supports KPI measurement without letting the model read the answer from planted columns.

### Results

Leakage test: a model trained **only on the synthetic columns** (train step <= 340, test step > 340).

| Measure                                        | Value | Source                                        |
| ---------------------------------------------- | ----: | --------------------------------------------- |
| ROC-AUC, synthetic columns only, v2            | 0.717 | `reports/leakage_multivariate.json`         |
| ROC-AUC with fraud events switched off (floor) | 0.641 | `reports/leakage_multivariate.json`         |
| AUC added by fraud events                      | 0.076 | `reports/leakage_multivariate.json`         |
| ROC-AUC, v1 generator                          | 0.889 | earlier team figure, not recomputed           |
| Fraud lift in accounts aged 0-7 days           | 1.08x | `reports/synthetic_generation_summary.json` |

Single-feature directional AUC in v2: `prior_tx_count_24h` 0.633, `time_since_last_tx_hours` 0.667, `account_age_days` 0.619, `is_new_device` 0.569, `failed_payment_attempts_24h` 0.531, `shipping_billing_mismatch` 0.514, `ip_to_billing_distance_km` 0.513 (`reports/synthetic_generation_summary.json`).

### Business meaning and limitations

- **The floor of 0.641 is not label leakage.** The generator never reads `isFraud` for those columns. It comes from PaySim's own time structure: fraud is concentrated in some steps, which changes how many transactions each customer has around that time. The same effect gives `tx_hour_of_day` an AUC of 0.659.
- The target range for the AUC (0.70-0.75) is a team assumption set after measuring the floor. It is not derived from industry data.
- Synthetic customers are not linked to PaySim `nameOrig`, so balances do not match a customer's history.
- Because the signal is a generator assumption, any lift or rule built on these columns is a **stress test for the system, not a finding about real fraud**. This applies to the lifts 11.69x, 32.98x and 122.12x and to the Tier 2b and Tier 3 playbook rules reported on v1. They must be recomputed on v2 or labelled "generator assumption".

## 2. Data quality scorecard

### What was done and why

The scorecard checks the seven data-quality dimensions on the raw PaySim file and on the enriched file. Trustworthy inputs matter for every KPI that is computed from the data, such as fraud loss and review rate.

### Results (v2 enriched file, 6,362,620 rows)

| Dimension    | Check                                                                  |          Value | Verdict                 |
| ------------ | ---------------------------------------------------------------------- | -------------: | ----------------------- |
| Completeness | lowest non-null share, any column (`ip_country`)                     |         98.51% | Fail, fixed in cleaning |
| Completeness | `ip_country` and `ip_to_billing_distance_km` missing               | 1.49% (94,886) | Fail, fixed in cleaning |
| Completeness | `browser_family` missing                                             | 0.79% (50,577) | Pass                    |
| Uniqueness   | exact duplicate rows                                                   |              0 | Pass                    |
| Validity     | negative amount, unknown type, step outside 1-743, `isFraud` not 0/1 |         0 each | Pass                    |
| Validity     | `account_age_days` sentinel (< 0)                                    |          5,064 | Fail, fixed (C05)       |
| Validity     | `ip_to_billing_distance_km` sentinel (< 0)                           |          4,342 | Fail, fixed (C06)       |
| Validity     | `channel` outside 3 canonical values                                 |         25,553 | Fail, fixed (C01)       |
| Integrity    | merchant destination with nonzero balance, or outside PAYMENT          |              0 | Pass                    |
| Consistency  | sender balance mismatch, type-aware                                    |         56.60% | Fail, accepted          |
| Consistency  | receiver balance mismatch (TRANSFER, CASH_OUT, DEBIT, non-merchant)    |          9.71% | Fail, accepted          |
| Accuracy     | no ground-truth source                                                 |            n/a | N/A                     |
| Timeliness   | simulated data                                                         |            n/a | N/A                     |

Source: `reports/data_quality.json`.

Balance inconsistency in detail (raw PaySim, `reports/data_quality.json`):

- Sender mismatch by type: CASH_IN 0.0024%, CASH_OUT 88.54%, DEBIT 28.44%, PAYMENT 51.18%, TRANSFER 95.24%.
- Rows with `oldbalanceOrg = 0` and `amount > 0` are 33.04% of all rows. Among rows with a nonzero old balance, the sender mismatch is still 78.84% for CASH_OUT and 89.85% for TRANSFER.
- The fraud rate is 0.0012% when `oldbalanceOrg = 0` and 0.192% otherwise.

### Business meaning and limitations

- **Decision:** all rows are kept. `newbalanceOrig` and `newbalanceDest` are dropped from the model because they are only known after settlement. `oldbalanceOrg` and `oldbalanceDest` remain features, but are flagged as needing attention, because a real checkout gateway often does not know the payer's balance. The ablation (Job 11) measures how much the model relies on them.
- `oldbalanceOrg = 0` is a strong PaySim-specific signal (the zero-balance third of the data contains almost no fraud). It would not carry over to a real e-commerce checkout.
- The mechanism behind the missing values: GeoIP timeouts come from the system, so roughly MCAR. A blocked browser may be MNAR (a fraudster may hide the user agent), so the flag `is_missing_browser` is kept as a feature instead of only imputing.
- Accuracy and timeliness cannot be measured on simulated data. In production, measure the delay from transaction to feature availability and from transaction to chargeback label.

## 3. Cleaning audit log

### What was done and why

Each cleaning decision has one row in the audit log with rows and fraud totals before and after, so every change to the data is traceable (`reports/audit_log.csv`, 15 columns, steps C00-C14).

### Results

All 6,362,620 rows and all 8,213 fraud labels were kept; the fraud rate did not change (`reports/cleaning_summary.json`). The sixteen rows with `amount <= 0` are all CASH_OUT frauds, and were retained (`reports/cleaning_summary.json`).

| Step | Operation                                                             |     Rows affected |
| ---- | --------------------------------------------------------------------- | ----------------: |
| C00  | drop exact duplicates                                                 |                 0 |
| C01  | `channel` strip and lowercase                                       |            25,553 |
| C02  | flag `is_missing_geoip`                                             |            99,228 |
| C03  | flag `is_missing_browser`                                           |            50,577 |
| C04  | flag `is_missing_age_sentinel`                                      |             5,064 |
| C05  | `account_age_days` < 0 to NaN                                       |             5,064 |
| C06  | `ip_to_billing_distance_km` < 0 to NaN                              |             4,342 |
| C07  | drop `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`       | 0 rows, 3 columns |
| C08  | chronological split (train <= 280, val <= 340, test <= 400, rest OOT) |         6,362,620 |
| C09  | fill NaN with train median `account_age_days`                       |             5,064 |
| C10  | fill NaN with train median `ip_to_billing_distance_km`              |            99,228 |
| C11  | fill `ip_country` with "Unknown"                                    |            94,886 |
| C12  | fill `browser_family` with "Unknown"                                |            50,577 |
| C13  | retain `amount <= 0` rows                                           |         0 changed |
| C14  | duplicate re-check after cleaning                                     |                 0 |

After cleaning: 0 NaN cells, 3 canonical `channel` values (from 7), 0 sentinels, 0 leakage columns present (`reports/cleaning_summary.json`).

![Cleaning before and after](../../reports/figures/m3_cleaning_before_after.png)

### Business meaning and limitations

- The splits are chronological and the median imputers are fitted on train only. A test (`tests/test_cleaning.py`) checks that changing validation or test rows does not change the medians.
- The injected telemetry noise (missing GeoIP, blocked browser, casing drift, sentinels) is simulated, so the cleaning rules are demonstrated on assumed noise, not on observed production noise.

## 4. Data architecture

### What was done and why

The pipeline is organised in layers so every dataset has a clear origin and a folder in the repo (`docs/data_architecture.md`).

| Layer           | Content                          | Path                                  |
| --------------- | -------------------------------- | ------------------------------------- |
| Bronze          | raw PaySim                       | `data/raw/`                         |
| Bronze-enriched | PaySim plus 15 synthetic columns | `data/synthetic/`                   |
| Silver          | cleaned, split by step           | `data/processed/*_clean.parquet`    |
| Gold            | model-ready feature tables       | `data/processed/*_features.parquet` |
| Serving         | SQLite table `transactions`    | `data/runtime/fraud_ops.db`         |

```mermaid
flowchart LR
  A["PaySim CSV"] --> B["Synthetic enrichment"]
  B --> C["Clean and split"]
  C --> D["Features"]
  D --> E["Train and evaluate"]
  E --> F["FastAPI"]
  F --> G["SQLite"]
  G --> H["Analyst console"]
  D --> I["Monitoring"]
```

Data versions: `v1` is the first generator and `v2` the corrected one. v2 files are stored under `data/processed/v2/` and selected with `DATA_VERSION=v2`.

### Business meaning and limitations

- The star schema in the architecture page (`fact_transaction` with time, type, device, account, counterparty and channel dimensions) is a **design, not an implementation**.
- The API does not take `nameOrig`, so serving rows cannot be linked to an account dimension. `device_id` and `nameDest` are optional API inputs, so those links can be empty.
- In production, bronze and silver would live in a data lake and gold in a warehouse, with an online store for real-time history features. This is a proposal.

## 5. Limitations of the data foundation

1. PaySim simulates mobile money, not an e-commerce checkout.
2. The 15 synthetic columns are generator assumptions, and their fraud signal is a team choice (AUC 0.717 against a floor of 0.641).
3. Synthetic customers are not linked to PaySim accounts.
4. About a third of PaySim rows have a zero sender balance, and this property is very informative in PaySim. [VERIFY: PAYMENT contains 0 frauds in this data.]
5. The v1 AUC of 0.889 is an earlier figure that was not recomputed here.

## Slide bullets

- PaySim has no device, IP or address fields, so we generated 15 e-commerce columns.
- v2 removes the label leak: fraud enters only through behavioural events, and synthetic-only AUC falls to 0.717 (floor 0.641).
- Data quality: 5 of 7 dimensions measured. Fixed 25,553 channel errors, 9,406 sentinels and 145,463 missing values. 0 rows lost, 8,213 frauds kept.
- Layered architecture (bronze, silver, gold, serving) with a star schema design for the warehouse.
