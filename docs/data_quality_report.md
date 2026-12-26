# Data Quality Report

Data version: **v3**, generated 2026-12-26.

## Scorecard: raw (6,362,620 rows)

`data/raw/PS_20174392719_1491204439457_log.csv`

| Dimension | Metric | Value | Threshold | Verdict | Note |
| --- | --- | ---: | --- | --- | --- |
| Completeness | min non-null share over all columns | 1.0 | >= 0.99 | Pass | worst column: step |
| Uniqueness | exact duplicate rows | 0 | <= 0 | Pass |  |
| Validity | amount < 0 | 0 | <= 0 | Pass |  |
| Validity | type outside the 5 PaySim types | 0 | <= 0 | Pass |  |
| Validity | step outside 1-743 | 0 | <= 0 | Pass |  |
| Validity | isFraud not in {0,1} | 0 | <= 0 | Pass |  |
| Consistency | sender balance mismatch share (type-aware) | 0.566046 | <= 0.01 | Fail (accepted) | type-aware identity; see details by type. newbalance columns are dropped from the model (C07) |
| Consistency | receiver balance mismatch share (TRANSFER/CASH_OUT/DEBIT, non-merchant) | 0.097148 | <= 0.01 | Fail (accepted) | type-aware identity; see details by type. newbalance columns are dropped from the model (C07) |
| Consistency | share of rows with oldbalanceOrg = 0 and amount > 0 | 0.330435 | - | Info | fraud rate in this group vs the rest is in details |
| Integrity | merchant (M...) destination with a nonzero balance | 0 | <= 0 | Pass |  |
| Integrity | merchant destination outside PAYMENT | 0 | <= 0 | Pass |  |
| Accuracy | - | - | - | N/A | simulated data, no ground-truth source |
| Timeliness | - | - | - | N/A | simulated data, not measurable; measure feature and label delay in production |

## Scorecard: enriched (6,362,620 rows)

`./data/synthetic/v3/paysim_enriched.parquet`

| Dimension | Metric | Value | Threshold | Verdict | Note |
| --- | --- | ---: | --- | --- | --- |
| Completeness | min non-null share over all columns | 0.986378 | >= 0.99 | Fail (fixed in cleaning) | worst column: ip_country |
| Uniqueness | exact duplicate rows | 0 | <= 0 | Pass | dropped in clean.py step C00 |
| Validity | amount < 0 | 0 | <= 0 | Pass |  |
| Validity | type outside the 5 PaySim types | 0 | <= 0 | Pass |  |
| Validity | step outside 1-743 | 0 | <= 0 | Pass |  |
| Validity | isFraud not in {0,1} | 0 | <= 0 | Pass |  |
| Consistency | sender balance mismatch share (type-aware) | 0.566046 | <= 0.01 | Fail (accepted) | type-aware identity; see details by type. newbalance columns are dropped from the model (C07) |
| Consistency | receiver balance mismatch share (TRANSFER/CASH_OUT/DEBIT, non-merchant) | 0.097148 | <= 0.01 | Fail (accepted) | type-aware identity; see details by type. newbalance columns are dropped from the model (C07) |
| Consistency | share of rows with oldbalanceOrg = 0 and amount > 0 | 0.330435 | - | Info | fraud rate in this group vs the rest is in details |
| Integrity | merchant (M...) destination with a nonzero balance | 0 | <= 0 | Pass |  |
| Integrity | merchant destination outside PAYMENT | 0 | <= 0 | Pass |  |
| Completeness | ip_country missing share | 0.013622 | <= 0.01 | Fail (fixed in cleaning) | imputed + missing flag in clean.py |
| Completeness | browser_family missing share | 0.00949 | <= 0.01 | Pass | imputed + missing flag in clean.py |
| Completeness | ip_to_billing_distance_km missing share | 0.013622 | <= 0.01 | Fail (fixed in cleaning) | imputed + missing flag in clean.py |
| Validity | account_age_days < 0 (sentinel) | 5,064 | <= 0 | Fail (fixed in cleaning) | C05 |
| Validity | ip_to_billing_distance_km < 0 (sentinel) | 4,350 | <= 0 | Fail (fixed in cleaning) | C06 |
| Validity | channel outside 3 canonical values | 25,553 | <= 0 | Fail (fixed in cleaning) | C01 |
| Accuracy | - | - | - | N/A | simulated data, no ground-truth source |
| Timeliness | - | - | - | N/A | simulated data, not measurable; measure feature and label delay in production |

## Accuracy and timeliness

- **Accuracy: N/A.** The data is simulated, so there is no ground-truth source to compare values against.
- **Timeliness: N/A.** Not measurable on simulated data. In production, measure the delay from transaction to feature availability and from transaction to chargeback label.

## Decision: balance inconsistencies

Using type-aware identities, the sender balance identity fails on 56.6046% of all rows (by type: CASH_IN 0.0024%, CASH_OUT 88.5418%, DEBIT 28.4394%, PAYMENT 51.1769%, TRANSFER 95.2375%). Rows with `oldbalanceOrg = 0` and `amount > 0` are 33.0% of rows and cannot satisfy it for outgoing types. Among rows with a nonzero old balance the mismatch is still: CASH_IN 0.0024%, CASH_OUT 78.8419%, DEBIT 15.9494%, PAYMENT 23.7329%, TRANSFER 89.8531%.

The receiver identity fails on 9.7148% of non-merchant TRANSFER/CASH_OUT/DEBIT rows (by type: CASH_OUT 9.4596%, DEBIT 8.3148%, TRANSFER 10.8955%). CASH_IN receivers fail it on 99.9997%. A reversed identity (`old - amount = new`) fits most of them, since it fails on only 26.2451%, but not all, and the cause of the rest is not established.


## Missingness mechanism

- GeoIP timeout (1.3622% missing in `ip_country`): a lookup timeout, more common in the app. Missing at random given the channel (MAR). Imputed, with the `is_missing_geoip` flag.
- Blocked browser (0.949% missing in `browser_family`): happens only outside the app, at the same rate for fraud and legitimate payments (MAR). In real data it could depend on fraud, because attackers may hide the user agent, so the flag `is_missing_browser` is kept.

See `reports/audit_log.csv` for every cleaning step with before/after counts, and `docs/cleaning_report.md` for the cleaning summary.
