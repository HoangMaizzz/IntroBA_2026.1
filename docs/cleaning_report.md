# Module 3 — Data Cleaning & Chronological Split Report

## 1. Executive Summary
Following the Module 2 EDA specifications, we executed a strictly **zero-leakage** deterministic cleaning and chronological splitting pipeline over all **6,362,620 transactions** (8,213 frauds). Every anomalous telemetry artifact (missing GeoIP/User-Agent, negative sentinels, and `channel` formatting drift) was resolved, leakage/post-settlement columns were removed, and **100% of rows and fraud labels (including all 16 zero-amount `CASH_OUT` frauds)** were preserved.

---

## 2. Before vs. After Cleaning Audit

| Audit Dimension | Before Cleaning | After Cleaning | Decision & Rationale |
| --- | ---: | ---: | --- |
| Total Rows | 6,362,620 | 6,362,620 | Zero rows dropped; preserves rare fraud labels |
| Total Fraud Labels | 8,213 | 8,213 | 100% label integrity maintained |
| Exact Duplicate Rows | 0 | 0 | Exact duplicates dropped (first kept), recomputed after cleaning |
| `ip_country` Missing | 94,886 | 0 | Imputed with `'Unknown'` + `is_missing_geoip` flag |
| `ip_to_billing_distance_km` Missing | 94,886 | 0 | Train-median (`29.91 km`) + `is_missing_geoip` flag |
| `browser_family` Missing | 50,577 | 0 | Imputed with `'Unknown'` + `is_missing_browser` flag |
| `account_age_days < 0` Sentinel | 5,064 | 0 | Sentinel `-1.0` -> `NaN` -> Train-median (`168.04d`) + `is_missing_age_sentinel` |
| `ip_to_billing_distance_km < 0` Sentinel | 4,342 | 0 | Sentinel `-999.0` -> `NaN` -> Train-median + `is_missing_geoip` |
| `channel` Unique / Non-Canonical | 7 (25,553 noisy) | 3 (0 noisy) | Normalized via `strip().lower()` (`mobile_app`, `web`, `mobile_web`) |
| `amount <= 0` Rows | 16 (16 fraud) | 16 | **Retained**: 100% are confirmed `CASH_OUT` frauds |
| Leakage / Post-Settlement Columns | 3 (`isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`) | 0 | Dropped to prevent target/post-tx leakage in real-time scoring |
| Total `NaN` Cells Across Dataset | 240,349 | 0 | Clean dataset ready for Module 4 |

![Module 3 Before After Cleaning](../reports/figures/m3_cleaning_before_after.png)

---

## 3. Outlier Retention Policy
In line with Module 2 Stage 3 findings (`amount > p99` exhibits **~24x fraud lift**, `ip_to_billing_distance_km > p99` exhibits **~1.4x lift**), **no upper-tail outliers were winsorized or removed** in Module 3. Instead, heavy-tailed skewness is handled cleanly in Module 4 via `log1p + RobustScaler` for Linear/DL models and explicit tail indicators (`is_extreme_amount`).

---

## 4. Option B Two-Regime Chronological Split & Fit-on-Train Imputation
To guarantee zero temporal leakage, splits were partitioned **before** computing median imputation statistics strictly on `train`:

| Split | Step Range | Rows (% Total) | Fraud Count | Fraud Rate | Parquet Size |
| --- | --- | ---: | ---: | ---: | ---: |
| `train` | 1..280 | 3,792,821 (59.61%) | 3,175 | 0.0837% | 232.26 MB |
| `val` | 281..340 | 992,823 (15.6%) | 626 | 0.0631% | 60.36 MB |
| `test_in_regime` | 341..400 | 1,001,386 (15.74%) | 676 | 0.0675% | 60.95 MB |
| `oot_drift_stream` | 401..743 | 575,590 (9.05%) | 3,736 | 0.6491% | 35.8 MB |

- **Persisted Production Artifact:** `artifacts/cleaning_imputers.json` stores the exact Train medians (`account_age_days = 168.0375`, `ip_to_billing_distance_km = 29.9077`) and categorical fallback rules so Module 6 real-time inference applies identical cleaning logic.
- **Served model:** the deployed `artifacts/cleaning_imputers.json` holds medians from the first v2 build (164.35 days and 29.93 km). They were kept because the deployed scores were audited with them. The next retraining should use the medians above.
