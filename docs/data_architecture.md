# Data Architecture

Layered view of the fraud-detection data, from raw PaySim to the analyst console. Layer paths are real folders in this repo.

## 1. Layers

| Layer | Content | Path | Produced by |
| --- | --- | --- | --- |
| Bronze | Raw PaySim, unchanged | `data/raw/` | downloaded from Kaggle |
| Bronze-enriched (synthetic) | PaySim plus 15 generated e-commerce columns (device, IP, address, account age, velocity). Design: `docs/synthetic_data_design.md` | `data/synthetic/paysim_enriched.parquet` | stage 1, `src/data/generate_synthetic.py` |
| Silver | Cleaned, deduplicated, imputed, split by step (train, val, test_in_regime, oot_drift_stream) | `data/processed/*_clean.parquet` | stage 3, `src/data/clean.py` |
| Gold | Model-ready feature tables per split | `data/processed/*_features.parquet` | stage 4, `src/features/build_features.py` |
| Serving | SQLite table `transactions`: one row per scored transaction, including the analyst review status (`disposition`, `analyst_note`, `reviewed_at`) | `data/runtime/fraud_ops.db` (override with `FRAUD_DB_PATH`) | `app/api/store.py` |

### Data versions
`DATA_VERSION` selects the generator output. `v1` is stored in `data/synthetic/` and `data/processed/`. Any other value (for example `v2`) is stored in `data/synthetic/<version>/` and `data/processed/<version>/`. `FRAUD_OUT_ROOT` moves the whole tree.

## 2. Data flow

```mermaid
flowchart LR
  A["PaySim CSV<br/>data/raw"] --> B["Stage 1<br/>generate_synthetic"]
  B --> C["Enriched parquet<br/>data/synthetic"]
  C --> D["Stage 3<br/>clean and split"]
  D --> E["Silver<br/>*_clean.parquet"]
  E --> F["Stage 4<br/>build_features"]
  F --> G["Gold<br/>*_features.parquet"]
  G --> H["Stages 5-8<br/>train, evaluate"]
  H --> I["Model artifacts"]
  I --> J["FastAPI<br/>/predict"]
  J --> K["SQLite<br/>fraud_ops.db"]
  K --> L["Streamlit<br/>analyst console"]
  G --> M["Stage 9<br/>monitoring"]
  M --> N["Evidently reports"]
```

## 3. Star schema (analytical warehouse design)

Not implemented in the repo. It shows how the gold layer and the prediction log would be modelled in a warehouse.

```mermaid
erDiagram
  fact_transaction }o--|| dim_time : time_key
  fact_transaction }o--|| dim_type : type_key
  fact_transaction }o--o| dim_device : device_key
  fact_transaction }o--o| dim_account : account_key
  fact_transaction }o--o| dim_counterparty : counterparty_key
  fact_transaction }o--|| dim_channel : channel_key
  fact_review }o--|| fact_transaction : source_tx_id
```

**fact_transaction** (grain: one scored transaction)

| Column | Type | Key | Note |
| --- | --- | --- | --- |
| transaction_key | BIGINT | PK | surrogate key |
| source_tx_id | VARCHAR | unique | `tx_id` from the serving table |
| time_key | INT | FK to dim_time from created_at for serving rows, from step for PaySim rows | |
| type_key | SMALLINT | FK to dim_type | |
| device_key | BIGINT | FK to dim_device | |
| account_key | BIGINT, nullable | FK to dim_account | NULL for serving rows, see notes |
| counterparty_key | BIGINT | FK to dim_counterparty | |
| channel_key | SMALLINT | FK to dim_channel | |
| model_name | VARCHAR(32) | | model that produced the score |
| amount | DECIMAL(18,2) | | |
| score | DOUBLE | | `calibrated_prob` in serving |
| expected_dollar_risk | DOUBLE | | |
| decision | VARCHAR(16) | | AUTO_APPROVE, MANUAL_REVIEW, AUTO_BLOCK |
| is_fraud | BOOLEAN, nullable | | label, NULL until loaded |

**fact_review** (grain: one review per transaction)

| Column | Type | Key |
| --- | --- | --- |
| source_tx_id | VARCHAR | PK, FK to fact_transaction |
| disposition | VARCHAR | |
| analyst_note | VARCHAR | |
| reviewed_at | TIMESTAMP, nullable | |

**Dimensions**

| Table | Columns (type) | Key |
| --- | --- | --- |
| dim_time | time_key (INT), step (INT, PaySim only), timestamp (TIMESTAMP, serving only), hour_of_day (SMALLINT), is_night (BOOLEAN), split (VARCHAR) | PK time_key |
| dim_type | type_key (SMALLINT), type_name (VARCHAR), is_high_risk_type (BOOLEAN) | PK type_key |
| dim_device | device_key (BIGINT), device_id (VARCHAR), first_seen (TIMESTAMP) | PK device_key |
| dim_account | account_key (BIGINT), name_orig (VARCHAR) | PK account_key |
| dim_counterparty | counterparty_key (BIGINT), name_dest (VARCHAR), is_merchant (BOOLEAN) | PK counterparty_key |
| dim_channel | channel_key (SMALLINT), channel_name (VARCHAR) | PK channel_key |

### Notes
- **Linking serving to the warehouse.** The SQLite `transactions` table has no foreign keys to the dimensions. The transaction inputs are stored as JSON in `payload_json`. The warehouse load parses that JSON and takes `device_id` and `nameDest`, then looks up the surrogate keys. Both fields are optional in the API (`TransactionRequest`), so `device_key` and `counterparty_key` are NULL when the caller omits them. `tx_id` is the natural key and is stored on the fact as `source_tx_id`. Time is linked through `created_at`, because the API does not take `step`.
- **`dim_account` is not reachable from serving.** The API does not take `nameOrig` (it is excluded from the model, and repeats on only about 0.29% of PaySim rows), so `account_key` is NULL for serving rows. It can be filled for PaySim analytics rows. Linking serving to accounts would require the API to log an account identifier.
- **Synthetic customers** are not linked to `nameOrig`, so customer-level attributes are not modelled.
- **`is_fraud`** is not available when the API scores a transaction. It is loaded later from the chargeback or settlement feed, joined on `source_tx_id`, and stays NULL until then.
- **`dim_counterparty`** is keyed on `nameDest` because the `dest_*` history features are built on it. `is_merchant` is true when the name starts with `M`.
- **`channel`** is a synthetic column.
- Explanation payloads (`top_risk_factors_json`, `comparison_scores_json`) stay in the serving store and are not part of the star schema.

## 4. Running it for real (proposal)

| Layer | Where it would live | Update | Access |
| --- | --- | --- | --- |
| Bronze and enriched | Data lake (object storage), immutable and versioned | per delivery of new source data | data engineering only |
| Silver | Data lake, parquet | daily batch after cleaning | data engineering, data science |
| Gold | Warehouse (star schema above) | daily batch, plus features computed online for scoring | data science, analysts (read) |
| Serving | Transactional database (replaces SQLite) | real time, one row per scored transaction | API service (write), fraud ops (read and update review status) |

Real-time features such as device and counterparty history need an online store (Redis or a feature store). In this project they are computed in the API process from the data it holds.