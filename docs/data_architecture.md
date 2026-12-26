# Data Architecture

The pipeline turns raw PaySim transactions into features and scores. Academic and model evaluation use those offline outputs. The analyst console uses the serving store to manage scored transactions and review decisions.

## Medallion layers

| Layer | Content | Repository paths | Producer |
| --- | --- | --- | --- |
| Bronze | Original PaySim data | `data/raw/PS_20174392719_1491204439457_log.csv` | Kaggle download configured by `RAW_DATA_PATH` |
| Silver | Transactions enriched with synthetic context, then cleaned and split by PaySim step | `data/synthetic/v3/paysim_enriched.parquet`, `data/processed/v3/*_clean.parquet` | `src/data/generate_synthetic.py`, `src/data/clean.py` |
| Gold | Features by split, saved scores and model evaluation | `data/processed/v3/*_features.parquet`, `artifacts/preds/serving_calibrated_v3.npz`, `reports/score_source_check.json`, `reports/benchmark_replay_v3.json` | `src/features/build_features.py`, `src/models/serving_replay.py`, `src/models/benchmark_replay.py` |
| Serving | SQLite prediction log and analyst review queue backed by the `transactions` table | `data/runtime/fraud_ops.db` | `app/api/store.py`, called by the FastAPI service |

`DATA_VERSION` (default `v3`) names the folder for the Silver and Gold files. `FRAUD_OUT_ROOT` relocates the offline data, artifact and report paths. `RAW_DATA_PATH` and `FRAUD_DB_PATH` configure the raw input and serving database independently.

## Data flow

Solid lines carry data or scores. The dotted line is advice: the API returns the optimiser's route, but the deployed decision stays with the thresholds.

```mermaid
flowchart LR
  A["PaySim CSV"] --> B["generate_synthetic"]
  B --> C["clean and split"]
  C --> D["build_features"]
  D --> E["Train and evaluate"]
  E --> F["Artifacts and calibrated scores"]
  F --> H["FastAPI scoring"]
  F --> G["Queue simulation and staffing"]
  G --> R["Optimal routing: OTP and analyst per hour"]
  R -.->|"routing_policy.json"| H
  H --> I["SQLite prediction log and review queue"]
  I --> J["Streamlit analyst console"]
  D --> K["Monitoring: drift, performance, queue"]
  F --> K
  K -->|"retrain level"| E
  K -->|"operate level"| G
```

The capacity analysis uses the same transactions and score order as model evaluation to estimate how many analysts are needed by hour. The deployed policy orders the review queue by expected loss and applies a step-up OTP when a case expires. The [optimised policy](optimal_routing.md) uses both at once. Net USD saved per analyst-hour is the main operating KPI. Analyst speed, costs and response to OTP are assumptions of the group.

## Components

| Component | Input | Output | Code |
| --- | --- | --- | --- |
| Scoring | One payment, known before approval | Calibrated probability, decision, reasons, suggested route | `app/api/` |
| Decision policy | Probability and two thresholds | Approve, review or block | `artifacts/champion.json` |
| Routing optimiser | Probabilities, amounts, analysts per hour | OTP and analyst cases, staffing | `src/ops/optimal_routing.py` |
| Analyst console | Review queue | Dispositions, with SHAP reasons | `app/ui/` |
| Monitoring | Scores, features, delayed labels, queue history | Level per window: info, operate, investigate, retrain | `src/monitoring/` |

## Warehouse star schema

The proposed schema combines Gold features, scores, dispositions and labels. The fact grain is one scored transaction. `tx_id` is the natural key for serving records, and an offline load would assign a stable transaction ID to each PaySim record.

```mermaid
erDiagram
  dim_time ||--o{ fact_transaction : identifies
  dim_type ||--o{ fact_transaction : classifies
  dim_device |o--o{ fact_transaction : identifies
  dim_account |o--o{ fact_transaction : identifies
  dim_counterparty |o--o{ fact_transaction : identifies
  dim_channel ||--o{ fact_transaction : classifies
  fact_transaction {
    string tx_id PK
    int step "PaySim hour"
    decimal amount "USD equivalent"
    float fraud_probability
    decimal expected_loss_usd
    string decision
    float queue_wait_hours
    boolean isFraud "Nullable until label arrives"
    string model_name
    int time_key FK
    int type_key FK
    bigint device_key FK
    bigint account_key FK
    bigint counterparty_key FK
    int channel_key FK
  }
  dim_time {
    int time_key PK
    timestamp observed_at
    int hour_of_day
    string data_split
  }
  dim_type {
    int type_key PK
    string type_name
  }
  dim_device {
    bigint device_key PK
    string device_id
    timestamp first_seen
  }
  dim_account {
    bigint account_key PK
    string account_id
  }
  dim_counterparty {
    bigint counterparty_key PK
    string counterparty_id
    boolean is_merchant
  }
  dim_channel {
    int channel_key PK
    string channel_name
  }
```

The current SQLite store records `created_at`, `calibrated_prob`, `expected_dollar_risk`, `decision` and review updates. The warehouse load would map `created_at` to the time dimension for serving records and `step` for PaySim records. Optional device and counterparty IDs, and the customer and device history that a feature store would supply, are part of the serving payload. The current API does not accept a sender account ID, so serving rows leave `account_key` empty. The API supplies expected loss, and queue history supplies waiting time. In production the finalized fraud label would arrive later from a settlement or chargeback feed and join on the transaction ID.

## Deployment proposal

Keep Bronze immutable in an object-storage data lake and ingest new drops as they arrive. Write cleaned Silver data and refresh Gold warehouse tables daily. Publish pre-authorization scores and analyst dispositions in real time. Data engineering manages Bronze and Silver. ML engineers use versioned Silver and Gold to train and audit models. Analysts read Gold metrics. Fraud operations use the serving queue and can update case dispositions. The API writes to the serving database.
