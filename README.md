# Real-Time Payment Fraud Detection for an E-Commerce Platform

[![Tests](https://github.com/HoangMaizzz/IntroBA_2026.1/actions/workflows/test.yml/badge.svg?branch=de)](https://github.com/HoangMaizzz/IntroBA_2026.1/actions/workflows/test.yml)

An end-to-end Business Analytics capstone project covering synthetic contextual data engineering, downstream-oriented EDA, cleaning, causal feature engineering, imbalanced learning (Classical ML + **PyTorch TabularResNet Deep Learning**), containerized FastAPI + Streamlit deployment, Evidently AI monitoring, and risk-policy design.

## 1. Live Demo

- **Live app:** https://introba-fraud-detection.streamlit.app (Streamlit Community Cloud, deployed from branch `de`, entry `deploy/streamlit_app.py`; if the app was idle it may take ~30 s to wake up)
- **Demo screenshot:** _TODO: add `docs/img/demo.png`_

## 2. Run the Demo with Prebuilt Artifacts (Docker Compose, no Kaggle needed)

Both the FastAPI scoring API (`:8000`) and the Streamlit Fraud Analyst Console (`:8501`) share one image (`ecommerce-fraud-app:latest`, serving `XGBoost` + `TabularResNet ONNX` via `onnxruntime`). The trained models are already in `artifacts/`.

```bash
# 1. Build the shared serving image
docker compose build

# 2. (Optional) Regenerate the simulated drift scenarios
docker compose run --rm api python -m src.monitoring.run_monitoring

# 3. Launch API + Streamlit UI
docker compose up -d
```

- Streamlit Fraud Analyst Console: `http://localhost:8501`
- FastAPI Swagger Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`
- Local API benchmark: p50 86.2 ms, p95 343.1 ms across 500 sequential champion requests on the development machine ([latency run](reports/latency.json)). Re-run from the checkout with `python -m scripts.measure_latency`.
- The deployed model replay achieved test AP **0.8667**. See the [technical handoff](docs/technical_handoff.md), [decision memo](docs/decision_memo.md) and [score audit](reports/score_source_check.json). Benchmark AP **0.9047** belongs to the earlier prediction archive.
- Coverage of every requirement in the brief: [checklist](docs/requirements_coverage.md).

## 3. Retrain from Scratch

Runs on a normal machine, CPU only. No GPU and no Kaggle account are required.

**Requirements:** Python 3.12 for training and analysis (the app itself runs on Python 3.11), [uv](https://docs.astral.sh/uv/) (or pip).
**Seed:** 42 (`RANDOM_SEED` in `src/config.py`).
**Time and RAM:** on 4 CPU cores with 16 GB RAM, stage 1 takes about 1 minute, stage 2 about 4 minutes, stage 3 about 1 minute and stages 11 and 12 under 1 minute each. Stage 2 needs about 7 GB of RAM. Training stages 6 and 7 have not been timed on CPU.

### Setup

1. Download the PaySim dataset from Kaggle ("Online Payments Fraud Detection Dataset", file `PS_20174392719_1491204439457_log.csv`) and put it in `data/raw/`.
2. Install dependencies:

```bash
uv sync                          # recommended
# or: pip install -r requirements.txt
```

### Run

```bash
python run_pipeline.py --list                 # show the 12 stages
python run_pipeline.py                        # run all stages
python run_pipeline.py --to-step 4            # stop after feature building
python run_pipeline.py --from-step 6          # resume from model training
```

If a stage fails, the runner prints the stage number and the exact `--from-step` command to resume.

| Stage | Name | Module |
| --- | --- | --- |
| 1 | generate_enriched_dataset | `src/data/generate_synthetic.py` |
| 2 | run_eda | `src/eda/run_eda.py` |
| 3 | clean_and_split | `src/data/clean.py` |
| 4 | build_features | `src/features/build_features.py` |
| 5 | run_imbalance_and_feature_audit | `src/features/imbalance_benchmark.py` |
| 6 | train_classical_models | `src/models/train_classical.py` |
| 7 | train_dl_models | `src/models/train_dl.py` |
| 8 | evaluate_and_explain | `src/models/evaluate_and_explain.py` |
| 9 | Replay deployed model on v2 holdouts | src/models/serving_replay.py |
| 10 | Optimize staffing and simulate the queue | src/ops/run_capacity.py |
| 11 | Optimise OTP and analyst cases per hour | src/ops/optimal_routing.py |
| 12 | Replay chronological OOT monitoring | src/monitoring/run_oot_monitoring.py |

The [analyst capacity analysis](docs/ops_capacity.md) evaluates the v2 champion
after confirming that its scores align with the corresponding feature rows.

### Configuration (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `FRAUD_OUT_ROOT` | `.` | Root folder for `data/`, `reports/`, `docs/`, `artifacts/` |
| `RAW_DATA_PATH` | `data/raw/PS_20174392719_1491204439457_log.csv` | PaySim CSV location |
| `DATA_VERSION` | `v2` | `v1` writes to `data/processed/`; any other value (e.g. `v2`) writes to `data/processed/<version>/` |
| `XGB_DEVICE` | `cpu` | Set to `cuda` for GPU training |

Example (data version 2): `DATA_VERSION=v2 python run_pipeline.py --from-step 3`

### Running on Kaggle (GPU)

```bash
export FRAUD_OUT_ROOT=/kaggle/working
export XGB_DEVICE=cuda
export RAW_DATA_PATH=/kaggle/input/datasets/rupakroy/online-payments-fraud-detection-dataset/PS_20174392719_1491204439457_log.csv
python run_pipeline.py --from-step 6
```

### Extra experiments

These read `data/processed/v2/` and run outside the numbered pipeline. Results are in sections 2, 7, 8 and 9 of the [modeling report](docs/modeling_report.md).

```bash
python -m src.models.explain_blend     # about 1 minute; also rebuilds artifacts/shap_reference.npz
python -m src.models.cost_sensitive    # about 25 minutes on 4 CPU cores
python -m src.models.ablation          # about 4 minutes; feature groups, 5 draws each
python -m src.models.benchmark_replay  # a few minutes; needs Python 3.11 and deploy/requirements.txt, lightgbm, pyarrow
```

`scripts/kaggle_runner.py` uploads files, runs code and downloads results on a Kaggle notebook (needs `KAGGLE_PROXY_URL` in the environment or `.env`).

### Dependencies

Managed with uv (`pyproject.toml`, `uv.lock`). `requirements.txt` is exported for Docker, Kaggle and CI. After changing dependencies:

```bash
uv add <package>
uv export --no-hashes --no-dev -o requirements.txt
```

`requirements-serving.txt` is the lightweight set used by the Docker image.

## Quy ước làm việc

- Tạo một nhánh `fix/<mã>-<mô-tả>` từ `origin/de` cho mỗi việc. Dùng tên commit dạng `fix(<mã>): <mô tả ngắn>`.
- Trước khi mở PR, chạy `git pull --rebase origin de` và `python -m pytest -q`. Mở một PR vào `de` cho mỗi việc.
- Ghi trong PR vấn đề, thay đổi, lệnh kiểm tra cùng kết quả, và việc còn dang dở. Trưởng nhóm duyệt và merge.
- Theo dõi nội dung và bằng chứng của tám module trong [khung báo cáo](report/outline.md).

## Repository Structure

See the [data architecture](docs/data_architecture.md) for the Bronze, Silver, Gold and Serving layers and the proposed warehouse schema.

```text
├── run_pipeline.py                   # Runs individual or consecutive pipeline stages
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml, uv.lock           # uv dependency management
├── requirements.txt                  # Exported from uv: full research + training deps
├── requirements-serving.txt 
├── app/
│   ├── api/
│   │   ├── main.py                   # FastAPI endpoints (/predict, /queue, /simulate_batch, /stats)
│   │   ├── predictor.py              # XGBoost + TabularResNet ONNX + OOF calibrators + blend SHAP
│   │   ├── schemas.py                # Pydantic v2 pre-authorization schemas
│   │   └── store.py                  # SQLite analyst review-queue store
│   └── ui/
│       ├── streamlit_app.py          # Analyst Console: Review Queue (default), Try a Transaction, Model Health & Policy
│       └── explain.py                # SHAP → plain-English reasons, priority bands, SLA/age helpers (unit-tested)
├── docs/
│   ├── data_dictionary.{md,xlsx}     # Module 1
│   ├── eda_report.md                 # Module 2
│   ├── cleaning_report.md            # Module 3
│   ├── feature_engineering_report.md # Module 4
│   ├── modeling_report.md            # Module 5
│   ├── optimal_routing.md            # Optimised use of OTP and analysts
│   ├── monitoring_report.md          # Module 7
│   ├── requirements_coverage.md      # Brief, requirement by requirement
│   ├── final_report.tex              # Module 8 (LaTeX final technical & business report)
│   └── presentation_slide_outline.md # Module 8 (12-slide presentation blueprint)
├── notebooks/
│   ├── 01_business_and_synthetic_data.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_cleaning_and_feature_engineering.ipynb
│   ├── 04_modeling_ml_vs_dl.ipynb
│   └── 05_monitoring_and_drift_evidently.ipynb
├── reports/
│   ├── monitoring/                   # Evidently HTML reports & monitoring_summary.json
│   └── figures/                      # eda_01..08, m3, m4, m5_01..05, m7_01..02
├── artifacts/                        # Preprocessors, calibrators, thresholds, xgb.joblib, tabular_resnet.onnx
└── src/
    ├── config.py
    ├── data/
    ├── eda/
    ├── features/
    ├── models/
    ├── ops/                          # Queue simulation, staffing, optimal routing
    └── monitoring/
```

### Module → File Map

| Module | Main files |
| --- | --- |
| 1. Business understanding, synthetic data, data dictionary | `src/data/generate_synthetic.py`, `src/data/build_data_dictionary.py`, `docs/data_dictionary.*` |
| 2. EDA | `src/eda/run_eda.py`, `docs/eda_report.md` |
| 3. Cleaning and split | `src/data/clean.py`, `docs/cleaning_report.md` |
| 4. Feature engineering and imbalance | `src/features/build_features.py`, `src/features/imbalance_benchmark.py`, `docs/feature_engineering_report.md` |
| 5. Modeling | `src/models/train_classical.py`, `train_dl.py`, `evaluate_and_explain.py`, `benchmark_replay.py`, `docs/modeling_report.md`, `src/ops/optimal_routing.py`, `docs/optimal_routing.md` |
| 6. Deployment | `app/`, `Dockerfile`, `docker-compose.yml` |
| 7. Monitoring | `src/monitoring/run_oot_monitoring.py`, `docs/monitoring_report.md` |
| 8. Final report | `docs/final_report.tex`, `docs/presentation_slide_outline.md` |

## Module Progress
- **Module 1 (Business Understanding, Synthetic Data & Data Dictionary):** Complete — 6,362,620 rows enriched to 26 columns, per-column checks plus a synthetic-only combination check on test steps 341–400 with ROC-AUC 0.6921 ([leakage report](reports/leakage_multivariate.json)).
- **Module 2 (Exploratory Data Analysis):** Complete — 8-stage audit, Conditional EDA (`TRANSFER+CASH_OUT`), Two-Regime split specification.
- **Module 3 (Data Cleaning & Split):** Complete — zero NaNs, exact row/fraud preservation, Train-fit median imputers, leakage/post-settlement drop.
- **Module 4 (Causal Feature Engineering & Imbalance):** Complete — 42 pre-auth features (PaySim exact-drain shortcuts audited & excluded), dual preprocessors, 4-strategy imbalance benchmark.
- **Module 5 (Modeling):** Complete — seven saved models scored on the same v2 test split. The deployed blend reaches AP 0.867, against 0.856 for the network, 0.824 for LightGBM, 0.808 for XGBoost, 0.711 for Random Forest and 0.288 for Logistic Regression. Includes calibration, cost thresholds, SHAP, cost-sensitive learning and an [optimised action policy](docs/optimal_routing.md) that lowers simulated operating cost by about 31% on test under our OTP assumption.
- **Module 6 (Containerized Deployment — FastAPI + Streamlit):** Complete — local Docker Compose serving `XGBoost` + `TabularResNet ONNX` + SQLite review queue.
- **Module 7 (Model Monitoring):** Complete — 15 out-of-time windows with the deployed model, drift corrected for traffic, AP compared at equal fraud rates, a tested retraining rule and an Evidently report ([monitoring report](docs/monitoring_report.md)).
- **Module 8 (Risk Policy & Final Report):** In progress — [decision memo](docs/decision_memo.md) and [pilot plan](docs/pilot_ab.md) are ready. The LaTeX report and the slide outline still carry older numbers and need an update before submission.
