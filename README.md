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

# 2. Launch API + Streamlit UI
docker compose up -d
```

- Streamlit Fraud Analyst Console: `http://localhost:8501`
- FastAPI Swagger Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`
- Local API benchmark: p50 86.2 ms, p95 343.1 ms across 500 sequential champion requests on the development machine ([latency run](reports/latency.json)). Re-run from the checkout with `python -m scripts.measure_latency`.
- The deployed model reaches test AP **0.940**, scored by the API code itself. See the [technical handoff](docs/technical_handoff.md), [decision memo](docs/decision_memo.md) and [score audit](reports/score_source_check.json).
- Coverage of every requirement in the brief: [checklist](docs/requirements_coverage.md).

## 3. Retrain from Scratch

Runs on a normal machine, CPU only. No GPU and no Kaggle account are required.

**Requirements:** Python 3.12 for training and analysis (the app itself runs on Python 3.11), [uv](https://docs.astral.sh/uv/) (or pip).
**Seed:** 42 (`RANDOM_SEED` in `src/config.py`).
**Time and RAM:** about 2.5 hours for all 18 stages on 4 CPU cores with 16 GB RAM. The slowest are the imbalance comparison (15 minutes), the tree models (25 minutes), the networks (40 minutes), the ablation (7 minutes) and the cost-sensitive runs (40 minutes). The EDA needs about 7.5 GB of RAM, so do not run it next to another stage.

### Setup

1. Download the PaySim dataset from Kaggle ("Online Payments Fraud Detection Dataset", file `PS_20174392719_1491204439457_log.csv`) and put it in `data/raw/`.
2. Install dependencies:

```bash
uv sync                          # recommended
# or: pip install -r requirements.txt
```

### Run

```bash
python run_pipeline.py --list                 # show the 18 stages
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
| 9 | shap_reference | `src/models/explain_blend.py --reference-only` |
| 10 | serving_replay: score the holdouts with the deployed code | `src/models/serving_replay.py` |
| 11 | explain_blend | `src/models/explain_blend.py` |
| 12 | serving_evidence | `src/models/run_serving_evidence.py` |
| 13 | benchmark_replay: compare all saved models | `src/models/benchmark_replay.py` |
| 14 | ops_capacity: queue and staffing | `src/ops/run_capacity.py` |
| 15 | run_oot_monitoring | `src/monitoring/run_oot_monitoring.py` |
| 16 | ablation: value of each feature group | `src/models/ablation.py` |
| 17 | cost_sensitive: weighting by amount | `src/models/cost_sensitive.py` |
| 18 | threshold_exchange: block threshold measured with labels and amounts | `src/models/threshold_exchange.py` |

The [analyst capacity analysis](docs/ops_capacity.md) evaluates the deployed model
after confirming that its scores align with the corresponding feature rows.

### Configuration (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `FRAUD_OUT_ROOT` | `.` | Root folder for `data/`, `reports/`, `docs/`, `artifacts/` |
| `RAW_DATA_PATH` | `data/raw/PS_20174392719_1491204439457_log.csv` | PaySim CSV location |
| `DATA_VERSION` | `v3` | Data goes to `data/processed/<version>/` |
| `XGB_DEVICE` | `cpu` | Set to `cuda` for GPU training |

### Running on Kaggle (GPU)

```bash
export FRAUD_OUT_ROOT=/kaggle/working
export XGB_DEVICE=cuda
export RAW_DATA_PATH=/kaggle/input/datasets/rupakroy/online-payments-fraud-detection-dataset/PS_20174392719_1491204439457_log.csv
python run_pipeline.py --from-step 6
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
│       ├── streamlit_app.py          # Console entry point: page list and navigation
│       ├── views/                    # Overview, Review queue, Try a payment, Model performance, Staffing, Monitoring
│       ├── components/               # Interactive parts in JavaScript: payment map, case list, risk scale
│       ├── theme.py, theme.css       # Look of the console and chart style
│       ├── assets/world_map.json     # Country outlines from Natural Earth (public domain)
│       └── explain.py                # SHAP → plain-English reasons, expected-loss levels, SLA/age helpers (unit-tested)
├── docs/
│   ├── data_dictionary.{md,xlsx}     # Module 1
│   ├── eda_report.md                 # Module 2
│   ├── cleaning_report.md            # Module 3
│   ├── feature_engineering_report.md # Module 4
│   ├── modeling_report.md            # Module 5
│   ├── monitoring_report.md          # Module 7
│   ├── requirements_coverage.md      # Brief, requirement by requirement
│   ├── final_report.tex              # Older draft; the current report is report/final/main.tex
│   └── presentation_slide_outline.md # Older draft of the slides
├── notebooks/
│   └── 01_eda.ipynb                  # EDA of the original PaySim columns, with outputs
├── reports/
│   ├── monitoring/                   # OOT windows, dashboard and Evidently report
│   └── figures/                      # eda_*, m2 to m7
├── artifacts/                        # Preprocessors, calibrators, thresholds, xgb.joblib, tabular_resnet.onnx
└── src/
    ├── config.py
    ├── data/
    ├── eda/
    ├── features/
    ├── models/
    ├── ops/                          # Queue simulation and staffing
    └── monitoring/
```

### Module → File Map

| Module | Main files |
| --- | --- |
| 1. Business understanding, synthetic data, data dictionary | `src/data/generate_synthetic.py`, `src/data/build_data_dictionary.py`, `docs/data_dictionary.*` |
| 2. EDA | `src/eda/run_eda.py`, `docs/eda_report.md` |
| 3. Cleaning and split | `src/data/clean.py`, `docs/cleaning_report.md` |
| 4. Feature engineering and imbalance | `src/features/build_features.py`, `src/features/imbalance_benchmark.py`, `docs/feature_engineering_report.md`, `src/models/imbalance_matrix.py`, `docs/imbalance_matrix.md` |
| 5. Modeling | `src/models/train_classical.py`, `train_dl.py`, `evaluate_and_explain.py`, `benchmark_replay.py`, `threshold_exchange.py`, `docs/modeling_report.md` |
| 6. Deployment | `app/`, `Dockerfile`, `docker-compose.yml` |
| 7. Monitoring | `src/monitoring/run_oot_monitoring.py`, `docs/monitoring_report.md` |
| 8. Final report | `docs/final_report.tex`, `docs/presentation_slide_outline.md` |

## Module Progress
- **Module 1 (Business Understanding, Synthetic Data & Data Dictionary):** Complete. 6,362,620 payments with 19 synthetic columns for 472,067 customers. The label is read only when attacks are placed. The synthetic columns alone reach ROC-AUC 0.906 on test ([design](docs/synthetic_data_design.md), [leakage report](reports/leakage_multivariate.json)).
- **Module 2 (Exploratory Data Analysis):** Complete. Fraud by type, channel, device, location and time, hypothesis tests, RFM, and a log of 12 findings.
- **Module 3 (Data Cleaning & Split):** Complete. No missing values left, no fraud row lost, time-based split.
- **Module 4 (Feature Engineering & Imbalance):** Complete. 49 features known before approval, six imbalance strategies compared on six models (34 of 36 cells, `docs/imbalance_matrix.md`).
- **Module 5 (Modeling):** Complete. Test AP is 0.940 for the deployed blend, 0.939 for LightGBM, 0.930 for XGBoost, 0.891 for the network, 0.845 for Random Forest and 0.626 for Logistic Regression. Includes calibration, cost thresholds, SHAP, cost-sensitive learning and an ablation of the cost assumptions.
  - **Main optimisation:** the block threshold moved from 70% to 2%. Compared with 70% on the 17 days after validation, fraud that depends on an analyst falls by 88%, from USD 205 million to USD 24.6 million. The price is 951 more legitimate payments blocked, 0.06% of the total. It is [measured with labels and amounts only](docs/modeling_report.md#10-threshold-optimisation-measured-on-the-data).
  - **Check with the imbalance matrix:** 25 single models and blends built from its best settings. None is clearly cheaper than the deployed blend on validation, so it [stays](docs/modeling_report.md#would-a-setting-from-the-imbalance-matrix-do-better).
  - **Extension:** an [adaptive threshold](docs/modeling_report.md#11-extension-an-adaptive-threshold) chosen again each day. In a replay it lowers that figure to USD 11.2 million for 806 more wrong blocks, if labels arrive within a day. The deployed threshold stays fixed.
- **Module 6 (Containerized Deployment — FastAPI + Streamlit):** Complete — local Docker Compose serving `XGBoost` + `TabularResNet ONNX` + SQLite review queue.
- **Module 7 (Model Monitoring):** Complete — 15 out-of-time windows with the deployed model, drift corrected for traffic, AP compared at equal fraud rates, a tested retraining rule and an Evidently report ([monitoring report](docs/monitoring_report.md)).
- **Module 8 (Risk Policy & Final Report):** In progress — [decision memo](docs/decision_memo.md) and [pilot plan](docs/pilot_ab.md) are ready. The current LaTeX report is in [report/final](report/final/main.tex); compile `main.tex` with pdfLaTeX. Names and student IDs are left out here. `docs/final_report.tex`, `report/sections/` and the slide outline are older drafts.
