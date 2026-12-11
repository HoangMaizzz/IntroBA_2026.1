# Real-Time Payment Fraud Detection for an E-Commerce Platform

An end-to-end Business Analytics capstone project covering synthetic contextual data engineering, downstream-oriented EDA, cleaning, causal feature engineering, imbalanced learning (Classical ML + **PyTorch TabularResNet Deep Learning**), containerized FastAPI + Streamlit deployment, Evidently AI monitoring, and risk-policy design.

## Quickstart — Run Locally with Docker Compose (Modules 6 & 7)

Both the FastAPI real-time scoring API (`:8000`) and Streamlit Fraud Analyst Console (`:8501`) share a single portable container image (`ecommerce-fraud-app:latest`, serving `XGBoost` + `TabularResNet ONNX` via `onnxruntime`):

```bash
# 1. Build the shared serving image
docker compose build

# 2. Generate Module 7 Evidently AI drift reports & monitoring charts
docker compose run --rm api python -m src.monitoring.run_monitoring

# 3. Launch API + Streamlit UI
docker compose up -d
```

- **Streamlit Fraud Analyst Console:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

## Repository Structure

```text
├── Dockerfile
├── docker-compose.yml
├── requirements.txt                  # Full research + training dependencies
├── requirements-serving.txt          # Lightweight container serving + Evidently deps
├── app/
│   ├── api/
│   │   ├── main.py                   # FastAPI endpoints (/predict, /queue, /simulate_batch, /stats)
│   │   ├── predictor.py              # XGBoost + TabularResNet ONNX + OOF calibrators + TreeSHAP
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
│   ├── monitoring_report.md          # Module 7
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
    └── monitoring/
```

## Module Progress
- **Module 1 (Business Understanding, Synthetic Data & Data Dictionary):** Complete — 6,362,620 rows enriched to 26 columns, anti-leakage verified (`ROC-AUC <= 0.85`).
- **Module 2 (Exploratory Data Analysis):** Complete — 8-stage audit, Conditional EDA (`TRANSFER+CASH_OUT`), Two-Regime split specification.
- **Module 3 (Data Cleaning & Split):** Complete — zero NaNs, exact row/fraud preservation, Train-fit median imputers, leakage/post-settlement drop.
- **Module 4 (Causal Feature Engineering & Imbalance):** Complete — 42 pre-auth features (PaySim exact-drain shortcuts audited & excluded), dual preprocessors, 4-strategy imbalance benchmark.
- **Module 5 (Modeling — Classical ML + `TabularResNet` DL):** Complete — LogReg, RF, XGBoost (`Test AUC-PR = 0.9250`), LightGBM (`0.9181`), PyTorch `TabularResNet` Focal (`0.8878`, ONNX `1.67 MB`), Hybrid Blend (`0.9306`), OOF Calibration, Cost Thresholds, TreeSHAP vs. Integrated Gradients.
- **Module 6 (Containerized Deployment — FastAPI + Streamlit):** Complete — local Docker Compose serving `XGBoost` + `TabularResNet ONNX` + SQLite review queue.
- **Module 7 (Model Monitoring & Evidently):** Complete — 10-window drift simulation, PSI/KS/rolling AUC-PR triggers, and interactive Evidently HTML reports.
- **Module 8 (Risk Policy & Final Report):** Complete — LaTeX final report ([docs/final_report.tex](docs/final_report.tex)) and 12-slide outline ([docs/presentation_slide_outline.md](docs/presentation_slide_outline.md)); slides/demo pending.
