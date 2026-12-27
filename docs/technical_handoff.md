# Technical handoff

The application scores PaySim-derived demo transactions using the v3 blend of 80% XGBoost and 20% TabularResNet. The [serving replay audit](../reports/score_source_check.json) identifies the Parquet files, model artifacts, score archive and thresholds by version and checksum. AP on the chronological test split is 0.940 when the API code scores it. Use this value for the deployed release.

## Quick verification

From the repository root with Python 3.11, install the serving dependencies and start the full demo.

```powershell
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/streamlit_app.py
```

In the **Try a Transaction** tab, the three champion samples yield approve, review and block. Open the review example in **Review Queue**, then inspect **Staffing Capacity** and **Monitoring**. For the standalone API, run `python -m uvicorn app.api.main:app --port 8000` from the repository root. Open `/health` and `/docs` on that service. The [Render configuration](../render.yaml) defines a separate free web service that scores transactions without changing the shared demo queue. [Render FastAPI deployment guide](https://render.com/docs/deploy-fastapi).

## Rebuild the evidence

Use Python 3.12 and the project requirements for the training and analytics pipeline. Obtain the PaySim CSV from the link in the README. The following commands show PowerShell syntax.

```powershell
$env:RAW_DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"
python run_pipeline.py --list          # 18 stages
python run_pipeline.py                 # all stages, about 2.5 hours on 4 CPU cores
python -m src.eda.hypothesis_tests
python -m src.eda.run_rfm
python -m src.quality.quality_scorecard
python -m src.data.leakage_check
python -m src.business.kpi_tree
python -m src.eda.finding_log
python -m scripts.make_golden_fixture
python -m pytest -q
```

Run stages 9 to 12 and `python -m scripts.make_serving_examples` in the serving environment (Python 3.11, `deploy/requirements.txt` plus `pyarrow` and `matplotlib`), so that the saved scores come from the exact code and libraries of the demo. Set `FRAUD_OUT_ROOT` to a separate folder when you only want to experiment. CI runs Python 3.12 for analytics and Python 3.11 for serving.

## Outputs for the report and presentation

| Topic | Source |
| --- | --- |
| Comparison of the seven saved models | [Benchmark replay](../reports/benchmark_replay_v3.json) |
| Other blends, with LightGBM | [Section 2 of the modeling report](modeling_report.md#why-not-blend-xgboost-with-lightgbm), [results](../reports/blend_candidates_v3.json) |
| Training run | [Training summary](../reports/modeling_summary.json) |
| **Main optimisation:** block threshold, measured on the data | [Section 10 of the modeling report](modeling_report.md#10-threshold-optimisation-measured-on-the-data), [results](../reports/threshold_exchange_v3.json) |
| Extension: adaptive block threshold | [Section 11 of the modeling report](modeling_report.md#11-extension-an-adaptive-threshold), [results](../reports/threshold_exchange_v3.json) |
| Coverage of the project brief | [Checklist](requirements_coverage.md) |
| Serving score provenance, guardrails and policy costs | [Serving evaluation](../reports/score_source_check.json) |
| Precision and recall, confusion matrices, cumulative gain | [Operating evidence](../reports/decision_evidence_v3.json) |
| Cost sensitivity | [Table and sources](modeling_report.md#where-the-cost-assumptions-come-from), [one change at a time](../reports/cost_one_way_v3.json), [combined changes](../reports/cost_sensitivity_serving_v3.json) |
| Staffing, incremental value and SLA | [Capacity analysis](../reports/ops_capacity_v3.json), [decision memo](decision_memo.md) |
| Drift, delayed-label performance, retraining rule | [Monitoring report](monitoring_report.md), [OOT metrics](../reports/monitoring/oot_windows.json), [HTML dashboard](../reports/monitoring/oot_dashboard.html) |
| Data definitions | [Data dictionary](data_dictionary.md) |

The HTML dashboard references the repository's figures. Open it from the local checkout for the complete dashboard or use the Streamlit monitoring tab.

Trees and scalers are saved with the training version of scikit-learn, so run `benchmark_replay` in the training environment. Calibrators are saved as plain numbers and work in both.
