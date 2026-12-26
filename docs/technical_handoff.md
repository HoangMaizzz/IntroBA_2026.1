# Technical handoff

The application scores PaySim-derived demo transactions using the fixed v2 hybrid blend. The [serving replay audit](../reports/score_source_check.json) identifies the Parquet files, model artifacts, score archive and thresholds by version and checksum. AP on the chronological test split is 0.8667 for the served model replay. Use this value for the deployed release. The 0.9047 result in the original modeling comparison comes from the historical prediction archive.

## Quick verification

From the repository root with Python 3.11, install the serving dependencies and start the full demo.

```powershell
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/streamlit_app.py
```

In the **Try a Transaction** tab, the three champion samples yield approve, review and block. Open the review example in **Review Queue**, then inspect **Staffing Capacity** and **OOT Monitoring**. For the standalone API, run `python -m uvicorn app.api.main:app --port 8000` from the repository root. Open `/health` and `/docs` on that service. The [Render configuration](../render.yaml) defines a separate free web service that scores transactions without changing the shared demo queue. [Render FastAPI deployment guide](https://render.com/docs/deploy-fastapi).

## Rebuild the evidence

Use Python 3.12 and the project requirements for the training and analytics pipeline. Obtain the PaySim CSV from the link in the README. The following commands show PowerShell syntax.

```powershell
$env:DATA_VERSION = "v2"
$env:RAW_DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"
python run_pipeline.py --to-step 4
python -m src.models.serving_replay
python -m src.ops.run_capacity
python -m src.models.run_serving_evidence
python -m src.ops.optimal_routing
python -m src.models.benchmark_replay
python -m src.monitoring.run_oot_monitoring
python -m scripts.make_serving_examples
python -m src.business.kpi_tree
python -m pytest -q
```

Stages 5–8 of `run_pipeline.py` support a full model rebuild, which needs more compute than the artifact replay. Keep the original model artifacts or use a separate `FRAUD_OUT_ROOT` when experimenting with retraining. Capacity and OOT use the Parquet files referenced by the corresponding replay audit. Rerun the scoring stage if the underlying files change. CI exercises Python 3.12 for analytics and Python 3.11 for serving.

## Outputs for the report and presentation

| Topic | Source |
| --- | --- |
| Comparison of the seven saved models on current data | [Benchmark replay](../reports/benchmark_replay_v2.json) |
| Training run and first comparison | [Historical comparison](../reports/modeling_summary.json) |
| Optimised use of OTP and analysts | [Routing document](optimal_routing.md), [results](../reports/optimal_routing_v2.json) |
| Coverage of the project brief | [Checklist](requirements_coverage.md) |
| Serving score provenance, guardrails and policy costs | [Serving (v2) evaluation](../reports/score_source_check.json) |
| Precision and recall, confusion matrices, cumulative gain | [Operating evidence](../reports/decision_evidence_v2.json) |
| Cost sensitivity | [Static cost scenarios](../reports/cost_sensitivity_serving_v2.json) |
| Staffing, incremental value and SLA | [Capacity analysis](../reports/ops_capacity_v2.json), [decision memo](decision_memo.md) |
| Drift, delayed-label performance, retraining rule | [Monitoring report](monitoring_report.md), [OOT metrics](../reports/monitoring/oot_windows.json), [HTML dashboard](../reports/monitoring/oot_dashboard.html) |
| Data definitions | [Data dictionary](data_dictionary.md) |

The HTML dashboard references the repository's figures. Open it from the local checkout for the complete dashboard or use the Streamlit monitoring tab.

`benchmark_replay` loads scikit-learn models saved with version 1.6.1, so run it in the serving environment (Python 3.11, `deploy/requirements.txt` plus `lightgbm` and `pyarrow`).
