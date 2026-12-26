"""FastAPI real-time fraud detection scoring & analyst review-queue backend."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query

from app.api.predictor import FraudPredictor, has_velocity_history
from app.api.schemas import (
    BatchPredictRequest,
    DispositionRequest,
    OpsStatsResponse,
    PredictRequest,
    PredictResponse,
    QueueItem,
)
from app.api.store import FraudOpsStore
from src.config import COST_CONFIG, COUNTRY_METADATA, OpsConfig
from src.ops.optimal_routing import recommend

_predictor: Optional[FraudPredictor] = None
_store: Optional[FraudOpsStore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor, _store
    _predictor = FraudPredictor(artifacts_dir="artifacts")
    path = Path(os.getenv("FRAUD_CHAMPION_POLICY_PATH", "artifacts/champion.json"))
    if not path.is_file():
        raise RuntimeError("Missing artifacts/champion.json. Generate the v2 serving policy first.")
    policy = json.loads(path.read_text(encoding="utf-8"))
    model = policy["model_name"]
    _predictor.thresholds[model] = {key: policy[key] for key in ("tau_review", "tau_block")}
    _predictor.selection_meta.update(
        champion_model_key=model, serving_revision=policy["revision"],
        champion_thresholds=_predictor.thresholds[model],
    )
    _store = FraudOpsStore()
    yield


app = FastAPI(
    title="E-Commerce Real-Time Payment Fraud Detection API",
    version="1.0.0",
    description=(
        "Serves calibrated XGBoost Champion, PyTorch TabularResNet (ONNX), and Hybrid Blend "
        "with TreeSHAP risk attributions and an analyst review-queue store."
    ),
    lifespan=lifespan,
)


def _get_services() -> tuple[FraudPredictor, FraudOpsStore]:
    if _predictor is None or _store is None:
        raise HTTPException(status_code=503, detail="Scoring services not initialized yet.")
    return _predictor, _store


def _read_only() -> bool:
    return os.getenv("FRAUD_READ_ONLY", "0") == "1"


def _require_writable_demo() -> None:
    if _read_only():
        raise HTTPException(status_code=403, detail="Review-queue writes are available in the demo app.")


def _decision_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    probability = row.get("calibrated_prob", row.get("calibrated_probability", 0.0))
    exposure = round(row["expected_dollar_risk"] + COST_CONFIG.chargeback_fee_usd * probability, 2)
    return {"expected_loss_usd": exposure, "priority_score": exposure}


def _suggested_route(pred, model_name: str, probability: float, decision: str,
                     tau_review: Optional[float], tau_block: Optional[float], amount: float) -> Optional[str]:
    """Cheapest expected action from the routing optimiser. Advice only: `decision` stays as deployed.

    The routing policy was fitted to the champion at its own thresholds, so it is silent for anything else.
    """
    policy, default = _routing_policy(), pred.thresholds[model_name]
    changed = any(given is not None and float(given) != float(default[key])
                  for key, given in (("tau_review", tau_review), ("tau_block", tau_block)))
    if not policy or changed or model_name != pred.selection_meta["champion_model_key"]:
        return None
    return recommend(probability, amount, decision != "AUTO_APPROVE", decision == "AUTO_BLOCK", policy)


@lru_cache(maxsize=1)
def _routing_policy() -> Dict[str, Any]:
    path = Path("artifacts/routing_policy.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _queue_item(row: Dict[str, Any]) -> QueueItem:
    created = datetime.fromisoformat(row["created_at"])
    until = datetime.fromisoformat(row["reviewed_at"]) if row["reviewed_at"] else datetime.now(timezone.utc)
    waited = max(0.0, (until - created).total_seconds() / 3600)
    return QueueItem(**row, **_decision_fields(row), waited_hours=round(waited, 4),
                     sla_breached=row["decision"] == "MANUAL_REVIEW" and waited > OpsConfig().sla_hours)


@app.get("/health")
def health() -> Dict[str, Any]:
    pred, store = _get_services()
    return {
        "status": "ok",
        "loaded_models": ["xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"],
        "champion_model": pred.selection_meta["champion_model_key"],
        "serving_revision": pred.selection_meta.get("serving_revision"),
        "total_features": pred.feature_spec["total_model_features"],
        "default_thresholds": pred.thresholds,
        "logged_transactions": store.count_transactions(),
    }


@app.get("/models")
def models_info() -> Dict[str, Any]:
    pred, _ = _get_services()
    summary_path = Path("reports/modeling_summary.json")
    benchmark_summary = []
    if summary_path.exists():
        raw_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in raw_sum.get("benchmark", []):
            benchmark_summary.append({
                "model_key": r["model_key"],
                "model_label": r["model_label"],
                "test_auc_pr": r["test_calibrated_metrics"]["auc_pr"],
                "test_roc_auc": r["test_calibrated_metrics"]["roc_auc"],
                "recall_at_fpr_1pct": r["test_calibrated_metrics"]["recall_at_fpr_1pct"],
                "tau_review": r["test_policy"]["tau_review"],
                "tau_block": r["test_policy"]["tau_block"],
                "review_rate": r["test_policy"]["review_rate"],
                "auto_block_rate": r["test_policy"]["auto_block_rate"],
                "auto_block_fpr": r["test_policy"]["auto_block_fpr"],
                "fraud_catch_rate_combined": r["test_policy"]["fraud_catch_rate_combined"],
                "total_cost_usd": r["test_policy"]["total_cost_usd"],
                "test_net_loss_avoided_usd": r["test_policy"]["net_loss_avoided_usd"],
                "fraud_dollars_prevented_pct": r["test_policy"]["fraud_dollars_prevented_pct"],
                "cpu_latency_ms_per_tx": r["cpu_latency_ms_per_tx"],
                "artifact_mb": r["artifact_mb"],
            })
    audit_path = Path("reports/score_source_check.json")
    serving_test = {}
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        serving_test = audit["splits"]["test"]
    return {
        "serving_test": serving_test,
        "selection_metadata": pred.selection_meta,
        "thresholds": pred.thresholds,
        "benchmark_summary": benchmark_summary,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    pred, store = _get_services()
    payload = req.transaction.model_dump()
    tx_id = f"TX_{uuid.uuid4().hex[:10].upper()}"
    model_name = req.model_name or pred.selection_meta["champion_model_key"]
    res = pred.predict_single(
        payload,
        model_name=model_name,
        tau_review=req.tau_review,
        tau_block=req.tau_block,
    )
    if req.log_to_queue and not _read_only():
        store.insert_transaction(
            tx_id=tx_id,
            model_name=model_name,
            payload=payload,
            calibrated_prob=res["calibrated_probability"],
            decision=res["decision"],
            expected_dollar_risk=res["expected_dollar_risk"],
            top_risk_factors=res["top_risk_factors"],
            comparison_scores=res["comparison_scores"],
        )
    route = _suggested_route(pred, res["model_name"], res["calibrated_probability"], res["decision"],
                             req.tau_review, req.tau_block, payload["amount"])
    return PredictResponse(tx_id=tx_id, **res, **_decision_fields(res), suggested_route=route)


@app.post("/predict_batch")
def predict_batch(req: BatchPredictRequest) -> Dict[str, Any]:
    pred, store = _get_services()
    records = [t.model_dump() for t in req.transactions]
    if not records:
        return {"count": 0, "results": []}

    model_name = req.model_name or pred.selection_meta["champion_model_key"]
    raw_map, cal_map, _ = pred.predict_batch_arrays(records)
    dflt = pred.thresholds[model_name]
    t_rev = float(dflt["tau_review"] if req.tau_review is None else req.tau_review)
    t_blk = float(dflt["tau_block"] if req.tau_block is None else req.tau_block)

    results = []
    for idx, rec in enumerate(records):
        tx_id = f"TX_{uuid.uuid4().hex[:10].upper()}"
        cal_p = float(cal_map[model_name][idx])
        raw_p = float(raw_map[model_name][idx])
        decision = (
            "AUTO_BLOCK"
            if cal_p >= t_blk
            else ("MANUAL_REVIEW" if cal_p >= t_rev else "AUTO_APPROVE")
        )
        exp_risk = round(cal_p * float(rec["amount"]), 2)
        comp = {k: round(float(v[idx]), 6) for k, v in cal_map.items()}
        factors = pred.explain_single(rec, model_name, top_k=5)
        if req.log_to_queue and not _read_only():
            store.insert_transaction(
                tx_id=tx_id,
                model_name=model_name,
                payload=rec,
                calibrated_prob=cal_p,
                decision=decision,
                expected_dollar_risk=exp_risk,
                top_risk_factors=factors,
                comparison_scores=comp,
            )
        results.append({
            "tx_id": tx_id,
            "model_name": model_name,
            "raw_probability": round(raw_p, 6),
            "calibrated_probability": round(cal_p, 6),
            "decision": decision,
            "expected_dollar_risk": exp_risk,
            **_decision_fields({"calibrated_probability": cal_p, "expected_dollar_risk": exp_risk}),
            "suggested_route": _suggested_route(
                pred, model_name, round(cal_p, 6), decision, t_rev, t_blk, float(rec["amount"])),
            "comparison_scores": comp,
            "top_risk_factors": factors,
            "history_available": has_velocity_history(rec),
        })
    return {"count": len(results), "results": results}


@app.post("/simulate_batch")
def simulate_batch(
    n: int = Query(default=25, ge=1, le=200),
    model_name: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Generate and score realistic mixed transactions into the analyst review queue."""
    pred, store = _get_services()
    _require_writable_demo()
    model_name = model_name or pred.selection_meta["champion_model_key"]
    if model_name not in ("xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"):
        raise HTTPException(status_code=400, detail="Unsupported model_name.")

    rng = np.random.default_rng()
    countries = list(COUNTRY_METADATA.keys())
    records: List[Dict[str, Any]] = []

    for _ in range(n):
        tier = rng.choice(["legit", "borderline", "high_risk"], p=[0.56, 0.34, 0.10])
        b_country = str(rng.choice(["US", "GB", "DE", "VN", "SG", "JP", "CA"]))
        if tier == "legit":
            tx_type = str(rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER"], p=[0.45, 0.25, 0.20, 0.10]))
            amt = float(np.round(rng.lognormal(mean=9.5, sigma=1.1), 2))
            old_org = float(np.round(amt + rng.uniform(5000.0, 250000.0), 2))
            old_dest = float(np.round(rng.uniform(0.0, 300000.0), 2))
            rec = {
                "type": tx_type,
                "amount": amt,
                "oldbalanceOrg": old_org,
                "oldbalanceDest": 0.0 if tx_type == "PAYMENT" else old_dest,
                "account_age_days": float(np.round(rng.uniform(90, 1200), 1)),
                "is_new_device": int(rng.random() < 0.10),
                "browser_family": str(rng.choice(["Chrome", "Safari", "Edge"])),
                "channel": str(rng.choice(["mobile_app", "web"], p=[0.65, 0.35])),
                "billing_country": b_country,
                "shipping_country": b_country,
                "shipping_billing_mismatch": 0,
                "ip_country": b_country,
                "ip_to_billing_distance_km": float(np.round(rng.uniform(2, 120), 1)),
                "failed_payment_attempts_24h": 0,
                "prior_tx_count_24h": int(rng.integers(0, 2)),
                "time_since_last_tx_hours": float(np.round(rng.uniform(12, 240), 1)),
                "tx_hour_of_day": int(rng.integers(9, 22)),
                "nameDest": f"M{rng.integers(100000, 999999)}" if tx_type == "PAYMENT" else f"C{rng.integers(100000, 999999)}",
                "dev_hist_tx_count": float(rng.integers(2, 25)),
                "dev_hist_amount_mean": amt * 0.9,
            }
        elif tier == "borderline":
            tx_type = str(rng.choice(["TRANSFER", "CASH_OUT"]))
            amt = float(np.round(rng.uniform(65000, 420000), 2))
            old_org = float(np.round(amt * rng.uniform(1.02, 1.35), 2))
            ip_c = str(rng.choice(countries))
            rec = {
                "type": tx_type,
                "amount": amt,
                "oldbalanceOrg": old_org,
                "oldbalanceDest": float(np.round(rng.uniform(0, 80000), 2)),
                "account_age_days": float(np.round(rng.uniform(4, 45), 1)),
                "is_new_device": 1,
                "browser_family": str(rng.choice(["Chrome", "MobileWebView", "Firefox"])),
                "channel": str(rng.choice(["web", "mobile_web"])),
                "billing_country": b_country,
                "shipping_country": b_country,
                "shipping_billing_mismatch": int(rng.random() < 0.5),
                "ip_country": ip_c,
                "ip_to_billing_distance_km": float(np.round(rng.uniform(250, 4500), 1)),
                "failed_payment_attempts_24h": int(rng.integers(1, 4)),
                "prior_tx_count_24h": int(rng.integers(1, 5)),
                "time_since_last_tx_hours": float(np.round(rng.uniform(0.5, 12.0), 2)),
                "tx_hour_of_day": int(rng.integers(0, 24)),
                "nameDest": f"C{rng.integers(100000, 999999)}",
            }
        else:
            tx_type = str(rng.choice(["TRANSFER", "CASH_OUT"]))
            amt = float(np.round(rng.uniform(350000, 2800000), 2))
            old_org = float(np.round(amt * rng.uniform(1.0, 1.05), 2))
            ship_c = str(rng.choice(["NG", "RU", "BR", "MX"]))
            rec = {
                "type": tx_type,
                "amount": amt,
                "oldbalanceOrg": old_org,
                "oldbalanceDest": 0.0,
                "account_age_days": float(np.round(rng.uniform(0.5, 6.0), 1)),
                "is_new_device": 1,
                "browser_family": str(rng.choice(["Other_Headless", "MobileWebView"])),
                "channel": "web",
                "billing_country": b_country,
                "shipping_country": ship_c,
                "shipping_billing_mismatch": 1,
                "ip_country": ship_c,
                "ip_to_billing_distance_km": float(np.round(rng.uniform(4000, 13000), 1)),
                "failed_payment_attempts_24h": int(rng.integers(3, 8)),
                "prior_tx_count_24h": int(rng.integers(2, 7)),
                "time_since_last_tx_hours": float(np.round(rng.uniform(0.1, 2.5), 2)),
                "tx_hour_of_day": int(rng.integers(1, 6)),
                "nameDest": f"C{rng.integers(100000, 999999)}",
            }
        records.append(rec)

    batch_out = predict_batch(
        BatchPredictRequest(
            transactions=records,
            model_name=model_name,  # type: ignore[arg-type]
            log_to_queue=True,
        )
    )
    counts = {"AUTO_APPROVE": 0, "MANUAL_REVIEW": 0, "AUTO_BLOCK": 0}
    for r in batch_out["results"]:
        counts[r["decision"]] += 1
        # Stagger arrival times over the last 6 hours so queue ages / SLA clocks look like a real shift.
        store.backdate(r["tx_id"], float(rng.uniform(1.0, 360.0)))
    return {"simulated_count": len(records), "decision_counts": counts}


@app.post("/admin/reset_demo")
def reset_demo() -> Dict[str, Any]:
    """Demo helper: wipe the logged transactions / review queue so a presentation can start clean."""
    _require_writable_demo()
    _, store = _get_services()
    return {"deleted_rows": store.reset()}


@app.get("/queue", response_model=List[QueueItem])
def get_queue(
    decision: str = Query(default="MANUAL_REVIEW"),
    disposition: str = Query(default="ALL"),
    limit: int = Query(default=100, ge=1, le=500),
) -> List[QueueItem]:
    _, store = _get_services()
    rows = store.list_queue(decision=decision, disposition=disposition, limit=limit)
    return [_queue_item(r) for r in rows]


@app.post("/queue/{tx_id}/disposition", response_model=QueueItem)
def set_disposition(tx_id: str, body: DispositionRequest) -> QueueItem:
    _, store = _get_services()
    _require_writable_demo()
    updated = store.update_disposition(
        tx_id=tx_id,
        disposition=body.disposition,
        analyst_note=body.analyst_note,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")
    return _queue_item(updated)


@app.get("/stats", response_model=OpsStatsResponse)
def ops_stats() -> OpsStatsResponse:
    _, store = _get_services()
    return OpsStatsResponse(**store.get_ops_stats())
