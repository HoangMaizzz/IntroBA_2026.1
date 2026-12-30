"""Exercise request validation, decisions and the review store without training."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.predictor import FraudPredictor
from app.api.schemas import TransactionRequest

api = importlib.import_module("app.api.main")
TRANSACTION = {"type": "TRANSFER", "amount": 1025, "oldbalanceOrg": 1800, "oldbalanceDest": 200}
REVIEW, BLOCK = 0.25, 0.75


@pytest.fixture
def serving(monkeypatch, tmp_path):
    # Use the actual scoring decision and feature preparation with fixed, controllable scores.
    predictor = FraudPredictor.__new__(FraudPredictor)
    predictor.thresholds = {"xgb": {"tau_review": REVIEW, "tau_block": BLOCK}}
    predictor.selection_meta = {"champion_model_key": "xgb"}
    predictor.feature_spec = {"total_model_features": 5}
    predictor.probability = REVIEW

    def score(records):
        probs = {"xgb": np.full(len(records), predictor.probability)}
        return probs, probs, pd.DataFrame(index=range(len(records)))

    monkeypatch.setattr(predictor, "predict_batch_arrays", score)
    monkeypatch.setattr(predictor, "explain_single", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(api, "FraudPredictor", lambda **_kw: predictor)
    db = tmp_path / "review" / "isolated.db"
    policy = tmp_path / "champion.json"
    policy.write_text(json.dumps({
        "model_name": "xgb", "revision": "test", "tau_review": REVIEW, "tau_block": BLOCK,
    }), encoding="utf-8")
    monkeypatch.setenv("FRAUD_CHAMPION_POLICY_PATH", str(policy))
    monkeypatch.setenv("FRAUD_DB_PATH", str(db))
    with TestClient(api.app) as client:
        yield client, predictor, db


@pytest.mark.parametrize("field", ["amount", "oldbalanceOrg", "oldbalanceDest"])
def test_required_transaction_field(serving, field):
    client, _, _ = serving
    payload = {k: v for k, v in TRANSACTION.items() if k != field}
    response = client.post("/predict", json={"transaction": payload})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


@pytest.mark.parametrize(("field", "value"), [
    ("amount", -1), ("oldbalanceOrg", -1), ("oldbalanceDest", -1), ("type", "UNSUPPORTED"),
    ("is_new_device", 2), ("tx_hour_of_day", 24), ("prior_tx_count_24h", -1),
    ("dev_hist_tx_count", -1), ("time_since_last_tx_hours", -1),
])
def test_rejects_invalid_values(serving, field, value):
    client, _, _ = serving
    response = client.post("/predict", json={"transaction": {**TRANSACTION, field: value}})
    assert response.status_code == 422


@pytest.mark.parametrize(("prob", "decision"), [
    (REVIEW - 0.001, "AUTO_APPROVE"), (REVIEW, "MANUAL_REVIEW"),
    (BLOCK - 0.001, "MANUAL_REVIEW"), (BLOCK, "AUTO_BLOCK"),
])
def test_threshold_boundaries(serving, prob, decision):
    client, predictor, _ = serving
    predictor.probability = prob
    response = client.post("/predict", json={"transaction": TRANSACTION, "log_to_queue": False})
    assert response.status_code == 200
    assert response.json()["decision"] == decision


def test_health_and_db_location(serving):
    client, _, db = serving
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["logged_transactions"] == 0
    assert db.is_file()


def test_review_queue_and_disposition(serving):
    client, _, _ = serving
    response = client.post("/predict", json={"transaction": TRANSACTION})
    assert response.status_code == 200
    tx_id = response.json()["tx_id"]
    queued = client.get("/queue", params={"disposition": "PENDING"}).json()
    assert [row["tx_id"] for row in queued] == [tx_id]
    done = client.post(f"/queue/{tx_id}/disposition", json={
        "disposition": "FALSE_POSITIVE", "analyst_note": "Reviewed",
    })
    assert done.status_code == 200
    assert done.json()["disposition"] == "FALSE_POSITIVE"
    assert client.get("/queue", params={"disposition": "PENDING"}).json() == []


def test_queue_order(serving):
    client, predictor, _ = serving
    ids = {}
    for name, prob, amount in (("oldest", 0.4, 100), ("large", 0.3, 9000), ("likely", 0.7, 200)):
        predictor.probability = prob
        ids[client.post("/predict", json={"transaction": {**TRANSACTION, "amount": amount}}).json()["tx_id"]] = name

    def order(**params):
        return [ids[row["tx_id"]] for row in client.get("/queue", params=params).json()]

    # Waiting cases follow the rule in artifacts/ops_policy.json, which is first in, first out
    assert order(disposition="PENDING") == ["oldest", "large", "likely"]
    assert order(disposition="PENDING", order="prob") == ["likely", "oldest", "large"]
    assert order(disposition="PENDING", order="expected_loss") == ["large", "likely", "oldest"]
    assert order(decision="ALL") == ["likely", "large", "oldest"]
    assert client.get("/queue", params={"order": "random"}).status_code == 422


def test_unknown_disposition_id(serving):
    client, _, _ = serving
    response = client.post("/queue/unknown/disposition", json={"disposition": "CONFIRMED_FRAUD"})
    assert response.status_code == 404


def test_history_status_in_single_and_batch(serving):
    client, _, _ = serving
    known = {**TRANSACTION, "prior_tx_count_24h": 0, "time_since_last_tx_hours": 24,
             "dev_hist_tx_count": 0, "dev_hist_amount_mean": 0, "dev_tx_prev_step": 0}
    single = client.post("/predict", json={"transaction": TRANSACTION, "log_to_queue": False})
    assert single.json()["history_available"] is False
    batch = client.post("/predict_batch", json={"transactions": [TRANSACTION, known]})
    assert batch.status_code == 200
    assert [r["history_available"] for r in batch.json()["results"]] == [False, True]


def test_unknown_history_takes_the_training_median():
    class IdentityScaler:
        center_ = np.array([1.0, 0.8, 7.0, 1.0])

        @staticmethod
        def transform(values):
            return values

    predictor = FraudPredictor.__new__(FraudPredictor)
    predictor.numeric_cols = ["prior_tx_count_24h", "velocity_burst_score",
                              "dev_hist_tx_count", "dev_amount_ratio_to_hist"]
    predictor.categorical_cols = []
    predictor.log1p_set = set()
    predictor.dl_scaler = IdentityScaler()
    predictor.train_medians = dict(zip(predictor.numeric_cols, IdentityScaler.center_))
    predictor.train_p99_amount = 5000
    predictor.age_median = 180
    predictor.dist_median = 25
    unknown = TransactionRequest(**TRANSACTION).model_dump()
    known = {**unknown, "prior_tx_count_24h": 0, "time_since_last_tx_hours": 4,
             "dev_hist_tx_count": 0, "dev_hist_amount_mean": 0, "dev_tx_prev_step": 0}
    tree, tensor, _ = predictor.prepare_feature_matrices([unknown, known])
    assert tree.iloc[0].to_numpy() == pytest.approx(IdentityScaler.center_)
    assert tree.iloc[1]["velocity_burst_score"] == pytest.approx(1 / 4.5)
    assert tree.iloc[1]["dev_amount_ratio_to_hist"] == 1.0  # a device with no past payments is neutral
    assert np.isfinite(tensor).all()
