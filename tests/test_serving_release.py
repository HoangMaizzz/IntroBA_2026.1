import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app


def test_deployed_champion_matches_twenty_holdout_cases(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "review.sqlite"))
    cases = json.loads(Path("artifacts/demo_transactions.json").read_text(encoding="utf-8"))
    assert len(cases) == 20
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["serving_revision"] == "v2-serving-replay"
        contract = json.loads(Path("artifacts/champion.json").read_text(encoding="utf-8"))
        audit = json.loads(Path("reports/score_source_check.json").read_text(encoding="utf-8"))
        spec = json.loads(Path("artifacts/feature_spec.json").read_text(encoding="utf-8"))
        assert contract["feature_list"] == spec["numeric_cols"] + spec["categorical_cols"]
        assert contract["model_name"] == health["champion_model"] == audit["model_name"]
        assert health["default_thresholds"][contract["model_name"]] == audit["thresholds"]
        for key in ("model_path", "xgb_model_path", "calibrator_path"):
            assert Path(contract[key]).is_file()
        for case in cases:
            response = client.post("/predict", json={"transaction": case["transaction"], "log_to_queue": False})
            assert response.status_code == 200
            result = response.json()
            assert result["model_name"] == health["champion_model"]
            assert result["decision"] == case["decision"]
            assert result["calibrated_probability"] == pytest.approx(case["offline_probability"], abs=1e-6, rel=0)


def test_public_scoring_does_not_write_shared_demo_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "public.sqlite"))
    monkeypatch.setenv("FRAUD_READ_ONLY", "1")
    case = json.loads(Path("artifacts/demo_transactions.json").read_text(encoding="utf-8"))[0]
    with TestClient(app) as client:
        response = client.post("/predict", json={"transaction": case["transaction"]})
        assert response.status_code == 200
        assert client.get("/health").json()["logged_transactions"] == 0
        assert client.post("/admin/reset_demo").status_code == 403
