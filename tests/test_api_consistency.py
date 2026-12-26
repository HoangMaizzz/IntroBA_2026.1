"""Check the serving champion against stored v2 held-out scores."""
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.main import app


FIXTURE = Path(__file__).parent / "fixtures" / "golden_20.parquet"


@pytest.mark.skipif(not FIXTURE.is_file(), reason="Generate the v2 fixture with scripts.make_golden_fixture")
def test_champion_matches_offline_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "ops.db"))
    cases = pd.read_parquet(FIXTURE).astype(object)
    cases = cases.where(pd.notna(cases), None)
    assert len(cases) == 20
    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        model = health.json()["champion_model"]
        for row in cases.to_dict(orient="records"):
            score = row.pop("offline_prob")
            row.pop("offline_decision")
            thresholds = health.json()["default_thresholds"][model]
            decision = ("AUTO_BLOCK" if score >= thresholds["tau_block"] else
                        "MANUAL_REVIEW" if score >= thresholds["tau_review"] else "AUTO_APPROVE")
            response = client.post("/predict", json={
                "transaction": row, "model_name": model, "log_to_queue": False,
            })
            assert response.status_code == 200
            result = response.json()
            assert result["calibrated_probability"] == pytest.approx(score, abs=1e-6, rel=0)
            assert result["decision"] == decision
            assert result["suggested_route"] in {
                "AUTO_BLOCK": {"block"}, "AUTO_APPROVE": {"approve"},
                "MANUAL_REVIEW": {"approve", "otp", "review_and_otp"},
            }[decision]
