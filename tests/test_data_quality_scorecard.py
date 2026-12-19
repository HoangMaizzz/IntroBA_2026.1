import json

import pandas as pd

from src.quality.quality_scorecard import run_scorecard


def test_integrity_checks_both_merchant_balances_and_records_created_at(tmp_path):
    raw_path = tmp_path / "raw.csv"
    out_json = tmp_path / "data_quality.json"
    columns = ["step", "type", "nameDest", "amount", "oldbalanceOrg", "newbalanceOrig",
               "oldbalanceDest", "newbalanceDest", "isFraud"]
    pd.DataFrame([
        [10, "PAYMENT", "M01", 20, 30, 10, 0, 10, 0],
        [10, "PAYMENT", "M02", 20, 30, 10, 10, 0, 0],
        [10, "PAYMENT", "M03", 20, 30, 10, 3, 5, 0],
        [10, "TRANSFER", "C01", 20, 30, 10, 10, 30, 1],
        [10, "CASH_IN", "C02", 20, 30, 50, 30, 10, 0],
    ], columns=columns).to_csv(raw_path, index=False)
    report = run_scorecard(raw_path, tmp_path / "absent.parquet", out_json, tmp_path / "quality.md")
    integrity = [record for record in report["datasets"]["raw"]["records"]
                 if record["dimension"] == "Integrity"]
    assert integrity[0]["value"] == 3
    assert integrity[0]["verdict"] == "Fail"
    assert integrity[1]["value"] == 0
    assert report["created_at"].endswith("+00:00")
    assert json.loads(out_json.read_text(encoding="utf-8"))["created_at"] == report["created_at"]
