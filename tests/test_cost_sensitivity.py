import json
import sys

import numpy as np
import pytest

from src.models.cost_sensitivity import main, run_grid, run_sensitivity
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds


@pytest.fixture
def predictions(tmp_path):
    rng = np.random.default_rng(42)
    labels = np.arange(200) % 10 == 0
    np.savez(tmp_path / "targets_and_amounts.npz", y_val=labels, amt_val=rng.uniform(0, 10000, 200),
             y_test=labels[::-1], amt_test=rng.uniform(0, 10000, 200))
    np.savez(tmp_path / "lgbm.npz", val=.6 * rng.random(200) + .4 * labels,
             test=.6 * rng.random(200) + .4 * labels[::-1])
    selection = tmp_path / "selection.json"
    selection.write_text('{"champion":"lgbm"}', encoding="utf-8")
    return selection


def test_cli_runs_all_scenarios(tmp_path, predictions, monkeypatch):
    output = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["cost_sensitivity", "--data-version", "v1",
                        "--preds-dir", str(tmp_path), "--champion", str(predictions), "--output", str(output)])
    main()
    data = json.loads(output.read_text(encoding="utf-8"))
    rows = data["scenarios"]
    assert data["champion"] == "lgbm"
    assert len(rows) == 36
    assert len({(r["review_cost"], r["false_decline_cost"], r["analyst_catch_rate"], r["fn_multiplier"])
                for r in rows}) == 36
    for row in rows:
        val, test = row["val_policy"], row["test_policy"]
        assert val["review_rate"] <= .05 and val["auto_block_fpr"] <= .01
        assert val["tau_review"] == test["tau_review"] <= test["tau_block"] == val["tau_block"]
        assert test["total_cost_usd"] >= 0 and 0 <= test["fraud_catch_rate_combined"] <= 1


def test_baseline_and_no_test_leakage():
    y = np.arange(100) < 3
    scores = np.linspace(.95, .1, 100)
    val = (y, scores, np.full(100, 500.))
    test = (y[::-1], scores, np.full(100, 80.))
    rows = run_grid(val, test)
    assert [r["val_policy"] for r in rows] == [r["val_policy"] for r in run_grid(val, val)]
    baseline, = [row for row in rows if row["review_cost"] == 4 and row["false_decline_cost"] == 15
                 and row["analyst_catch_rate"] == row["fn_multiplier"] == 1]
    expected = optimize_dual_thresholds(*val)
    assert baseline["val_policy"] == expected
    assert baseline["test_policy"] == evaluate_policy(*test, expected["tau_review"], expected["tau_block"])


def test_v2_uses_exported_scores_and_thresholds(tmp_path, predictions):
    predictions.write_text(json.dumps({
        "data_version": "v2", "champion_contract": {"model_name": "gbdt_dl_blend"},
        "selection_metadata": {"champion_thresholds": {"tau_review": .000075, "tau_block": .65}},
    }))
    with np.load(tmp_path / "lgbm.npz") as raw:
        np.savez(tmp_path / "champion_calibrated.npz", val=raw["val"], test=raw["test"])
        scores = raw["val"]
    data = run_sensitivity(tmp_path, predictions, "v2", calibrated=True,
                           targets_path=tmp_path / "targets_and_amounts.npz")
    assert data["champion"] == "gbdt_dl_blend"
    assert len(data["scenarios"]) == 36
    with np.load(tmp_path / "targets_and_amounts.npz") as targets:
        expected = optimize_dual_thresholds(targets["y_val"], scores, targets["amt_val"],
                                            extra_thresholds=(.000075, .65))
    assert data["scenarios"][7]["val_policy"] == expected


def test_input_checks(tmp_path, predictions):
    with pytest.raises(ValueError, match="version"):
        run_sensitivity(tmp_path, predictions, "v2")
    with pytest.raises(FileNotFoundError, match="targets_and_amounts.npz.*lgbm.npz"):
        run_sensitivity(tmp_path / "missing", predictions, "v1")
    np.savez(tmp_path / "lgbm.npz", val=np.ones(5), test=np.ones(200))
    with pytest.raises(ValueError, match="matching"):
        run_sensitivity(tmp_path, predictions, "v1")
