import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.config import OpsConfig
from src.ops import run_capacity
from src.ops.queue_sim import QueuePolicy, simulate_queue
from src.ops.run_capacity import build_results


def example():
    rng = np.random.default_rng(81)
    step = np.repeat(np.arange(1, 13), 20)
    amount = rng.integers(100, 10_000, size=step.size)
    y = rng.binomial(1, 0.25, size=step.size)
    p = rng.uniform(0.01, 0.90, size=step.size)
    return step, amount, y, p


def test_no_staff_reviews_no_cases():
    result = simulate_queue(*example(), QueuePolicy(0.10, 0.95, "fifo", 0))
    assert result["n_reviewed"] == 0
    assert result["analyst_hours"] == 0
    assert result["net_usd_saved_per_analyst_hour"] is None


def test_high_capacity_reviews_every_candidate_with_no_breaches():
    result = simulate_queue(*example(), QueuePolicy(0.10, 0.95, "fifo", 10))
    assert result["n_reviewed"] == result["n_candidates"]
    assert result["n_sla_breached"] == result["n_pending"] == result["wait_p95_hours"] == 0


def test_expected_loss_recovers_more_value_under_capacity_limit():
    data = ([1, 1], [40, 400], [1, 1], [0.4, 0.4])
    policy = QueuePolicy(0.1, 0.9, "fifo", 1)
    params = replace(OpsConfig(), cases_per_analyst_hour=1, analyst_catch_rate=1.0)
    fifo = simulate_queue(*data, policy, params)
    by_value = simulate_queue(*data, replace(policy, priority_rule="expected_loss"), params)
    assert by_value["n_fraud_caught"] == fifo["n_fraud_caught"] == 1
    assert by_value["usd_fraud_stopped"] == 400
    assert by_value["net_usd_saved"] > fifo["net_usd_saved"]


@pytest.mark.parametrize("rule", ["fifo", "prob", "expected_loss", "net_value"])
def test_queue_conservation_and_reproducibility(rule):
    policy = QueuePolicy(0.1, 0.95, rule, 1)
    result = simulate_queue(*example(), policy, seed=7)
    assert result == simulate_queue(*example(), policy, seed=7)
    assert result["n_reviewed"] + result["n_sla_breached"] + result["n_pending"] == result["n_candidates"]
    previous = 0
    for row in result["timeline"]:
        assert previous + row["n_candidates"] - row["n_reviewed"] - row["n_sla_breached"] == row["queue_backlog"]
        previous = row["queue_backlog"]


def test_cases_past_the_limit_are_released_without_a_check():
    data = ([1, 1, 1, 4], [100, 20, 35, 1], [1, 0, 0, 0], [0.4, 0.4, 0.95, 0.01])
    params = replace(OpsConfig(), sla_hours=2)
    result = simulate_queue(*data, QueuePolicy(0.1, 0.9, "prob", 0), params)
    assert [h["n_sla_breached"] for h in result["timeline"]] == [0, 0, 0, 2]
    assert result["timeline"][-1]["usd_fraud_released"] == 100
    assert result["block_fpr"] == pytest.approx(1 / 3)
    assert result["cost_baseline_usd"] == result["cost_policy_usd"] == 140.0
    assert result["net_usd_saved"] == 0


def test_one_staffing_option_when_the_best_plan_meets_the_limit():
    values = example()
    report = build_results({"val": values, "test": values, "oot": values}, {"tau_review": 0.1, "tau_block": 0.95},
                           OpsConfig(), seed=42)
    options = report["staffing_options"]
    plans = {(o["priority_rule"], o["n_analysts"]) for o in options.values()}
    assert len(plans) == len(options)


def test_validation_selects_policy_and_other_splits_only_measure():
    values = example()
    low_value_test = (*values[:1], values[1] / 20, *values[2:])
    contract = {"tau_review": 0.1, "tau_block": 0.95}
    params = OpsConfig()
    report = build_results({"val": values, "test": values, "oot": values}, contract, params, seed=42)
    with_other_test = build_results({"val": values, "test": low_value_test, "oot": values},
                                    contract, params, seed=42)
    assert report["recommended"] == with_other_test["recommended"]
    assert report["recommended"]["chosen_on"] == "val"
    assert len(report["sensitivity"]) == 9
    for split in ("val", "test", "oot"):
        ranked = report["value_recall_at_k"][split]
        assert ranked["average_precision"] > 0
        assert len(ranked["rankings"]["p_x_amount"]) == 4


def test_load_inputs_validates_shape_version_and_ap(tmp_path, monkeypatch):
    processed = tmp_path / "data/processed/v3"
    preds = tmp_path / "artifacts/preds"
    summary = tmp_path / "reports/modeling_summary.json"
    for directory in (processed, preds, summary.parent):
        directory.mkdir(parents=True)
    frame = pd.DataFrame({"step": [11, 11, 12], "amount": [100, 200, 500], "isFraud": [0, 0, 1]})
    p = np.array([0.2, 0.3, 0.9])
    splits = {name: (spec[0], len(frame)) for name, spec in run_capacity.SPLITS.items()}
    monkeypatch.setattr(run_capacity, "SPLITS", splits)
    for name, (filename, _) in splits.items():
        frame.to_parquet(processed / filename)
    np.savez(preds / "champion_calibrated.npz", val=p, test=p, oot=p)
    contract = {"data_version": "v3", "test_auc_pr": average_precision_score(frame["isFraud"], p)}
    summary.write_text(json.dumps({"champion_contract": contract}), encoding="utf-8")
    loaded, _, sources, actual_ap = run_capacity._load_inputs(tmp_path, "v3")
    assert actual_ap == 1
    assert np.array_equal(loaded["test"][0], frame["step"])
    assert "reports/modeling_summary.json" in sources

    frame.iloc[::-1].to_parquet(processed / splits["test"][0])
    with pytest.raises(ValueError, match="AP alignment failed"):
        run_capacity._load_inputs(tmp_path, "v3")
    frame.iloc[:-1].to_parquet(processed / splits["test"][0])
    with pytest.raises(ValueError, match="expected 3 rows"):
        run_capacity._load_inputs(tmp_path, "v3")
