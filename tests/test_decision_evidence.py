import numpy as np
import pytest

from src.models.decision_evidence import GAIN_DEPTHS, GAIN_MODELS, gain_table, write_decision_evidence


def test_frozen_boundaries_and_figures(tmp_path):
    scores = np.array([.1, .25, .5, .75, .9])
    labels = np.array([0, 1, 0, 1, 0])
    result = write_decision_evidence(labels, dict.fromkeys(GAIN_MODELS, scores), "lgbm",
                                     {"tau_review": .25, "tau_block": .75}, tmp_path)
    flagged = result["operating_metrics"]["flagged"]
    blocked = result["operating_metrics"]["auto_block"]
    assert [flagged[k] for k in ("tp", "fp", "fn", "tn")] == [2, 2, 0, 1]
    assert [blocked[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 2]
    assert flagged["f1"] == pytest.approx(2/3)
    assert blocked["specificity"] == pytest.approx(2/3)
    for rows in result["cumulative_gain"].values():
        assert [r["depth"] for r in rows] == list(GAIN_DEPTHS)
    for filename in ("m5_06_confusion_matrix.png", "m5_06_gain_chart.png"):
        assert (tmp_path / filename).read_bytes().startswith(b"\x89PNG")


def test_gain_uses_actual_depth_and_stable_ties():
    labels = np.array([1, 0, 0, 1])
    row, = gain_table(labels, np.array([.9, .9, .8, .2]), depths=(.20,))
    assert (row["transactions"], row["frauds"], row["captured"], row["precision"], row["lift"]) == (1, 1, .5, 1, 2)
    row, = gain_table(np.zeros(4), np.arange(4), depths=(.25,))
    assert row["captured"] is None and row["lift"] is None
