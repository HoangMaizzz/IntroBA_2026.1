import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from src.models.blend_shap import group_columns, shapley_values


def score(x):
    return 2 * x[:, 0] + x[:, 1] * x[:, 2] + x[:, 3] ** 2


def test_matches_exact_shapley_values_on_an_interaction_model():
    rng = np.random.default_rng(1)
    row, reference = np.array([1.0, 2.0, 3.0, 1.5]), rng.normal(size=(4000, 4))
    groups = {"a": np.array([0]), "b": np.array([1]), "c": np.array([2]), "d": np.array([3])}
    exact = np.zeros(4)
    for order in permutations(range(4)):
        x = reference.copy()
        for g in order:
            before = score(x).mean()
            x[:, g] = row[g]
            exact[g] += (score(x).mean() - before) / 24
    result = shapley_values(score, row, reference, groups)
    assert result.values == pytest.approx(exact, abs=0.1)
    assert result.base + result.values.sum() == pytest.approx(result.score)


def test_every_model_feature_belongs_to_one_group():
    spec = json.loads(Path("artifacts/feature_spec.json").read_text(encoding="utf-8"))
    features = spec["numeric_cols"] + spec["categorical_cols"]
    positions = np.concatenate(list(group_columns(features).values()))
    assert sorted(positions) == list(range(len(features)))
    with pytest.raises(ValueError):
        group_columns(["not_a_feature"])


def test_blend_explanation_adds_up_to_the_served_score():
    from app.api.predictor import FraudPredictor
    from src.models.blend_shap import log_odds

    model = FraudPredictor("artifacts")
    cases = [c["transaction"] for c in json.loads(Path("artifacts/demo_transactions.json").read_text(encoding="utf-8"))][::12]
    raw, _, _ = model.predict_batch_arrays(cases)
    rows = model.flatten(*model.prepare_feature_matrices(cases))
    served = log_odds(raw["gbdt_dl_blend"])
    for row, expected in zip(rows, served):
        result = model.explain_score(row)
        assert result.score == pytest.approx(expected, abs=1e-6)
        assert result.base + result.values.sum() == pytest.approx(expected, abs=1e-6)
    factors = model.explain_single(cases[0], "gbdt_dl_blend")
    assert {f["feature"] for f in factors} <= set(model.flat_groups)
