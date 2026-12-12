import inspect

import numpy as np

from src.data import generate_synthetic as g


def _data(n=5000):
    rng = np.random.default_rng(0)
    return rng.integers(1, 744, n), rng.random(n) < 0.05


def test_label_only_read_by_injection():
    for fn in (g._generate_base_events, g._assemble_columns, g._add_telemetry_imperfections):
        src = inspect.getsource(fn).lower()
        assert "isfraud" not in src and "is_fraud" not in src
    assert "is_fraud" in inspect.getsource(g._inject_fraud_events)


def test_base_events_deterministic():
    step, _ = _data()
    a = g._generate_base_events(step, np.random.default_rng(1), g._pv())
    b = g._generate_base_events(step, np.random.default_rng(1), g._pv())
    assert (a["cust"] == b["cust"]).all() and (a["device_code"] == b["device_code"]).all()


def test_schema_and_no_label_mode():
    step, fraud = _data()
    cols, _ = g.build_synthetic_columns(step, fraud, seed=1)
    assert list(cols.columns) == g.SYNTHETIC_COLUMNS and len(cols) == len(step)
    cols0, info0 = g.build_synthetic_columns(step, None, seed=1)
    assert info0["fraud_archetype_counts"] == {}