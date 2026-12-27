import inspect

import numpy as np

from src.data import generate_synthetic as g


def _data(n=4000):
    """Payments in time order, with 40 PaySim-style attacks: a TRANSFER and a CASH_OUT of the same amount."""
    rng = np.random.default_rng(0)
    step = np.sort(rng.integers(1, 700, n))
    amount = rng.lognormal(10, 1, n)
    kind = rng.choice(["PAYMENT", "CASH_IN", "DEBIT"], n).astype(object)
    fraud = np.zeros(n, dtype=bool)
    for i in range(100, n, 98):
        step[i + 1], amount[i + 1] = step[i], amount[i]
        kind[i:i + 2], fraud[i:i + 2] = ["TRANSFER", "CASH_OUT"], True
    return step, amount, kind, fraud


def test_label_only_read_by_injection():
    for fn in (g._sessions, g._customers, g._generate_base_events, g._assemble_columns, g._add_telemetry_imperfections):
        source = inspect.getsource(fn).lower()
        assert "isfraud" not in source and "is_fraud" not in source


def test_same_seed_gives_same_data():
    args = _data()
    a, _ = g.build_synthetic_columns(*args, seed=1)
    b, _ = g.build_synthetic_columns(*args, seed=1)
    assert a.equals(b)


def test_columns_and_run_without_labels():
    step, amount, kind, fraud = _data()
    columns, _ = g.build_synthetic_columns(step, amount, kind, fraud, seed=1)
    assert list(columns.columns) == g.SYNTHETIC_COLUMNS and len(columns) == len(step)
    unlabelled, _ = g.build_synthetic_columns(step, amount, kind, None, seed=1)
    assert list(unlabelled.columns) == g.SYNTHETIC_COLUMNS


def test_both_payments_of_an_attack_belong_to_one_customer():
    step, amount, kind, fraud = _data()
    columns, _ = g.build_synthetic_columns(step, amount, kind, fraud, seed=1)
    customers = columns["customer_id"].to_numpy()[fraud].reshape(-1, 2)
    assert (customers[:, 0] == customers[:, 1]).all()


def test_app_payments_use_the_in_app_browser():
    columns, _ = g.build_synthetic_columns(*_data(), seed=1)
    browser = columns.loc[columns["channel"].eq("mobile_app"), "browser_family"].dropna()
    assert len(browser) and browser.eq("MobileWebView").all()
