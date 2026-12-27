"""Unit and artifact contract tests for Step 6 (Causal Features v3, Leakage Checklist, Shallow DT & ML/DL Retraining)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import _compute_past_only_entity_stats, build_features
from src.features.history import DEVICE_AGE_CAP_HOURS, amount_ratio

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_past_only_entity_stats_strictly_causal() -> None:
    df_a = pd.DataFrame(
        {
            "device_id": ["D1", "D1", "D1", "D2"],
            "step": [1, 2, 5, 1],
            "amount": [100.0, 200.0, 300.0, 50.0],
        }
    )
    df_b = df_a.copy()
    # Mutate future step=5 row; steps 1 and 2 must remain bit-for-bit identical
    df_b.loc[2, "amount"] = 999_999.0

    res_a = _compute_past_only_entity_stats(df_a, "device_id", "dev", include_prev_step=True)
    res_b = _compute_past_only_entity_stats(df_b, "device_id", "dev", include_prev_step=True)

    assert np.allclose(res_a.iloc[:2].to_numpy(), res_b.iloc[:2].to_numpy())
    assert float(res_a.loc[0, "dev_hist_tx_count"]) == 0.0
    assert float(res_a.loc[1, "dev_hist_tx_count"]) == 1.0
    assert float(res_a.loc[1, "dev_hist_amount_mean"]) == 100.0
    assert float(res_a.loc[1, "dev_tx_prev_step"]) == 1.0
    assert float(res_a.loc[2, "dev_hist_tx_count"]) == 2.0
    assert float(res_a.loc[2, "dev_hist_amount_mean"]) == 150.0
    assert float(res_a.loc[2, "dev_tx_prev_step"]) == 0.0


def test_build_features_drops_customer_id_and_zero_nans(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    proc_dir.mkdir()

    def _make_split(step_start: int, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(step_start)
        return pd.DataFrame(
            {
                "step": np.arange(step_start, step_start + n, dtype=np.int32),
                "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], size=n),
                "amount": rng.uniform(10.0, 1000.0, size=n),
                "nameOrig": [f"C{i}" for i in range(n)],
                "oldbalanceOrg": rng.uniform(0.0, 5000.0, size=n),
                "nameDest": [f"C{i % 4}" if i % 3 else f"M{i}" for i in range(n)],
                "oldbalanceDest": rng.uniform(0.0, 5000.0, size=n),
                "isFraud": [1 if i == 0 else 0 for i in range(n)],
                "customer_id": [f"CUST_{i % 5}" for i in range(n)],
                "account_age_days": rng.uniform(1.0, 500.0, size=n),
                "device_id": [f"DEV_{i % 3}" for i in range(n)],
                "is_new_device": rng.integers(0, 2, size=n, dtype=np.int8),
                "browser_family": rng.choice(["Chrome", "Safari", "Unknown"], size=n),
                "channel": rng.choice(["mobile_app", "web", "mobile_web"], size=n),
                "billing_country": rng.choice(["US", "VN"], size=n),
                "shipping_country": rng.choice(["US", "VN"], size=n),
                "shipping_billing_mismatch": rng.integers(0, 2, size=n, dtype=np.int8),
                "ip_country": rng.choice(["US", "Unknown"], size=n),
                "ip_to_billing_distance_km": rng.uniform(1.0, 500.0, size=n),
                "failed_payment_attempts_24h": rng.integers(0, 4, size=n, dtype=np.int8),
                "prior_tx_count_24h": rng.integers(0, 4, size=n, dtype=np.int8),
                "prior_tx_count_1h": rng.integers(0, 2, size=n, dtype=np.int8),
                "device_age_hours": np.linspace(0.0, 400.0, n),
                "time_since_last_tx_hours": rng.uniform(1.0, 48.0, size=n),
                "tx_hour_of_day": np.arange(n, dtype=np.int8) % 24,
                "is_night_tx": np.zeros(n, dtype=np.int8),
                "is_missing_geoip": np.zeros(n, dtype=np.int8),
                "is_missing_browser": np.zeros(n, dtype=np.int8),
                "is_missing_age_sentinel": np.zeros(n, dtype=np.int8),
                "is_first_customer_tx": np.zeros(n, dtype=np.int8),
            }
        )

    _make_split(1, 20).to_parquet(proc_dir / "train_clean.parquet", index=False)
    _make_split(281, 10).to_parquet(proc_dir / "val_clean.parquet", index=False)
    _make_split(341, 10).to_parquet(proc_dir / "test_in_regime_clean.parquet", index=False)
    _make_split(401, 10).to_parquet(proc_dir / "oot_drift_stream_clean.parquet", index=False)

    out = build_features(processed_dir=str(proc_dir), artifacts_dir=str(art_dir))
    assert out["feature_spec"]["total_model_features"] == 49
    assert "customer_id" in out["feature_spec"]["excluded_leakage_and_id_cols"]

    for split in ("train", "val", "test_in_regime", "oot_drift_stream"):
        df_feat = pd.read_parquet(proc_dir / f"{split}_features.parquet")
        assert int(df_feat.isna().sum().sum()) == 0
        for forbidden in ("customer_id", "nameOrig", "nameDest", "device_id", "newbalanceOrig", "newbalanceDest", "isFlaggedFraud"):
            assert forbidden not in df_feat.columns
        assert df_feat["device_age_hours"].max() <= DEVICE_AGE_CAP_HOURS


def test_amount_ratio_is_neutral_without_history_and_missing_when_unknown() -> None:
    ratio = amount_ratio([300.0, 300.0, 300.0], [99.0, 0.0, np.nan], [4, 0, np.nan])
    assert ratio[0] == 3.0 and ratio[1] == 1.0 and np.isnan(ratio[2])


def test_step6_v3_feature_and_leakage_contract() -> None:
    spec_p = PROJECT_ROOT / "artifacts" / "feature_spec.json"
    imb_p = PROJECT_ROOT / "reports" / "feature_imbalance_summary.json"
    chk_p = PROJECT_ROOT / "docs" / "feature_leakage_checklist.md"
    rep_p = PROJECT_ROOT / "docs" / "feature_engineering_report.md"

    for p in (spec_p, imb_p, chk_p, rep_p):
        assert p.exists(), f"Missing Step 6 artifact: {p}"

    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    assert spec["data_version"] == "v3"
    assert "customer_id" in spec["excluded_leakage_and_id_cols"]
    assert "newbalanceOrig" in spec["excluded_leakage_and_id_cols"]
    assert len(spec["excluded_paysim_simulator_shortcuts"]["columns"]) == 3

    imb = json.loads(imb_p.read_text(encoding="utf-8"))
    assert imb["data_version"] == "v3"
    assert "feature_selection_audit" in imb
    assert len(imb["imbalance_benchmark"]) == 4

    chk_text = chk_p.read_text(encoding="utf-8")
    assert "`oldbalanceOrg`" in chk_text and "Caution" in chk_text
    assert "`oldbalanceDest`" in chk_text
    assert "`newbalanceOrig`" in chk_text and "LEAKAGE" in chk_text


def test_step6_v3_models_and_trees_contract() -> None:
    cls_p = PROJECT_ROOT / "artifacts" / "classical_training_meta.json"
    dl_p = PROJECT_ROOT / "reports" / "dl_training_history.json"
    dt_txt = PROJECT_ROOT / "reports" / "decision_tree_rules.txt"
    dt_md = PROJECT_ROOT / "docs" / "decision_tree_rules.md"

    for p in (
        cls_p,
        dl_p,
        dt_txt,
        dt_md,
        PROJECT_ROOT / "artifacts" / "lgbm.joblib",
        PROJECT_ROOT / "artifacts" / "xgb.ubj",
        PROJECT_ROOT / "artifacts" / "dt_shallow.joblib",
        PROJECT_ROOT / "artifacts" / "tabular_resnet.onnx",
        PROJECT_ROOT / "reports" / "figures" / "m5_00_shallow_tree.png",
        PROJECT_ROOT / "reports" / "figures" / "m5_00b_cost_decision_tree.png",
    ):
        assert p.exists(), f"Missing Step 6 model/tree artifact: {p}"

    cls_meta = json.loads(cls_p.read_text(encoding="utf-8"))
    assert cls_meta["data_version"] == "v3"
    for key in ("logreg", "dt_shallow", "rf", "xgb", "lgbm"):
        assert key in cls_meta
        assert cls_meta[key]["val_raw_metrics"]["auc_pr"] < 0.995

    dl_hist = json.loads(dl_p.read_text(encoding="utf-8"))
    assert dl_hist["data_version"] == "v3"
    assert "dl_tabular_resnet_focal" in dl_hist
    assert "dl_tabular_resnet_bce" in dl_hist


def test_onnx_tabular_resnet_inference_in_container() -> None:
    import onnxruntime as ort

    spec = json.loads((PROJECT_ROOT / "artifacts" / "feature_spec.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(
        str(PROJECT_ROOT / "artifacts" / "tabular_resnet.onnx"),
        providers=["CPUExecutionProvider"],
    )
    n_cont = len(spec["numeric_cols"])
    n_cat = len(spec["categorical_cols"])
    x_cont = np.zeros((2, n_cont), dtype=np.float32)
    x_cat = np.zeros((2, n_cat), dtype=np.int64)
    logits = sess.run(["logits"], {"continuous": x_cont, "categorical": x_cat})[0]
    assert logits.shape == (2,)
    assert np.all(np.isfinite(logits))


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_exported_calibrator_matches_the_fitted_model(method):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from src.models.metrics_and_cost import _logit, apply_calibrator, export_calibrator

    rng = np.random.default_rng(0)
    raw = rng.random(2_000)
    y = (rng.random(2_000) < raw ** 2).astype(int)
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
        expected = model.predict(raw)
    else:
        model = LogisticRegression().fit(_logit(raw), y)
        expected = model.predict_proba(_logit(raw))[:, 1]
    exported = export_calibrator(method, model)
    assert not any(hasattr(value, "predict") for value in exported.values())
    np.testing.assert_allclose(apply_calibrator(exported, raw), expected, atol=1e-12)
