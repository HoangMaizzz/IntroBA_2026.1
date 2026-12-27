import numpy as np
import pandas as pd

from src.data.leakage_check import CATEGORIES, MULTI_COLS, manifest_entry, score_leakage


def test_leakage_window_and_sampling_exclude_oot():
    rng = np.random.default_rng(17)
    labels = np.tile([0, 0, 0, 1], 750)
    frame = pd.DataFrame({"step": np.repeat([300, 350, 450], 1000), "isFraud": labels})
    for name in MULTI_COLS:
        if name in CATEGORIES:
            frame[name] = "train"
            frame.loc[frame["step"] == 350, name] = "unseen"
        else:
            frame[name] = rng.normal(size=len(labels))
    frame["account_age_days"] = labels * 100
    result = score_leakage(frame, train_legit_limit=500)
    assert result["train_rows"] == 750
    assert result["train_fraud_rows"] == 250
    assert result["test_rows"] == 1000
    assert result["train_legit_sampling_rate"] == 500 / 750
    assert result["test_fraud_rate"] == 0.25
    assert result["roc_auc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["recall_at_5pct"] == 0.2


def test_manifest_counts_labels_and_fingerprints_actual_bytes(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame({"isFraud": [0, 1, 1, 0, 0]}).to_parquet(path)
    result = manifest_entry(path, tmp_path)
    assert result["path"] == "data.parquet"
    assert result["rows"] == 5
    assert result["fraud_count"] == 2
    assert result["size_bytes"] == path.stat().st_size
    assert len(result["sha256"]) == 64
