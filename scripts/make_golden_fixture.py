"""Build a 20-row serving fixture from the aligned v3 held-out split."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from app.api.schemas import TransactionRequest
from src.config import RANDOM_SEED
from src.features.build_features import encode_categorical_indices, transform_for_dl_continuous
from src.models.metrics_and_cost import apply_calibrator
from src.models.tabular_resnet import TabularResNet
from src.models.train_classical import _build_tree_df


def score_offline(features: pd.DataFrame, artifacts: Path, selection: dict) -> np.ndarray:
    """Evaluate the persisted PyTorch and XGBoost models on the offline feature matrix."""
    if selection["champion_model_key"] != "gbdt_dl_blend" or selection["best_gbdt_key"] != "xgb":
        raise ValueError("This fixture generator expects the XGBoost + TabularResNet champion.")
    spec = json.loads((artifacts / "feature_spec.json").read_text(encoding="utf-8"))
    numeric, categorical = spec["numeric_cols"], spec["categorical_cols"]
    scaler = joblib.load(artifacts / "dl_scaler.joblib")
    calibrators = joblib.load(artifacts / "calibrators.joblib")
    tree_input = _build_tree_df(features, numeric, categorical, spec["categorical_vocabs"])
    continuous = transform_for_dl_continuous(features, scaler, spec)
    categories = encode_categorical_indices(features, spec)

    model = xgb.XGBClassifier(device="cpu")
    model.load_model(artifacts / "xgb.ubj")
    xgb_score = apply_calibrator(calibrators["xgb"], model.predict_proba(tree_input)[:, 1])
    checkpoint = torch.load(artifacts / "tabular_resnet.pt", map_location="cpu", weights_only=True)
    network = TabularResNet(
        **{key: value for key, value in checkpoint.items() if key != "model_state_dict"}
    )
    network.load_state_dict(checkpoint["model_state_dict"])
    network.eval()
    with torch.inference_mode():
        raw_nn = torch.sigmoid(network(torch.from_numpy(continuous), torch.from_numpy(categories)))
    nn_key = "dl_tabular_resnet_focal"
    nn_score = apply_calibrator(calibrators[nn_key], raw_nn.numpy())
    weights = selection["blend_weights"]
    blend = weights["xgb"] * xgb_score + weights[nn_key] * nn_score
    return apply_calibrator(calibrators[selection["champion_model_key"]], blend)


def make_fixture(processed: Path, artifacts: Path, output: Path) -> None:
    features = pd.read_parquet(processed / "test_in_regime_features.parquet")
    clean = pd.read_parquet(processed / "test_in_regime_clean.parquet",
                            columns=["step", "isFraud", "amount", "nameDest"])
    with np.load(artifacts / "preds/champion_calibrated.npz") as predictions:
        scores = predictions["test"]
    labels = features["isFraud"].to_numpy()
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("The champion scores do not align with the held-out feature rows.")
    for key in ("step", "isFraud", "amount"):
        if not np.array_equal(features[key].to_numpy(), clean[key].to_numpy()):
            raise ValueError(f"Clean and feature row order differ in {key}.")
    selection = json.loads((artifacts / "model_selection_metadata.json").read_text(encoding="utf-8"))
    model = selection["champion_model_key"]
    thresholds = json.loads((artifacts / "champion.json").read_text(encoding="utf-8"))
    review, block = thresholds["tau_review"], thresholds["tau_block"]
    rng = np.random.default_rng(RANDOM_SEED)
    selected = []
    for label in (0, 1):
        for tx_type in ("TRANSFER", "CASH_OUT"):
            candidates = features.index[(labels == label) & (features["type"] == tx_type)].to_numpy()
            if len(candidates) < 5:
                raise ValueError(f"Need at least five {tx_type} rows with isFraud={label}.")
            selected.extend(rng.choice(candidates, size=5, replace=False))
    indices = sorted(selected)
    reference = score_offline(features.loc[indices], artifacts, selection)
    rows = []
    for idx, probability in zip(indices, reference, strict=True):
        source = features.loc[idx]
        raw = {key: source[key] for key in TransactionRequest.model_fields if key in source}
        raw["nameDest"] = clean.at[idx, "nameDest"]
        # Restore raw missingness using the offline indicator columns.
        if source["is_missing_age_sentinel"]:
            raw["account_age_days"] = None
        if source["is_missing_browser"]:
            raw["browser_family"] = None
        if source["is_missing_geoip"] and source["ip_country"] != "Unknown":
            raw["ip_to_billing_distance_km"] = None
        data = TransactionRequest.model_validate(raw).model_dump()
        decision = "AUTO_BLOCK" if probability >= block else (
            "MANUAL_REVIEW" if probability >= review else "AUTO_APPROVE"
        )
        rows.append({**data, "offline_prob": probability, "offline_decision": decision})
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
    difference = np.abs(reference - scores[indices])
    metadata = {
        "data_version": selection["data_version"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "offline_reference": "Independent PyTorch and XGBoost replay on held-out features",
        "rows": len(reference),
        "sampling_seed": RANDOM_SEED,
        "stored_scores_test_ap": float(average_precision_score(labels, scores)),
        "stored_scores_vs_replay_mismatches_at_1e_6": int((difference > 1e-6).sum()),
        "stored_scores_vs_replay_max_delta": float(difference.max()),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/v3"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("tests/fixtures/golden_20.parquet"))
    args = parser.parse_args()
    make_fixture(args.processed, args.artifacts, args.output)


if __name__ == "__main__":
    main()
