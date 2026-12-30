"""Refit the best setting of each model from the imbalance matrix on all of train and score the holdouts.

The matrix (imbalance_matrix.py) fits on hours 1-240. The deployed models are refitted on hours 1-280 with the
number of trees or epochs found on the tuning window. This does the same for the settings that the matrix picks,
so that they can be compared with the deployed models on equal terms by matrix_candidates.py.

    python -m src.models.matrix_refits --jobs lgbm_full net_plain_42 rf logreg tree
    python -m src.models.matrix_refits --jobs deployed      # scores of the saved XGBoost, LightGBM and network
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import PREDS_DIR, RANDOM_SEED
from src.models.imbalance_matrix import (
    CELL_DIR, FITTERS, as_categories, average_precision, dense_inputs, load_data, resample,
)

SAVED_MODELS = Path("artifacts")  # the released models, whatever FRAUD_OUT_ROOT is
OUT = Path(PREDS_DIR) / "matrix_refits"


def matrix_note(model: str, strategy: str, key: str) -> int:
    return json.loads((CELL_DIR / f"{model}__{strategy}.json").read_text(encoding="utf-8"))[key]


def network(data, X, y, focal: bool, seed: int):
    import torch

    from src.models.tabular_resnet import BinaryFocalLoss
    from src.models.train_dl import _predict_probs, _train_one_dl_run

    spec, scaler = data["spec"], data["scaler"]
    cards = [(spec["dl_embedding_spec"][c]["vocab_size_with_unk"], spec["dl_embedding_spec"][c]["emb_dim"])
             for c in spec["categorical_cols"]]
    loss = BinaryFocalLoss(alpha=0.75, gamma=2.0) if focal else torch.nn.BCEWithLogitsLoss()
    epochs = matrix_note("tabular_resnet", "focal_loss" if focal else "unweighted", "best_epoch")
    X_tune, y_tune = data["eval"]["tune"]
    device = torch.device("cpu")
    m, _ = _train_one_dl_run("refit", loss, *dense_inputs(X, spec, scaler), y, *dense_inputs(X_tune, spec, scaler), y_tune,
                             cards, device, seed, fixed_epochs=epochs)
    return lambda E: _predict_probs(m, *dense_inputs(E, spec, scaler), device)


def fit(job: str, data, X, y):
    spec = data["spec"]
    if job == "lgbm_full":
        from lightgbm import LGBMClassifier

        m = LGBMClassifier(
            n_estimators=matrix_note("lightgbm", "full_weight", "trees"), scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
            learning_rate=0.05, num_leaves=63, min_child_samples=50, min_child_weight=0.1, reg_lambda=1.0, max_delta_step=2.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
        ).fit(as_categories(X, spec), y, categorical_feature=spec["categorical_cols"])
        return lambda E: m.predict_proba(as_categories(E, spec))[:, 1]
    if job.startswith("net_"):
        _, loss, seed = job.split("_")
        return network(data, X, y, loss == "focal", int(seed))
    model, strategy = {"rf": ("random_forest", "sqrt_weight"), "logreg": ("logreg", "unweighted"),
                       "tree": ("decision_tree", "undersampling")}[job]
    X, y = resample(X, y, strategy, spec, RANDOM_SEED)
    return FITTERS[model](X, y, data["sqrt_weight"] if strategy == "sqrt_weight" else 1.0, strategy, data, RANDOM_SEED)[0]


def deployed(data) -> dict:
    import torch

    from src.models.tabular_resnet import TabularResNet
    from src.models.train_dl import _predict_probs

    spec = data["spec"]
    trees = {name: joblib.load(SAVED_MODELS / f"{name}.joblib") for name in ("xgb", "lgbm")}
    ckpt = torch.load(SAVED_MODELS / "tabular_resnet.pt", map_location="cpu", weights_only=False)
    net = TabularResNet(**{k: ckpt[k] for k in ("num_continuous", "cat_cardinalities", "d_hidden", "n_blocks")})
    net.load_state_dict(ckpt["model_state_dict"])
    return {**{n: (lambda E, m=m: m.predict_proba(as_categories(E, spec))[:, 1]) for n, m in trees.items()},
            "net_deployed": lambda E: _predict_probs(net, *dense_inputs(E, spec, data["scaler"]), torch.device("cpu"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    X = pd.concat([data.pop("X_fit"), data["eval"]["tune"][0]], ignore_index=True)
    y = np.concatenate([data.pop("y_fit"), data["eval"]["tune"][1]])
    for job in args.jobs:
        start = time.time()
        for name, score in (deployed(data).items() if job == "deployed" else [(job, fit(job, data, X, y))]):
            scores = {s: np.asarray(score(data["eval"][s][0]), np.float64) for s in ("val", "test", "oot")}
            np.savez_compressed(OUT / f"{name}.npz", **scores)
            print(name, {s: round(average_precision(data["eval"][s][1], p), 5) for s, p in scores.items()},
                  f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
