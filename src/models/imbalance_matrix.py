"""Compare every way of handling the class imbalance on every model.

Each cell is fitted on hours 1-240. The tuning window (hours 241-280) is used for early stopping and
for choosing a strategy. Validation, test and out-of-time scores are only reported. Models are not refitted on
all of train here, so the numbers are slightly lower than those of the deployed models.

    python -m src.models.imbalance_matrix                      # run the missing cells, then the summary
    python -m src.models.imbalance_matrix --models lgbm        # one model
    python -m src.models.imbalance_matrix --summary-only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR, DATA_VERSION, OUT_ROOT, PREDS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TUNE_MIN_STEP, XGB_DEVICE,
)

MODELS = ("logreg", "decision_tree", "random_forest", "xgboost", "lightgbm", "tabular_resnet")
STRATEGIES = ("unweighted", "sqrt_weight", "full_weight", "undersampling", "smote_hybrid", "focal_loss")
NOT_APPLICABLE = {
    (m, "focal_loss"): "Splits are chosen by Gini impurity and leaves store class shares. There is no gradient "
                       "or loss function to replace, so focal loss is not defined for this model."
    for m in ("decision_tree", "random_forest")
}
SPLITS = {"val": "val", "test": "test_in_regime", "oot": "oot_drift_stream"}
FOCAL_ALPHA, FOCAL_GAMMA = 0.75, 2.0
CELL_DIR = Path(PREDS_DIR) / "imbalance_matrix"
SUMMARY_PATH = Path(OUT_ROOT) / "reports" / "imbalance_matrix_v3.json"


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def focal_grad_hess(z: np.ndarray, y: np.ndarray, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient of the focal loss and a positive curvature for boosting.

    The exact second derivative is negative for badly missed frauds, which boosting cannot use. The curvature here
    is the cross-entropy one times the focal weight, which is always positive.
    """
    sign = 2.0 * y - 1.0
    pt = np.clip(sigmoid(sign * z), 1e-12, 1 - 1e-12)
    weight = np.where(y == 1, alpha, 1 - alpha) * (1 - pt) ** gamma
    return sign * weight * (gamma * pt * np.log(pt) - (1 - pt)), weight * pt * (1 - pt)


def code_frame(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    """Numeric features plus integer category codes; unseen categories get the last code."""
    out = df[spec["numeric_cols"]].astype(np.float32)
    for c in spec["categorical_cols"]:
        vocab = spec["categorical_vocabs"][c]
        out[c] = df[c].astype(str).map(vocab).fillna(len(vocab)).astype(np.int32)
    return out


def resample(X: pd.DataFrame, y: np.ndarray, strategy: str, spec: Dict[str, Any], seed: int):
    """Undersampling 1:20, or undersampling 1:40 followed by SMOTE to 1:10, as in the stage 5 benchmark."""
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    if strategy == "undersampling":
        return RandomUnderSampler(sampling_strategy=1 / 20, random_state=seed).fit_resample(X, y)
    if strategy != "smote_hybrid":
        return X, y
    X, y = RandomUnderSampler(sampling_strategy=1 / 40, random_state=seed).fit_resample(X, y)
    X, y = SMOTE(sampling_strategy=1 / 10, random_state=seed, k_neighbors=5).fit_resample(X, y)
    for c in spec["categorical_cols"]:
        X[c] = np.clip(np.round(X[c]), 0, len(spec["categorical_vocabs"][c])).astype(np.int32)
    return X, y


def as_categories(X: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    X = X.copy()
    for c in spec["categorical_cols"]:
        X[c] = pd.Categorical(X[c], categories=list(range(len(spec["categorical_vocabs"][c]) + 1)))
    return X


def dense_inputs(X: pd.DataFrame, spec: Dict[str, Any], scaler) -> Tuple[np.ndarray, np.ndarray]:
    from src.features.build_features import transform_for_dl_continuous

    return transform_for_dl_continuous(X, scaler, spec), X[spec["categorical_cols"]].to_numpy(np.int64)


def linear_matrix(X: pd.DataFrame, spec: Dict[str, Any], scaler) -> np.ndarray:
    """Scaled numbers plus one-hot categories. An unseen category is all zeros, as in the deployed encoder."""
    cont, cat = dense_inputs(X, spec, scaler)
    blocks = [cont]
    for j, c in enumerate(spec["categorical_cols"]):
        n = len(spec["categorical_vocabs"][c])
        blocks.append(np.eye(n + 1, n, dtype=np.float32)[cat[:, j]])
    return np.hstack(blocks)


def load_data() -> Dict[str, Any]:
    spec = json.loads((Path(ARTIFACTS_DIR) / "feature_spec.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(Path(PROCESSED_DATA_DIR) / "train_features.parquet")
    tune = (train["step"] >= TUNE_MIN_STEP).to_numpy()
    y = train["isFraud"].to_numpy(np.int8)
    X = code_frame(train, spec)
    del train
    data = {"spec": spec, "scaler": joblib.load(Path(ARTIFACTS_DIR) / "dl_scaler.joblib"),
            "X_fit": X[~tune].reset_index(drop=True), "y_fit": y[~tune],
            # The project's weight uses all of train, so the existing sqrt runs can be reproduced
            "sqrt_weight": float(np.sqrt((y == 0).sum() / (y == 1).sum())),
            "eval": {"tune": (X[tune].reset_index(drop=True), y[tune])}}
    for name, file in SPLITS.items():
        df = pd.read_parquet(Path(PROCESSED_DATA_DIR) / f"{file}_features.parquet")
        data["eval"][name] = (code_frame(df, spec), df["isFraud"].to_numpy(np.int8))
    return data


# ---- One function per model: fit on (X, y), return a scoring function and notes ----

def fit_logreg(X, y, weight, strategy, data, seed):
    from sklearn.linear_model import LogisticRegression

    spec, scaler = data["spec"], data["scaler"]
    M = linear_matrix(X, spec, scaler)
    if strategy != "focal_loss":
        # train_classical.py stops at tol=1e-3. With so few frauds the average gradient is below that almost at once:
        # the unweighted model then stops after 8 steps with an AP of 0.001. A tight tolerance lets every cell converge.
        m = LogisticRegression(C=1.0, max_iter=1000, tol=1e-6, solver="lbfgs", class_weight={0: 1.0, 1: weight}).fit(M, y)
        return lambda E: m.predict_proba(linear_matrix(E, spec, scaler))[:, 1], {"iterations": int(m.n_iter_[0])}

    from scipy.optimize import minimize

    def objective(w):  # focal loss summed over rows plus the same L2 penalty as C=1; scaled by 1/n
        z = M @ w[:-1].astype(np.float32) + np.float32(w[-1])
        pt = np.clip(sigmoid((2.0 * y - 1) * z), 1e-12, 1.0)
        a = np.where(y == 1, FOCAL_ALPHA, 1 - FOCAL_ALPHA)
        loss = -(a * (1 - pt) ** FOCAL_GAMMA * np.log(pt)).sum() + 0.5 * (w[:-1] ** 2).sum()
        g, _ = focal_grad_hess(z, y)
        return loss / len(y), np.append(M.T @ g.astype(np.float32) + w[:-1], g.sum()) / len(y)

    start = np.zeros(M.shape[1] + 1)
    start[-1] = np.log(y.mean() / (1 - y.mean()))
    # The mean focal loss is tiny, so the stopping rules are much tighter than the defaults
    r = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9})
    return (lambda E: sigmoid(linear_matrix(E, spec, scaler) @ r.x[:-1] + r.x[-1])), {"iterations": int(r.nit)}


def fit_decision_tree(X, y, weight, strategy, data, seed):
    from sklearn.tree import DecisionTreeClassifier

    m = DecisionTreeClassifier(max_depth=4, min_samples_leaf=500, class_weight={0: 1.0, 1: weight}, random_state=seed).fit(X, y)
    return lambda E: m.predict_proba(E)[:, 1], {"leaves": int(m.get_n_leaves())}


def fit_random_forest(X, y, weight, strategy, data, seed):
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20, class_weight={0: 1.0, 1: weight},
                               n_jobs=-1, random_state=seed).fit(X, y)
    return lambda E: m.predict_proba(E)[:, 1], {}


def fit_xgboost(X, y, weight, strategy, data, seed):
    import xgboost as xgb

    spec = data["spec"]
    X_tune, y_tune = data["eval"]["tune"]
    params = dict(tree_method="hist", device=XGB_DEVICE, learning_rate=0.05, max_depth=6, max_delta_step=1.0,
                  subsample=0.8, colsample_bytree=0.8, random_state=seed, eval_metric="aucpr")
    if strategy != "focal_loss":
        m = xgb.XGBClassifier(n_estimators=1000, scale_pos_weight=weight, enable_categorical=True,
                              early_stopping_rounds=50, **params)
        m.fit(as_categories(X, spec), y, eval_set=[(as_categories(X_tune, spec), y_tune)], verbose=False)
        return lambda E: m.predict_proba(as_categories(E, spec))[:, 1], {"trees": int(m.best_iteration) + 1}

    prior = float(np.log(y.mean() / (1 - y.mean())))

    def matrix(E, label=None):
        return xgb.DMatrix(as_categories(E, spec), label=label, base_margin=np.full(len(E), prior), enable_categorical=True)

    # Focal curvature is close to zero on easy rows, so a minimum child weight of 1 would forbid most splits
    m = xgb.train({**params, "min_child_weight": 0.0, "disable_default_eval_metric": True}, matrix(X, y), 1000,
                  evals=[(matrix(X_tune, y_tune), "tune")], early_stopping_rounds=50, verbose_eval=False,
                  obj=lambda z, d: focal_grad_hess(z, d.get_label()))
    trees = int(m.best_iteration) + 1
    return lambda E: sigmoid(m.predict(matrix(E), output_margin=True, iteration_range=(0, trees))), {"trees": trees}


def fit_lightgbm(X, y, weight, strategy, data, seed):
    import lightgbm as lgb

    spec = data["spec"]
    X_tune, y_tune = data["eval"]["tune"]
    params = dict(learning_rate=0.05, num_leaves=63, min_child_samples=50, min_child_weight=0.1, reg_lambda=1.0,
                  max_delta_step=2.0, metric="average_precision", subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1)
    stop = [lgb.early_stopping(50, verbose=False)]
    if strategy != "focal_loss":
        m = lgb.LGBMClassifier(n_estimators=1500, scale_pos_weight=weight, **params)
        m.fit(as_categories(X, spec), y, categorical_feature=spec["categorical_cols"],
              eval_set=[(as_categories(X_tune, spec), y_tune)], callbacks=stop)
        return lambda E: m.predict_proba(as_categories(E, spec))[:, 1], {"trees": int(m.best_iteration_)}

    prior = float(np.log(y.mean() / (1 - y.mean())))
    train_set = lgb.Dataset(as_categories(X, spec), y, init_score=np.full(len(y), prior),
                            categorical_feature=spec["categorical_cols"])
    tune_set = lgb.Dataset(as_categories(X_tune, spec), y_tune, init_score=np.full(len(y_tune), prior), reference=train_set)
    params.update(min_child_weight=0.0, objective=lambda z, d: focal_grad_hess(z, d.get_label()))
    m = lgb.train(params, train_set, 1500, valid_sets=[tune_set], callbacks=stop)
    return lambda E: sigmoid(m.predict(as_categories(E, spec), raw_score=True) + prior), {"trees": int(m.best_iteration)}


def fit_tabular_resnet(X, y, weight, strategy, data, seed):
    import torch

    from src.models.tabular_resnet import BinaryFocalLoss
    from src.models.train_dl import _predict_probs, _train_one_dl_run

    spec, scaler = data["spec"], data["scaler"]
    cards = [(spec["dl_embedding_spec"][c]["vocab_size_with_unk"], spec["dl_embedding_spec"][c]["emb_dim"])
             for c in spec["categorical_cols"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # An epoch is about one million rows for every strategy. Small resampled sets are repeated to that size,
    # otherwise they would get 20 times fewer weight updates than the others.
    repeats = max(1, round(1_000_000 / len(y)))
    cont, cat = dense_inputs(X, spec, scaler)
    cont, cat, y = np.tile(cont, (repeats, 1)), np.tile(cat, (repeats, 1)), np.tile(y, repeats)
    if strategy == "focal_loss":
        loss = BinaryFocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    else:
        if strategy == "full_weight":  # balance the rows that an epoch really contains
            weight = min(1_000_000, int((y == 0).sum())) / int((y == 1).sum())
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(weight)], device=device))
    X_tune, y_tune = data["eval"]["tune"]
    tune_cont, tune_cat = dense_inputs(X_tune, spec, scaler)
    m, info = _train_one_dl_run(f"resnet_{strategy}", loss, cont, cat, y, tune_cont, tune_cat, y_tune, cards, device, seed)
    return (lambda E: _predict_probs(m, *dense_inputs(E, spec, scaler), device)), {
        "best_epoch": info["best_epoch"], "epochs_run": len(info["epochs"]), "pos_weight": round(float(weight), 2)}


FITTERS = {"logreg": fit_logreg, "decision_tree": fit_decision_tree, "random_forest": fit_random_forest,
           "xgboost": fit_xgboost, "lightgbm": fit_lightgbm, "tabular_resnet": fit_tabular_resnet}


def run_cell(model: str, strategy: str, data: Dict[str, Any], seed: int = RANDOM_SEED) -> Dict[str, Any]:
    from src.models.metrics_and_cost import compute_classification_metrics

    X, y = resample(data["X_fit"], data["y_fit"], strategy, data["spec"], seed)
    weight = {"sqrt_weight": data["sqrt_weight"], "full_weight": float((y == 0).sum() / (y == 1).sum())}.get(strategy, 1.0)
    start = time.time()
    score, notes = FITTERS[model](X, y, weight, strategy, data, seed)
    cell = {"model": model, "strategy": strategy, "train_rows": int(len(y)), "train_frauds": int(y.sum()),
            "fraud_weight": round(weight, 2), "fit_seconds": round(time.time() - start, 1), **notes, "metrics": {}}
    scores = {}
    for name, (E, y_eval) in data["eval"].items():
        # float64: float32 rounds many high scores to exactly 1 and creates ties
        scores[name] = np.asarray(score(E), dtype=np.float64)
        cell["metrics"][name] = compute_classification_metrics(y_eval, scores[name])
        cell["metrics"][name]["auc_pr"] = round(average_precision(y_eval, scores[name]), 5)  # without clipping
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CELL_DIR / f"{model}__{strategy}.npz", **scores)
    (CELL_DIR / f"{model}__{strategy}.json").write_text(json.dumps(cell, indent=2), encoding="utf-8")
    print(f"[{model} | {strategy}] " + " ".join(f"{k}={v['auc_pr']:.4f}" for k, v in cell["metrics"].items())
          + f" ({cell['fit_seconds']}s, {notes})", flush=True)
    return cell


# ---- Summary ----

def average_precision(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, score, sample_weight=weights))


class BootstrapAP:
    """Average precision under row weights, with the sort done once so that many draws are cheap."""

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        lowest = score[y == 1].min()  # payments ranked below every fraud do not change AP
        self.order = np.flatnonzero(score >= lowest)
        self.order = self.order[np.argsort(-score[self.order], kind="stable")]
        ranked = score[self.order]
        self.last = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))  # tied scores share one point
        self.y = y[self.order].astype(np.float64)

    def __call__(self, weights: np.ndarray) -> float:
        w = weights[self.order]
        tp, seen = np.cumsum(w * self.y)[self.last], np.cumsum(w)[self.last]
        gained = np.diff(tp, prepend=0.0)
        hit = gained > 0
        return float((gained[hit] * tp[hit] / seen[hit]).sum() / tp[-1])


def paired_intervals(y: np.ndarray, scores: Dict[str, np.ndarray], base: str, draws: int, seed: int) -> Dict[str, Dict[str, float]]:
    """95% interval of the AP difference to `base`, using the same resampled payments for both."""
    rng = np.random.default_rng(seed)
    ranked = {k: BootstrapAP(y, s) for k, s in scores.items()}
    values: Dict[str, List[float]] = {k: [] for k in scores}
    for _ in range(draws):
        w = rng.poisson(1.0, len(y)).astype(np.float64)
        for k, ap in ranked.items():
            values[k].append(ap(w))
    one = np.ones(len(y))
    out = {}
    for k in scores:
        if k != base:
            d = np.array(values[k]) - np.array(values[base])
            low, high = np.percentile(d, [2.5, 97.5])
            out[k] = {"difference": round(ranked[k](one) - ranked[base](one), 5), "low": round(float(low), 5), "high": round(float(high), 5)}
    return out


def summarise(draws: int = 300, seed: int = RANDOM_SEED) -> Dict[str, Any]:
    cells = {(c["model"], c["strategy"]): c for c in (json.loads(p.read_text(encoding="utf-8")) for p in sorted(CELL_DIR.glob("*.json")))}
    targets = {s: pd.read_parquet(Path(PROCESSED_DATA_DIR) / f"{SPLITS[s]}_features.parquet", columns=["isFraud"])["isFraud"].to_numpy(np.int8)
               for s in ("val", "test")}
    rows, winners = [], {}
    for model in MODELS:
        done = [s for s in STRATEGIES if (model, s) in cells]
        if not done:
            continue
        saved = {s: np.load(CELL_DIR / f"{model}__{s}.npz") for s in done}
        gaps = {split: paired_intervals(y, {s: saved[s][split] for s in done}, "unweighted", draws, seed)
                for split, y in targets.items()} if "unweighted" in done else {}
        for s in done:
            rows.append({**cells[model, s], "vs_unweighted": {k: v[s] for k, v in gaps.items() if s in v}})
        winners[model] = max(done, key=lambda s: cells[model, s]["metrics"]["tune"]["auc_pr"])
    out = {"data_version": DATA_VERSION, "fit_hours": f"1-{TUNE_MIN_STEP - 1}", "seed": seed, "bootstrap_draws": draws,
           "chosen_on_tuning_window": winners, "cells": rows,
           "not_applicable": [{"model": m, "strategy": s, "reason": r} for (m, s), r in NOT_APPLICABLE.items()]}
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    ap.add_argument("--force", action="store_true", help="run cells again even if they are saved")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        todo = [(m, s) for m in args.models for s in args.strategies if (m, s) not in NOT_APPLICABLE
                and (args.force or not (CELL_DIR / f"{m}__{s}.json").exists())]
        data = load_data() if todo else None
        for model, strategy in todo:
            run_cell(model, strategy, data)
    if not args.no_summary:
        print(json.dumps(summarise()["chosen_on_tuning_window"], indent=2))


if __name__ == "__main__":
    main()
