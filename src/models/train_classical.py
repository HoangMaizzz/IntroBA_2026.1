"""Module 5 (Part 1): Train Classical ML Models (Logistic Regression, Random Forest, XGBoost, LightGBM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    PREDS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    XGB_DEVICE,
)
from src.features.build_features import transform_for_dl_continuous
from src.models.metrics_and_cost import compute_classification_metrics


def _build_linear_matrix(
    df: pd.DataFrame, scaler: Any, ohe: Any, feature_spec: Dict[str, Any]
) -> np.ndarray:
    x_cont = transform_for_dl_continuous(df, scaler, feature_spec)
    x_cat = ohe.transform(df[feature_spec["categorical_cols"]].astype(str))
    return np.hstack([x_cont, x_cat.astype(np.float32)])


def _build_tree_df(
    df: pd.DataFrame, num_cols: List[str], cat_cols: List[str], vocabs: Dict[str, Dict[str, int]]
) -> pd.DataFrame:
    out = df[num_cols].copy()
    for c in cat_cols:
        vocab = vocabs[c]
        unk = len(vocab)
        out[c] = pd.Categorical(
            df[c].astype(str).map(vocab).fillna(unk).astype(np.int32),
            categories=list(range(unk + 1)),
        )
    return out


def _measure_single_tx_latency_ms(predict_fn, sample_input, n_repeats: int = 200) -> float:
    """Measure median per-transaction latency (ms) on 1-row batch (cold-excluded)."""
    for _ in range(10):
        predict_fn(sample_input[:1])
    times = []
    for _ in range(n_repeats):
        t_s = time.perf_counter()
        predict_fn(sample_input[:1])
        times.append((time.perf_counter() - t_s) * 1000.0)
    return round(float(np.median(times)), 4)


def train_classical_models(
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
    preds_dir: str = PREDS_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Train LogReg, RandomForest, XGBoost (GPU), and LightGBM; save artifacts & predictions."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    pred_p = Path(preds_dir)
    pred_p.mkdir(parents=True, exist_ok=True)

    feature_spec = json.loads((art_p / "feature_spec.json").read_text(encoding="utf-8"))
    scaler = joblib.load(art_p / "dl_scaler.joblib")
    ohe = joblib.load(art_p / "linear_ohe.joblib")
    num_cols: List[str] = feature_spec["numeric_cols"]
    cat_cols: List[str] = feature_spec["categorical_cols"]
    vocabs: Dict[str, Dict[str, int]] = feature_spec["categorical_vocabs"]

    print("[m5-ml] Loading feature Parquets across all 4 chronological splits...")
    train_df = pd.read_parquet(proc_p / "train_features.parquet")
    val_df = pd.read_parquet(proc_p / "val_features.parquet")
    test_df = pd.read_parquet(proc_p / "test_in_regime_features.parquet")
    oot_df = pd.read_parquet(proc_p / "oot_drift_stream_features.parquet")

    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)
    y_val = val_df["isFraud"].to_numpy(dtype=np.int8)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)
    y_oot = oot_df["isFraud"].to_numpy(dtype=np.int8)

    # Save targets & amounts once for shared M5 evaluator
    np.savez_compressed(
        pred_p / "targets_and_amounts.npz",
        y_val=y_val,
        amt_val=val_df["amount"].to_numpy(dtype=np.float64),
        step_val=val_df["step"].to_numpy(dtype=np.int32),
        y_test=y_test,
        amt_test=test_df["amount"].to_numpy(dtype=np.float64),
        step_test=test_df["step"].to_numpy(dtype=np.int32),
        y_oot=y_oot,
        amt_oot=oot_df["amount"].to_numpy(dtype=np.float64),
        step_oot=oot_df["step"].to_numpy(dtype=np.int32),
    )

    training_meta: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 1. Logistic Regression (L2 + class_weight='balanced')
    # -------------------------------------------------------------------------
    print("[m5-ml] 1/4 Building scaled+OHE matrices & training Logistic Regression...")
    t_m = time.time()
    X_tr_lin = _build_linear_matrix(train_df, scaler, ohe, feature_spec)
    X_va_lin = _build_linear_matrix(val_df, scaler, ohe, feature_spec)
    X_te_lin = _build_linear_matrix(test_df, scaler, ohe, feature_spec)
    X_oo_lin = _build_linear_matrix(oot_df, scaler, ohe, feature_spec)

    logreg = LogisticRegression(
        C=1.0,
        max_iter=200,
        tol=1e-3,
        class_weight="balanced",
        solver="lbfgs",
    )
    logreg.fit(X_tr_lin, y_train)
    fit_sec_lr = round(time.time() - t_m, 2)
    p_va_lr = logreg.predict_proba(X_va_lin)[:, 1].astype(np.float32)
    p_te_lr = logreg.predict_proba(X_te_lin)[:, 1].astype(np.float32)
    p_oo_lr = logreg.predict_proba(X_oo_lin)[:, 1].astype(np.float32)
    lat_lr = _measure_single_tx_latency_ms(logreg.predict_proba, X_te_lin)
    joblib.dump(logreg, art_p / "logreg.joblib")
    np.savez_compressed(pred_p / "logreg.npz", val=p_va_lr, test=p_te_lr, oot=p_oo_lr)
    training_meta["logreg"] = {
        "fit_seconds": fit_sec_lr,
        "latency_ms_per_tx": lat_lr,
        "artifact_mb": round((art_p / "logreg.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_lr),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_lr),
    }
    print(f"  -> LogReg Val AUC-PR={training_meta['logreg']['val_raw_metrics']['auc_pr']:.5f}, Test AUC-PR={training_meta['logreg']['test_raw_metrics']['auc_pr']:.5f}")
    del X_tr_lin, X_va_lin, X_te_lin, X_oo_lin

    # -------------------------------------------------------------------------
    # Build Tree DataFrames (shared for RF, XGBoost, LightGBM)
    # -------------------------------------------------------------------------
    print("[m5-ml] Preparing categorical Tree DataFrames...")
    X_tr_tree = _build_tree_df(train_df, num_cols, cat_cols, vocabs)
    X_va_tree = _build_tree_df(val_df, num_cols, cat_cols, vocabs)
    X_te_tree = _build_tree_df(test_df, num_cols, cat_cols, vocabs)
    X_oo_tree = _build_tree_df(oot_df, num_cols, cat_cols, vocabs)
    del train_df, val_df, test_df, oot_df

    # -------------------------------------------------------------------------
    # 2. Random Forest (Stratified Train Subset ~320k rows for tractable RAM/size)
    # -------------------------------------------------------------------------
    print("[m5-ml] 2/4 Training Random Forest on stratified ~320k train subset...")
    t_m = time.time()
    rng = np.random.default_rng(seed)
    f_idx = np.flatnonzero(y_train == 1)
    l_idx = np.flatnonzero(y_train == 0)
    rf_l_idx = rng.choice(l_idx, size=min(317_500, len(l_idx)), replace=False)
    rf_idx = np.sort(np.concatenate([f_idx, rf_l_idx]))

    X_tr_rf = X_tr_tree.iloc[rf_idx].copy()
    for c in cat_cols:
        X_tr_rf[c] = X_tr_rf[c].astype(np.int32)
    X_va_rf = X_va_tree.copy()
    X_te_rf = X_te_tree.copy()
    X_oo_rf = X_oo_tree.copy()
    for c in cat_cols:
        X_va_rf[c] = X_va_rf[c].astype(np.int32)
        X_te_rf[c] = X_te_rf[c].astype(np.int32)
        X_oo_rf[c] = X_oo_rf[c].astype(np.int32)

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_tr_rf, y_train[rf_idx])
    fit_sec_rf = round(time.time() - t_m, 2)
    p_va_rf = rf.predict_proba(X_va_rf)[:, 1].astype(np.float32)
    p_te_rf = rf.predict_proba(X_te_rf)[:, 1].astype(np.float32)
    p_oo_rf = rf.predict_proba(X_oo_rf)[:, 1].astype(np.float32)
    lat_rf = _measure_single_tx_latency_ms(rf.predict_proba, X_te_rf.iloc[:1])
    joblib.dump(rf, art_p / "rf.joblib", compress=3)
    np.savez_compressed(pred_p / "rf.npz", val=p_va_rf, test=p_te_rf, oot=p_oo_rf)
    training_meta["rf"] = {
        "fit_seconds": fit_sec_rf,
        "train_rows_used": int(len(rf_idx)),
        "latency_ms_per_tx": lat_rf,
        "artifact_mb": round((art_p / "rf.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_rf),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_rf),
    }
    print(f"  -> RF Val AUC-PR={training_meta['rf']['val_raw_metrics']['auc_pr']:.5f}, Test AUC-PR={training_meta['rf']['test_raw_metrics']['auc_pr']:.5f}")
    del X_tr_rf, X_va_rf, X_te_rf, X_oo_rf, rf

    # Prepare Module 4 winning SMOTE Hybrid dataset (RUS 1:40 -> SMOTE 1:10) for GBDT comparison
    X_tr_numcat = X_tr_tree.copy()
    for c in cat_cols:
        X_tr_numcat[c] = X_tr_numcat[c].astype(np.int32)
    rus_pre = RandomUnderSampler(sampling_strategy=1.0 / 40.0, random_state=seed)
    X_pre, y_pre = rus_pre.fit_resample(X_tr_numcat, y_train)
    smote = SMOTE(sampling_strategy=1.0 / 10.0, random_state=seed, k_neighbors=5)
    X_sm_raw, y_sm = smote.fit_resample(X_pre, y_pre)
    del X_tr_numcat, X_pre, y_pre
    X_sm_tree = X_sm_raw.copy()
    for c in cat_cols:
        unk = len(vocabs[c])
        X_sm_tree[c] = pd.Categorical(
            np.clip(np.round(X_sm_raw[c]), 0, unk).astype(np.int32),
            categories=list(range(unk + 1)),
        )
    del X_sm_raw

    # -------------------------------------------------------------------------
    # 3. XGBoost (GPU hist, full 3.79M + Module 4 SMOTE Hybrid candidate)
    # -------------------------------------------------------------------------
    print("[m5-ml] 3/4 Training XGBoost (CUDA hist)...")
    t_m = time.time()
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    sqrt_spw = float(np.sqrt(n_neg / max(1, n_pos)))

    best_xgb = None
    best_xgb_strategy = "full_spw_1.0"
    best_xgb_ap = -1.0
    xgb_candidates = [
        ("full_spw_1.0", X_tr_tree, y_train, 1.0),
        ("full_spw_5.0", X_tr_tree, y_train, 5.0),
        (f"full_spw_{sqrt_spw:.1f}", X_tr_tree, y_train, sqrt_spw),
        ("smote_hybrid_m4", X_sm_tree, y_sm, 1.0),
    ]
    for strat_name, X_c, y_c, spw in xgb_candidates:
        cand = XGBClassifier(
            tree_method="hist",
            device=XGB_DEVICE,
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            max_delta_step=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            enable_categorical=True,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            random_state=seed,
        )
        cand.fit(X_c, y_c, eval_set=[(X_va_tree, y_val)], verbose=False)
        p_va_cand = cand.predict_proba(X_va_tree)[:, 1]
        ap_cand = compute_classification_metrics(y_val, p_va_cand)["auc_pr"]
        print(f"    XGB ({strat_name}, best_iter={cand.best_iteration}) Val AUC-PR={ap_cand:.5f}")
        if ap_cand > best_xgb_ap:
            best_xgb_ap = ap_cand
            best_xgb = cand
            best_xgb_strategy = strat_name

    fit_sec_xgb = round(time.time() - t_m, 2)
    p_va_xgb = best_xgb.predict_proba(X_va_tree)[:, 1].astype(np.float32)
    p_te_xgb = best_xgb.predict_proba(X_te_tree)[:, 1].astype(np.float32)
    p_oo_xgb = best_xgb.predict_proba(X_oo_tree)[:, 1].astype(np.float32)
    best_xgb.set_params(device="cpu")
    lat_xgb = _measure_single_tx_latency_ms(best_xgb.predict_proba, X_te_tree.iloc[:1])
    joblib.dump(best_xgb, art_p / "xgb.joblib", compress=3)
    np.savez_compressed(pred_p / "xgb.npz", val=p_va_xgb, test=p_te_xgb, oot=p_oo_xgb)
    training_meta["xgb"] = {
        "fit_seconds": fit_sec_xgb,
        "selected_strategy": best_xgb_strategy,
        "best_iteration": int(best_xgb.best_iteration),
        "latency_ms_per_tx": lat_xgb,
        "artifact_mb": round((art_p / "xgb.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_xgb),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_xgb),
    }
    print(f"  -> XGB ({best_xgb_strategy}) Test AUC-PR={training_meta['xgb']['test_raw_metrics']['auc_pr']:.5f}")
    del best_xgb

    # -------------------------------------------------------------------------
    # 4. LightGBM (Full 3.79M + Module 4 SMOTE Hybrid candidate)
    # -------------------------------------------------------------------------
    print("[m5-ml] 4/4 Training LightGBM...")
    t_m = time.time()
    best_lgb = None
    best_lgb_strategy = "full_spw_1.0"
    best_lgb_ap = -1.0
    lgb_candidates = [
        ("full_spw_1.0", X_tr_tree, y_train, 1.0),
        ("full_spw_5.0", X_tr_tree, y_train, 5.0),
        (f"full_spw_{sqrt_spw:.1f}", X_tr_tree, y_train, sqrt_spw),
        ("smote_hybrid_m4", X_sm_tree, y_sm, 1.0),
    ]
    for strat_name, X_c, y_c, spw in lgb_candidates:
        cand = LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        cand.fit(
            X_c,
            y_c,
            categorical_feature=cat_cols,
            eval_set=[(X_va_tree, y_val)],
            eval_metric="average_precision",
            callbacks=[early_stopping(50, verbose=False)],
        )
        p_va_cand = cand.predict_proba(X_va_tree)[:, 1]
        ap_cand = compute_classification_metrics(y_val, p_va_cand)["auc_pr"]
        print(f"    LGBM ({strat_name}, best_iter={cand.best_iteration_}) Val AUC-PR={ap_cand:.5f}")
        if ap_cand > best_lgb_ap:
            best_lgb_ap = ap_cand
            best_lgb = cand
            best_lgb_strategy = strat_name

    fit_sec_lgb = round(time.time() - t_m, 2)
    p_va_lgb = best_lgb.predict_proba(X_va_tree)[:, 1].astype(np.float32)
    p_te_lgb = best_lgb.predict_proba(X_te_tree)[:, 1].astype(np.float32)
    p_oo_lgb = best_lgb.predict_proba(X_oo_tree)[:, 1].astype(np.float32)
    lat_lgb = _measure_single_tx_latency_ms(best_lgb.predict_proba, X_te_tree.iloc[:1])
    joblib.dump(best_lgb, art_p / "lgbm.joblib", compress=3)
    np.savez_compressed(pred_p / "lgbm.npz", val=p_va_lgb, test=p_te_lgb, oot=p_oo_lgb)
    training_meta["lgbm"] = {
        "fit_seconds": fit_sec_lgb,
        "selected_strategy": best_lgb_strategy,
        "best_iteration": int(best_lgb.best_iteration_),
        "latency_ms_per_tx": lat_lgb,
        "artifact_mb": round((art_p / "lgbm.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_lgb),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_lgb),
    }
    print(f"  -> LGBM ({best_lgb_strategy}) Test AUC-PR={training_meta['lgbm']['test_raw_metrics']['auc_pr']:.5f}")

    (art_p / "classical_training_meta.json").write_text(
        json.dumps(training_meta, indent=2), encoding="utf-8"
    )
    print(f"[m5-ml] Classical ML training finished in {round(time.time() - t0, 2)}s")
    return training_meta


if __name__ == "__main__":
    train_classical_models()
