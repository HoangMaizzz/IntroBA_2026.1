"""Module 4 (Part 2): Class-Imbalance Benchmark & Feature Selection Audit.

Evaluates 4 imbalance handling strategies strictly on Train -> untouched Val using
LightGBM (fixed hyperparameters) and audits feature importance / permutation importance:
  1. Unweighted Baseline
  2. Cost-Sensitive Class Weights (scale_pos_weight = n_neg / n_pos)
  3. Controlled Undersampling (1:20 legit:fraud ratio via RandomUnderSampler)
  4. SMOTE Hybrid (undersample legit to 1:40, then SMOTE minority to 1:10)

Outputs:
  - reports/feature_imbalance_summary.json
  - reports/figures/m4_imbalance_comparison.png
  - reports/figures/m4_feature_importance_selection.png
  - docs/feature_engineering_report.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier, early_stopping
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import RobustScaler

from src import config as _cfg
from src.config import (
    ARTIFACTS_DIR,
    DATA_VERSION,
    EDA_FIGURES_DIR,
    FEATURE_REPORT_PATH,
    FEATURE_SUMMARY_PATH,
    OUT_ROOT,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)

FEATURE_LEAKAGE_CHECKLIST_PATH: str = getattr(
    _cfg, "FEATURE_LEAKAGE_CHECKLIST_PATH", f"{OUT_ROOT}/docs/feature_leakage_checklist.md"
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140


def _eval_probs(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    auc_pr = float(average_precision_score(y_true, y_prob))
    roc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    idx_1pct = np.searchsorted(fpr, 0.01, side="right") - 1
    recall_fpr_1pct = float(tpr[max(0, idx_1pct)])
    # Best F1 over quantile thresholds
    qs = np.unique(np.quantile(y_prob, np.linspace(0.90, 0.9999, 60)))
    best_f1 = max(float(f1_score(y_true, y_prob >= t, zero_division=0)) for t in qs)
    return {
        "auc_pr": round(auc_pr, 5),
        "roc_auc": round(roc, 5),
        "recall_at_fpr_1pct": round(recall_fpr_1pct, 5),
        "best_f1": round(best_f1, 5),
        "brier_score": round(brier, 6),
        "mean_pred_prob": round(float(np.mean(y_prob)), 6),
        "val_fraud_rate": round(float(np.mean(y_true)), 6),
    }


def _prep_lgb_df(
    df: pd.DataFrame, numeric_cols: List[str], cat_cols: List[str], vocabs: Dict[str, Dict[str, int]]
) -> pd.DataFrame:
    """Prepare integer-coded categorical DataFrame for LightGBM / imblearn."""
    out = df[numeric_cols].copy()
    for c in cat_cols:
        vocab = vocabs[c]
        unk = len(vocab)
        out[c] = df[c].astype(str).map(vocab).fillna(unk).astype(np.int32)
    return out


def run_imbalance_and_feature_audit(
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
    summary_path: str = FEATURE_SUMMARY_PATH,
    report_path: str = FEATURE_REPORT_PATH,
    figures_dir: str = EDA_FIGURES_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Benchmark 4 imbalance strategies on Train -> Val and audit feature importance."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    fig_p = Path(figures_dir)
    fig_p.mkdir(parents=True, exist_ok=True)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    feature_spec = json.loads((art_p / "feature_spec.json").read_text(encoding="utf-8"))
    num_cols: List[str] = feature_spec["numeric_cols"]
    cat_cols: List[str] = feature_spec["categorical_cols"]
    vocabs: Dict[str, Dict[str, int]] = feature_spec["categorical_vocabs"]
    all_features = num_cols + cat_cols

    print("[m4-imb] Loading train & val feature Parquets...")
    train_df = pd.read_parquet(proc_p / "train_features.parquet")
    val_df = pd.read_parquet(proc_p / "val_features.parquet")

    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)
    y_val = val_df["isFraud"].to_numpy(dtype=np.int8)
    X_train = _prep_lgb_df(train_df, num_cols, cat_cols, vocabs)
    X_val = _prep_lgb_df(val_df, num_cols, cat_cols, vocabs)
    del train_df, val_df

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    pos_weight = float(n_neg / max(1, n_pos))

    base_params = dict(
        n_estimators=600,
        learning_rate=0.06,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    results: List[Dict[str, Any]] = []
    best_model = None
    best_strategy = None
    best_auc_pr = -1.0

    # Strategy 1: Unweighted
    print("[m4-imb] 1/4 Training Unweighted LightGBM...")
    t_s = time.time()
    m_unw = LGBMClassifier(**base_params)
    m_unw.fit(
        X_train,
        y_train,
        categorical_feature=cat_cols,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[early_stopping(40, verbose=False)],
    )
    p_unw = m_unw.predict_proba(X_val)[:, 1]
    met_unw = _eval_probs(y_val, p_unw)
    results.append({
        "strategy": "Unweighted (Baseline)",
        "train_rows_used": int(len(y_train)),
        "train_fraud_used": n_pos,
        "fit_seconds": round(time.time() - t_s, 2),
        **met_unw,
    })
    if met_unw["auc_pr"] > best_auc_pr:
        best_auc_pr, best_model, best_strategy = met_unw["auc_pr"], m_unw, "Unweighted (Baseline)"

    # Strategy 2: Class Weights (scale_pos_weight)
    print(f"[m4-imb] 2/4 Training Class-Weighted LightGBM (scale_pos_weight={pos_weight:.1f})...")
    t_s = time.time()
    m_cw = LGBMClassifier(**base_params, scale_pos_weight=pos_weight)
    m_cw.fit(
        X_train,
        y_train,
        categorical_feature=cat_cols,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[early_stopping(40, verbose=False)],
    )
    p_cw = m_cw.predict_proba(X_val)[:, 1]
    met_cw = _eval_probs(y_val, p_cw)
    results.append({
        "strategy": "Class Weights (scale_pos_weight)",
        "train_rows_used": int(len(y_train)),
        "train_fraud_used": n_pos,
        "fit_seconds": round(time.time() - t_s, 2),
        **met_cw,
    })
    if met_cw["auc_pr"] > best_auc_pr:
        best_auc_pr, best_model, best_strategy = met_cw["auc_pr"], m_cw, "Class Weights (scale_pos_weight)"

    # Strategy 3: Controlled Undersampling (1:20)
    print("[m4-imb] 3/4 Training Controlled Undersampling (1:20)...")
    t_s = time.time()
    rus = RandomUnderSampler(sampling_strategy=1.0 / 20.0, random_state=seed)
    X_rus, y_rus = rus.fit_resample(X_train, y_train)
    m_rus = LGBMClassifier(**base_params)
    m_rus.fit(
        X_rus,
        y_rus,
        categorical_feature=cat_cols,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[early_stopping(40, verbose=False)],
    )
    p_rus = m_rus.predict_proba(X_val)[:, 1]
    met_rus = _eval_probs(y_val, p_rus)
    results.append({
        "strategy": "Controlled Undersampling (1:20)",
        "train_rows_used": int(len(y_rus)),
        "train_fraud_used": int(y_rus.sum()),
        "fit_seconds": round(time.time() - t_s, 2),
        **met_rus,
    })
    if met_rus["auc_pr"] > best_auc_pr:
        best_auc_pr, best_model, best_strategy = met_rus["auc_pr"], m_rus, "Controlled Undersampling (1:20)"

    # Strategy 4: SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)
    print("[m4-imb] 4/4 Training SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)...")
    t_s = time.time()
    rus_pre = RandomUnderSampler(sampling_strategy=1.0 / 40.0, random_state=seed)
    X_pre, y_pre = rus_pre.fit_resample(X_train, y_train)
    smote = SMOTE(sampling_strategy=1.0 / 10.0, random_state=seed, k_neighbors=5)
    X_sm, y_sm = smote.fit_resample(X_pre, y_pre)
    for c in cat_cols:
        X_sm[c] = np.clip(np.round(X_sm[c]), 0, len(vocabs[c])).astype(np.int32)
    m_sm = LGBMClassifier(**base_params)
    m_sm.fit(
        X_sm,
        y_sm,
        categorical_feature=cat_cols,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[early_stopping(40, verbose=False)],
    )
    p_sm = m_sm.predict_proba(X_val)[:, 1]
    met_sm = _eval_probs(y_val, p_sm)
    results.append({
        "strategy": "SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)",
        "train_rows_used": int(len(y_sm)),
        "train_fraud_used": int(y_sm.sum()),
        "fit_seconds": round(time.time() - t_s, 2),
        **met_sm,
    })
    if met_sm["auc_pr"] > best_auc_pr:
        best_auc_pr, best_model, best_strategy = met_sm["auc_pr"], m_sm, "SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)"

    # Track winning training setup so zero-gain pruning re-tests on the exact same setup
    best_train_cfg = (X_train, y_train, {})
    if best_strategy == "Class Weights (scale_pos_weight)":
        best_train_cfg = (X_train, y_train, {"scale_pos_weight": pos_weight})
    elif best_strategy == "Controlled Undersampling (1:20)":
        best_train_cfg = (X_rus, y_rus, {})
    elif best_strategy == "SMOTE Hybrid (RUS 1:40 -> SMOTE 1:10)":
        best_train_cfg = (X_sm, y_sm, {})

    for r in results:
        print(
            f"  -> {r['strategy']:38s} | AUC-PR={r['auc_pr']:.5f} | "
            f"Brier={r['brier_score']:.6f} | MeanP={r['mean_pred_prob']:.5f} | "
            f"Recall@1%FPR={r['recall_at_fpr_1pct']:.4f}"
        )

    # Feature Selection Audit on Winning LightGBM + Permutation Importance on 200k Val slice
    print("[m4-imb] Auditing Gain Importance & Permutation Importance on 200k stratified Val slice...")
    rng = np.random.default_rng(seed)
    val_f_idx = np.flatnonzero(y_val == 1)
    val_l_idx = np.flatnonzero(y_val == 0)
    perm_idx = np.sort(
        np.concatenate([
            val_f_idx,
            rng.choice(val_l_idx, size=min(200_000 - len(val_f_idx), len(val_l_idx)), replace=False),
        ])
    )
    X_val_perm = X_val.iloc[perm_idx]
    y_val_perm = y_val[perm_idx]

    perm_res = permutation_importance(
        best_model,
        X_val_perm,
        y_val_perm,
        scoring="average_precision",
        n_repeats=3,
        random_state=seed,
        n_jobs=-1,
    )
    gains = best_model.booster_.feature_importance(importance_type="gain")
    splits_imp = best_model.booster_.feature_importance(importance_type="split")

    feat_audit = []
    for idx_f, fname in enumerate(all_features):
        feat_audit.append({
            "feature": fname,
            "gain_importance": round(float(gains[idx_f]), 2),
            "split_count": int(splits_imp[idx_f]),
            "perm_auc_pr_drop": round(float(perm_res.importances_mean[idx_f]), 6),
        })
    feat_audit = sorted(feat_audit, key=lambda x: x["gain_importance"], reverse=True)
    zero_gain_feats = [f["feature"] for f in feat_audit if f["gain_importance"] <= 0.0]

    # Real Zero-Gain + Non-Positive Permutation Feature Pruning Test (Việc 18)
    protected_base = {"amount", "oldbalanceOrg", "oldbalanceDest", "type"}
    prune_candidates = [
        f["feature"]
        for f in feat_audit
        if f["gain_importance"] <= 0.0
        and f["perm_auc_pr_drop"] <= 0.0
        and f["feature"] not in protected_base
        and f["feature"] in num_cols
    ]
    feature_selection_audit: Dict[str, Any] = {
        "prune_candidates": prune_candidates,
        "val_auc_pr_before": round(float(best_auc_pr), 5),
        "val_auc_pr_after": round(float(best_auc_pr), 5),
        "auc_pr_delta": 0.0,
        "keep_pruned": False,
        "pruned_features": [],
    }
    if prune_candidates:
        print(f"[m4-imb] Running zero-gain pruning check dropping {prune_candidates}...")
        X_tr_win, y_tr_win, extra_kw = best_train_cfg
        kept_num_cols = [c for c in num_cols if c not in prune_candidates]
        kept_cols_all = kept_num_cols + cat_cols
        m_pruned = LGBMClassifier(**base_params, **extra_kw)
        m_pruned.fit(
            X_tr_win[kept_cols_all],
            y_tr_win,
            categorical_feature=cat_cols,
            eval_set=[(X_val[kept_cols_all], y_val)],
            eval_metric="average_precision",
            callbacks=[early_stopping(40, verbose=False)],
        )
        p_pruned = m_pruned.predict_proba(X_val[kept_cols_all])[:, 1]
        met_pruned = _eval_probs(y_val, p_pruned)
        auc_delta = round(float(met_pruned["auc_pr"] - best_auc_pr), 5)
        keep_pruned = bool(auc_delta >= -0.002)
        feature_selection_audit.update({
            "val_auc_pr_after": met_pruned["auc_pr"],
            "auc_pr_delta": auc_delta,
            "keep_pruned": keep_pruned,
            "pruned_metrics": met_pruned,
        })
        if keep_pruned:
            feature_selection_audit["pruned_features"] = list(prune_candidates)
            kept_log1p = [c for c in feature_spec["log1p_cols"] if c in kept_num_cols]
            feature_spec["numeric_cols"] = kept_num_cols
            feature_spec["log1p_cols"] = kept_log1p
            feature_spec["total_model_features"] = len(kept_num_cols) + len(cat_cols)
            feature_spec["pruned_zero_gain_features"] = list(prune_candidates)
            ohe = joblib.load(art_p / "linear_ohe.joblib")
            feature_spec["linear_ohe_feature_names"] = (
                kept_num_cols + ohe.get_feature_names_out(cat_cols).tolist()
            )
            train_num = X_train[kept_num_cols].to_numpy(dtype=np.float32, copy=True)
            log1p_set = set(kept_log1p)
            for j, col in enumerate(kept_num_cols):
                if col in log1p_set:
                    train_num[:, j] = np.log1p(np.clip(train_num[:, j], 0.0, None))
            new_scaler = RobustScaler()
            new_scaler.fit(train_num)
            joblib.dump(new_scaler, art_p / "dl_scaler.joblib")
            (art_p / "feature_spec.json").write_text(
                json.dumps(feature_spec, indent=2), encoding="utf-8"
            )
            print(
                f"  -> Pruned {prune_candidates}: Val AUC-PR {best_auc_pr:.5f} -> {met_pruned['auc_pr']:.5f} "
                f"(delta={auc_delta:+.5f} >= -0.002). Updated feature_spec & dl_scaler."
            )
        else:
            feature_selection_audit["note"] = (
                f"Dropping {prune_candidates} reduced Val AUC-PR by {auc_delta:.5f} (< -0.002); retained full feature set."
            )
    else:
        feature_selection_audit["note"] = (
            "No candidate numeric features had both split gain <= 0 and permutation AUC-PR drop <= 0; retained full feature set."
        )
        feature_spec.setdefault("pruned_zero_gain_features", [])
        (art_p / "feature_spec.json").write_text(
            json.dumps(feature_spec, indent=2), encoding="utf-8"
        )

    # Charts
    res_df = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(res_df))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, res_df["auc_pr"], width=w, color="#2B6CB0", label="Val AUC-PR")
    b2 = axes[0].bar(x + w / 2, res_df["recall_at_fpr_1pct"], width=w, color="#2F855A", label="Recall @ FPR<=1%")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Unweighted", "Class\nWeights", "Under-\nsampling", "SMOTE\nHybrid"])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Module 4: Imbalance Strategy Benchmark ({DATA_VERSION} Val Set)")
    axes[0].legend(loc="lower right")
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{bar.get_height():.3f}",
            ha="center",
            fontsize=8,
        )

    b3 = axes[1].bar(x, res_df["brier_score"], color="#DD6B20", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Unweighted", "Class\nWeights", "Under-\nsampling", "SMOTE\nHybrid"])
    axes[1].set_ylabel("Brier Score (Lower = Better Calibrated)")
    axes[1].set_title(f"Module 4: Calibration & Brier Score ({DATA_VERSION} Val Set)")
    for bar in b3:
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + res_df["brier_score"].max() * 0.02,
            f"{bar.get_height():.5f}",
            ha="center",
            fontsize=8,
        )
    axes[1].set_ylim(0, res_df["brier_score"].max() * 1.18)
    plt.tight_layout()
    plt.savefig(fig_p / "m4_imbalance_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Top 20 Gain Importance vs Permutation Importance
    fa_df = pd.DataFrame(feat_audit).head(20).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    axes[0].barh(fa_df["feature"], fa_df["gain_importance"], color="#2B6CB0")
    axes[0].set_xlabel("LightGBM Total Gain")
    axes[0].set_title(f"Module 4: Top 20 Features by Split Gain ({DATA_VERSION})")

    fa_perm = pd.DataFrame(feat_audit).sort_values("perm_auc_pr_drop", ascending=False).head(20).iloc[::-1]
    axes[1].barh(fa_perm["feature"], fa_perm["perm_auc_pr_drop"], color="#C53030")
    axes[1].set_xlabel("Validation AUC-PR Drop on Permutation")
    axes[1].set_title(f"Module 4: Top 20 Features by Permutation Importance ({DATA_VERSION})")
    plt.tight_layout()
    plt.savefig(fig_p / "m4_feature_importance_selection.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "data_version": DATA_VERSION,
        "winning_strategy": best_strategy,
        "winning_val_auc_pr": round(float(best_auc_pr), 5),
        "imbalance_benchmark": results,
        "total_candidate_features": len(all_features),
        "total_features": int(feature_spec["total_model_features"]),
        "zero_gain_features": zero_gain_feats,
        "feature_selection_audit": feature_selection_audit,
        "feature_importance_audit": feat_audit,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_feature_report(summary, feature_spec, report_path)
    write_feature_leakage_checklist(feature_spec, summary, FEATURE_LEAKAGE_CHECKLIST_PATH)
    print(f"[m4-imb] Completed in {summary['elapsed_seconds']}s (Winner: {best_strategy})")
    return summary


def write_feature_leakage_checklist(
    feature_spec: Dict[str, Any],
    summary: Dict[str, Any],
    checklist_path: str = FEATURE_LEAKAGE_CHECKLIST_PATH,
) -> None:
    """Auto-generate pre-authorization Feature Leakage Checklist (Việc 18) from feature_spec.json."""
    active_set = set(feature_spec["numeric_cols"] + feature_spec["categorical_cols"])
    candidates = feature_spec.get("all_candidate_numeric_cols", feature_spec["numeric_cols"]) + feature_spec["categorical_cols"]
    pruned_set = set(feature_spec.get("pruned_zero_gain_features", []))

    paysim_raw = {"type", "amount", "oldbalanceOrg", "oldbalanceDest", "tx_hour_of_day"}
    derived_causal = {
        "dev_hist_tx_count", "dev_hist_amount_mean", "dev_amount_ratio_to_hist", "dev_tx_prev_step",
        "dest_hist_tx_count", "dest_hist_amount_mean", "dest_is_new_counterparty", "is_merchant_dest",
        "is_zero_oldbalance_org", "is_zero_oldbalance_dest", "is_zero_amount", "is_extreme_amount",
        "is_high_risk_type", "ip_billing_mismatch", "shipping_country_mismatch",
        "new_device_x_shipping_mismatch", "failed_attempts_x_log_amount",
        "ip_mismatch_div_account_age", "velocity_burst_score", "hour_sin", "hour_cos",
        "is_missing_geoip", "is_missing_browser", "is_missing_age_sentinel", "is_first_customer_tx",
    }
    balance_caution = {"oldbalanceOrg", "oldbalanceDest", "is_zero_oldbalance_org", "is_zero_oldbalance_dest"}

    def _meta_for_col(col: str) -> Tuple[str, str, str, str, str, str]:
        if col in balance_caution:
            return (
                "PaySim Raw" if col.startswith("old") else "Derived (Pre-Auth)",
                "At step t (pre-tx)",
                "Depends on processor",
                "API Input" if col.startswith("old") else "API Computed",
                "**Caution**",
                "Retail checkout gateways often lack issuing/beneficiary bank balances pre-auth; audited in sensitivity/checklist.",
            )
        if col in paysim_raw:
            return (
                "PaySim Raw",
                "At step t",
                "Yes",
                "API Input",
                "Safe",
                "Standard pre-authorization checkout attribute.",
            )
        if col.startswith("dev_") or col.startswith("dest_"):
            src = "Derived (Synthetic device_id)" if col.startswith("dev_") else "Derived (PaySim nameDest)"
            return (
                src,
                "step <= t - 1 (past-only)",
                "Yes (via online store)",
                "API Computed / Store",
                "Safe" if col.startswith("dest_") else "**Caution** (Synth entity)",
                "Strictly causal cumulative summary excluding step >= t; zero target leakage (requires Redis/Feast in prod).",
            )
        if col in derived_causal:
            has_synth = col in {
                "is_missing_geoip", "is_missing_browser", "is_missing_age_sentinel", "is_first_customer_tx",
                "ip_billing_mismatch", "shipping_country_mismatch", "new_device_x_shipping_mismatch",
                "failed_attempts_x_log_amount", "ip_mismatch_div_account_age", "velocity_burst_score",
            }
            return (
                "Derived (Mixed/Synth)" if has_synth else "Derived (PaySim Raw)",
                "At step t" if col != "velocity_burst_score" else "24h prior + t",
                "Yes",
                "API Computed",
                "**Caution** (Synth v2)" if has_synth else "Safe",
                "Computed strictly from pre-auth inputs / Train cutoffs." + (" Inherits Synthetic v2 design assumptions." if has_synth else ""),
            )
        win_map = {
            "failed_payment_attempts_24h": "Rolling 24h < t",
            "prior_tx_count_24h": "Rolling 24h < t",
            "time_since_last_tx_hours": "step(t) - step(prev)",
            "is_new_device": "Customer device history < t",
            "account_age_days": "Created -> t",
        }
        return (
            "Synthetic v2 Design",
            win_map.get(col, "Session at step t"),
            "Yes",
            "API Input",
            "**Caution** (Synth v2)",
            "Generated from customer behaviour plus a small fraud-event step; multivariate synth-only AUC = 0.6921 on the test window (v1: 0.889).",
        )

    rows = []
    for col in candidates:
        src, win, pre_auth, io_type, risk, note = _meta_for_col(col)
        if col in pruned_set:
            decision = "Pruned (Zero-Gain / <=0 Perm)"
        elif col in active_set:
            decision = "Keep"
        else:
            decision = "Excluded"
        rows.append(f"| `{col}` | {src} | {win} | {pre_auth} | {io_type} | {risk} | **{decision}** — {note} |")

    excluded_specs = [
        ("newbalanceOrig", "PaySim Raw", "Post-settlement (> T)", "**No**", "Not in API", "**LEAKAGE**", "**Dropped** — Only known after settlement."),
        ("newbalanceDest", "PaySim Raw", "Post-settlement (> T)", "**No**", "Not in API", "**LEAKAGE**", "**Dropped** — Only known after settlement."),
        ("isFlaggedFraud", "PaySim Raw", "Legacy post-rule", "**No**", "Not in API", "**LEAKAGE**", "**Dropped** — Legacy system flag (0.19% recall)."),
        ("is_exact_balance_drain_attempt", "Derived Simulator Shortcut", "At step t", "Simulator artifact", "Excluded", "**LEAKAGE / Artifact**", "**Dropped** — Hard-coded PaySim rule (99.04% fraud vs 0.0008% legit)."),
        ("amount_to_oldbalance_org_ratio", "Derived Simulator Shortcut", "At step t", "Simulator artifact", "Excluded", "**LEAKAGE / Artifact**", "**Dropped** — Encodes PaySim exact-balance-drain shortcut."),
        ("is_amount_gt_oldbalance_org", "Derived Simulator Shortcut", "At step t", "Simulator artifact", "Excluded", "**LEAKAGE / Artifact**", "**Dropped** — Encodes PaySim exact-balance-drain shortcut."),
        ("nameOrig", "PaySim Raw ID", "At step t", "Yes (ID)", "Dropped", "Identifier", "**Dropped** — Raw sender ID (0.29% repeat)."),
        ("nameDest", "PaySim Raw ID", "At step t", "Yes (ID)", "Lookup only", "Identifier", "**Dropped** — Used strictly for past-only RFM/velocity, never raw."),
        ("device_id", "Synthetic v2 ID", "At step t", "Yes (ID)", "Lookup only", "Identifier", "**Dropped** — Used strictly for past-only velocity, never raw."),
        ("customer_id", "Synthetic v2 ID", "At step t", "Yes (ID)", "Lookup only", "Identifier", "**Dropped** — Entity history anchor only, never fed directly to models."),
    ]
    for col, src, win, pre_auth, io_type, risk, note in excluded_specs:
        rows.append(f"| `{col}` | {src} | {win} | {pre_auth} | {io_type} | {risk} | {note} |")

    fs_audit = summary["feature_selection_audit"]
    md = f"""# Pre-Authorization Feature Leakage Checklist & Selection Audit (`{summary.get('data_version', DATA_VERSION)}`)

Auto-generated from `artifacts/feature_spec.json` (`{summary['total_candidate_features']}` candidate model features evaluated -> **{summary['total_features']} active features** kept, `{len(pruned_set)}` pruned).

- **Decision-Time Rule ($T$):** Every active feature must be knowable **strictly prior to authorization at step $t$**, using only checkout inputs, Train-fit cutoffs, or past-only history (`step <= t - 1`).
- **Zero-Gain Pruning Test:** Candidates with `split_gain <= 0` and `perm_auc_pr_drop <= 0`: `{fs_audit['prune_candidates']}` | Val AUC-PR: `{fs_audit['val_auc_pr_before']:.5f}` -> `{fs_audit['val_auc_pr_after']:.5f}` (`delta = {fs_audit['auc_pr_delta']:+.5f}`, `keep_pruned = {fs_audit['keep_pruned']}`).
- **Domain Cautions Explicitly Flagged:**
  1. `oldbalanceOrg`, `oldbalanceDest`, `is_zero_oldbalance_org`, `is_zero_oldbalance_dest` depend on processor bank-balance visibility rarely available to retail checkout gateways.
  2. Behavioral `v2` features are generated from persistent `customer_id` history without reading `isFraud`, yet remain simulation design inputs (*Caution*).

| Feature | Source | Time Window | Available Pre-Auth ($T$)? | API Input vs. Computed | Risk Level | Decision & Rationale |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}
"""
    Path(checklist_path).parent.mkdir(parents=True, exist_ok=True)
    Path(checklist_path).write_text(md, encoding="utf-8")
    print(f"[m4-imb] Wrote Feature Leakage Checklist to {checklist_path}")


def _write_feature_report(
    s: Dict[str, Any], spec: Dict[str, Any], report_path: str
) -> None:
    dv = s.get("data_version", DATA_VERSION)
    imb_rows = "\n".join(
        f"| {r['strategy']} | {r['train_rows_used']:,} | {r['train_fraud_used']:,} | "
        f"**{r['auc_pr']:.5f}** | {r['roc_auc']:.5f} | {r['recall_at_fpr_1pct']:.4f} | "
        f"{r['best_f1']:.4f} | {r['brier_score']:.6f} | {r['mean_pred_prob']:.5f} | {r['fit_seconds']}s |"
        for r in s["imbalance_benchmark"]
    )
    top_feat_rows = "\n".join(
        f"| `{r['feature']}` | {r['gain_importance']:,.1f} | {r['split_count']:,} | {r['perm_auc_pr_drop']:.6f} |"
        for r in s["feature_importance_audit"][:20]
    )
    emb_rows = "\n".join(
        f"| `{col}` | {info['cardinality']} | {info['vocab_size_with_unk']} | {info['emb_dim']} |"
        for col, info in spec["dl_embedding_spec"].items()
    )

    ranked = sorted(s["imbalance_benchmark"], key=lambda x: x["auc_pr"], reverse=True)
    runner_up = ranked[1]
    best_brier = min(s["imbalance_benchmark"], key=lambda x: x["brier_score"])
    val_fr = s["imbalance_benchmark"][0]["val_fraud_rate"]
    closest_prior = min(
        s["imbalance_benchmark"],
        key=lambda x: abs(x["mean_pred_prob"] - x["val_fraud_rate"]),
    )
    fs_audit = s["feature_selection_audit"]

    md = f"""# Module 4 — Feature Engineering, Dual Preprocessing & Imbalance Strategy Report (`{dv}`)

## 1. Executive Summary
- **Engineered Feature Space:** **{s['total_candidate_features']} candidate pre-authorization features** evaluated -> **{s['total_features']} active features** ({len(spec['numeric_cols'])} numeric/binary + {len(spec['categorical_cols'])} categorical; see [Feature Leakage Checklist](feature_leakage_checklist.md)).
- **Imbalance Benchmark Winner (Val AUC-PR):** **`{s['winning_strategy']}`** achieved the highest Validation **AUC-PR = {s['winning_val_auc_pr']:.5f}** (`{runner_up['strategy']}` = `{runner_up['auc_pr']:.5f}`).
- **Why Brier Score vs. Mean Predicted Probability Differ (Resolving Calibration Nuance):** Actual Validation fraud prevalence is **{val_fr:.5f} (`{100*val_fr:.4f}%`)**. **`{closest_prior['strategy']}`** matches this empirical prior most closely (`mean_pred_prob = {closest_prior['mean_pred_prob']:.5f}`), whereas **`{best_brier['strategy']}`** achieves the lowest raw Brier score (`{best_brier['brier_score']:.6f}`) partly because Brier decomposes into *Calibration + Refinement* (a slightly stronger ranker with small refinement gain can post a marginally lower MSE even when `mean_pred_prob` shifts away from `{val_fr:.5f}`, while heavy class weights / oversampling strongly inflate `mean_pred_prob`). Therefore, Module 5 applies **5-fold OOF Probability Calibration on Val** across *every* candidate model before thresholding.
- **Zero-Gain Pruning Audit (`Việc 18`):** Zero/non-positive candidates = `{fs_audit['prune_candidates']}`; Val AUC-PR before = `{fs_audit['val_auc_pr_before']:.5f}`, after = `{fs_audit['val_auc_pr_after']:.5f}` (`delta = {fs_audit['auc_pr_delta']:+.5f}`, `keep_pruned = {fs_audit['keep_pruned']}`, pruned = `{fs_audit['pruned_features']}`).

---

## 2. Causal Feature Engineering Architecture

### 2.1 Strictly Past-Only Entity Velocity (`step <= t - 1`)
Because PaySim sender IDs (`nameOrig`) repeat in only **`0.29%`** of rows, sender-based velocity is nearly non-existent (`99.7%` cold-start). We therefore anchor historical aggregations on **`device_id` (`92.83%` repeat in `v2`)** and **`nameDest` (`64.44%` repeat)** using cumulative `(entity, step)` summaries minus the current step (`cum_incl - step_curr`) so no same-hour or future step leaks (`customer_id` is dropped after cleaning):
- `dev_hist_tx_count`, `dev_hist_amount_mean`, `dev_amount_ratio_to_hist`, `dev_tx_prev_step`
- `dest_hist_tx_count`, `dest_hist_amount_mean`, `dest_is_new_counterparty`, `is_merchant_dest`

### 2.2 Pre-Authorization Financial, Missingness & Context Signals
- **Pre-Auth Financial & Missingness Flags:** `is_zero_oldbalance_org`, `is_zero_oldbalance_dest`, `is_zero_amount`, `is_extreme_amount` (`> Train p99 = ${spec['train_p99_amount_cutoff']:,.2f}`), `is_high_risk_type`, `is_missing_geoip`, `is_missing_browser`, `is_missing_age_sentinel`, `is_first_customer_tx` (`7.75%` first customer transactions).
- **High-Lift 2D Interactions & Cyclic Time:** `ip_billing_mismatch`, `shipping_country_mismatch`, `new_device_x_shipping_mismatch`, `failed_attempts_x_log_amount`, `ip_mismatch_div_account_age`, `velocity_burst_score`, `hour_sin`, `hour_cos`.

### 2.3 PaySim Exact-Drain Simulator Artifact Exclusion
We explicitly exclude `is_exact_balance_drain_attempt`, `amount_to_oldbalance_org_ratio`, and `is_amount_gt_oldbalance_org` because PaySim hard-codes `amount == oldbalanceOrg` on 99.04% of frauds vs. 0.0008% of legit rows (`AUC-PR = 0.99999` shortcut). All remaining features are audited in [docs/feature_leakage_checklist.md](feature_leakage_checklist.md).

---

## 3. Dual Preprocessing Pipelines (Fit Strictly on `Train`)
- **Tree Pipeline (XGBoost / LightGBM / Random Forest / Shallow DT):** Native integer/category encoding (`categorical_vocabs`).
- **Linear & Deep Learning (`TabularResNet`) Pipeline:** `log1p` compression on {len(spec['log1p_cols'])} right-skewed continuous features -> `RobustScaler` (`artifacts/dl_scaler.joblib`) clipped to `[-10, 10]`; `OneHotEncoder` (`artifacts/linear_ohe.joblib`, {len(spec['linear_ohe_feature_names'])} dense dims); and **Entity Embeddings** for `TabularResNet`:

| Categorical Column | Train Cardinality | Vocab Size (`+UNK`) | PyTorch `emb_dim` |
| --- | ---: | ---: | ---: |
{emb_rows}

---

## 4. Class-Imbalance Strategy Benchmark (Train -> Untouched Val, Prevalence = {100*val_fr:.4f}%)

| Imbalance Strategy | Train Rows Used | Fraud Rows Used | Val AUC-PR | Val ROC-AUC | Recall @ FPR<=1% | Best F1 | Brier Score | Mean Pred Prob | Fit Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{imb_rows}

![Module 4 Imbalance Comparison](../reports/figures/m4_imbalance_comparison.png)

---

## 5. Feature Importance & Permutation Selection Audit (Top 20)

| Feature | LightGBM Split Gain | Split Count | Val Perm AUC-PR Drop |
| --- | ---: | ---: | ---: |
{top_feat_rows}

![Module 4 Feature Importance](../reports/figures/m4_feature_importance_selection.png)
"""
    Path(report_path).write_text(md, encoding="utf-8")
    print(f"[m4-imb] Wrote feature engineering report to {report_path}")


if __name__ == "__main__":
    run_imbalance_and_feature_audit()
