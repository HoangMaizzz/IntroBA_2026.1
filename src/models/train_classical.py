"""Module 5 (Part 1): Train Classical ML Models (LogReg, Shallow DT, RF, XGBoost, LightGBM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from xgboost import XGBClassifier

from src import config as _cfg
from src.config import (
    ARTIFACTS_DIR,
    COST_CONFIG,
    DATA_VERSION,
    EDA_FIGURES_DIR,
    OUT_ROOT,
    PREDS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TUNE_MIN_STEP,
    XGB_DEVICE,
)

DECISION_TREE_RULES_PATH: str = getattr(
    _cfg, "DECISION_TREE_RULES_PATH", f"{OUT_ROOT}/reports/decision_tree_rules.txt"
)
DECISION_TREE_REPORT_PATH: str = getattr(
    _cfg, "DECISION_TREE_REPORT_PATH", f"{OUT_ROOT}/docs/decision_tree_rules.md"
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


def _refit_xgb(tuned: XGBClassifier, strategy: str, X: pd.DataFrame, y: np.ndarray, resampled) -> XGBClassifier:
    """Refit the chosen strategy on all of train with the number of trees found on the tuning window."""
    trees = int(tuned.best_iteration) + 1
    params = {**tuned.get_params(), "n_estimators": trees, "early_stopping_rounds": None}
    model = XGBClassifier(**params).fit(*(resampled if strategy == "smote_hybrid_m4" else (X, y)))
    model.get_booster().set_attr(best_iteration=str(trees - 1))
    return model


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


def _extract_top_dt_rules(
    dt: DecisionTreeClassifier,
    feature_names: List[str],
    vocabs: Dict[str, Dict[str, int]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Extract highest-fraud-proportion IF-THEN paths from shallow DecisionTreeClassifier."""
    tree = dt.tree_
    inv_vocabs = {col: {v: k for k, v in mp.items()} for col, mp in vocabs.items()}
    paths: List[Dict[str, Any]] = []

    def _format_cond(feat: str, thresh: float, is_left: bool) -> str:
        op = "<=" if is_left else ">"
        if feat in inv_vocabs:
            # Show matching category names cleanly when feature is an integer-coded category
            id_map = inv_vocabs[feat]
            if is_left:
                cats = [name for idx_c, name in sorted(id_map.items()) if idx_c <= thresh]
            else:
                cats = [name for idx_c, name in sorted(id_map.items()) if idx_c > thresh]
            if cats:
                return f"{feat} IN {{{', '.join(cats)}}}"
        return f"{feat} {op} {thresh:,.2f}"

    def _recurse(node: int, conds: List[str]) -> None:
        if tree.feature[node] < 0:  # leaf
            vals = tree.value[node][0]
            total_w = float(vals.sum())
            fraud_prop = float(vals[1] / total_w) if total_w > 0 else 0.0
            n_samples = int(tree.n_node_samples[node])
            paths.append({
                "rule_if": " AND ".join(conds) if conds else "ALL",
                "weighted_fraud_share": round(fraud_prop, 4),
                "leaf_samples": n_samples,
                "action": "HIGH RISK -> Review / Block" if fraud_prop >= 0.5 else "Low Risk",
            })
            return
        fname = feature_names[tree.feature[node]]
        thr = float(tree.threshold[node])
        _recurse(int(tree.children_left[node]), conds + [_format_cond(fname, thr, True)])
        _recurse(int(tree.children_right[node]), conds + [_format_cond(fname, thr, False)])

    _recurse(0, [])
    fraud_paths = sorted(
        [p for p in paths if p["weighted_fraud_share"] >= 0.5],
        key=lambda x: (x["weighted_fraud_share"], x["leaf_samples"]),
        reverse=True,
    )
    if not fraud_paths:
        fraud_paths = sorted(paths, key=lambda x: x["weighted_fraud_share"], reverse=True)
    return fraud_paths[:top_k]


def _render_cost_decision_tree_and_doc(
    dt: DecisionTreeClassifier,
    feature_names: List[str],
    vocabs: Dict[str, Dict[str, int]],
    dt_meta: Dict[str, Any],
    fig_dir: Path,
    rules_txt_path: str,
    rules_md_path: str,
) -> None:
    """Export shallow tree visuals/rules plus Lecture 2 analytical Cost Decision Tree."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path(rules_txt_path).parent.mkdir(parents=True, exist_ok=True)
    Path(rules_md_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Text & plot of Shallow Decision Tree
    rules_txt = export_text(dt, feature_names=feature_names, decimals=2)
    Path(rules_txt_path).write_text(rules_txt, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(24, 10.5))
    plot_tree(
        dt,
        feature_names=feature_names,
        class_names=["Legit", "Fraud"],
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=8,
        precision=2,
        ax=ax,
    )
    ax.set_title(
        f"Interpretable Shallow Decision Tree Baseline (max_depth=4, min_samples_leaf=500, {DATA_VERSION}) | "
        f"Val AUC-PR={dt_meta['val_raw_metrics']['auc_pr']:.4f}",
        fontsize=13,
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "m5_00_shallow_tree.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Analytical Cost Decision Tree & Breakeven Curve (Việc 9 steps 3-4)
    c_cb = COST_CONFIG.chargeback_fee_usd
    c_rev = COST_CONFIG.manual_review_cost_usd
    c_fd = COST_CONFIG.false_decline_friction_cost_usd
    p_block_vs_rev = (c_fd - c_rev) / c_fd  # (15 - 4) / 15 = 11/15 = 0.7333

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    ax0 = axes[0]
    ax0.axis("off")
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.set_title("Analytical Cost Decision Tree (1 Tx with prob=p, amount=A)", fontsize=11.5, fontweight="bold")

    bbox_root = dict(boxstyle="round,pad=0.45", facecolor="#EDF2F7", edgecolor="#2D3748", lw=1.5)
    bbox_app = dict(boxstyle="round,pad=0.4", facecolor="#EBF8FF", edgecolor="#2B6CB0", lw=1.3)
    bbox_rev = dict(boxstyle="round,pad=0.4", facecolor="#FFFAF0", edgecolor="#DD6B20", lw=1.3)
    bbox_blk = dict(boxstyle="round,pad=0.4", facecolor="#FFF5F5", edgecolor="#C53030", lw=1.3)

    ax0.text(1.4, 5.0, "Decision Node\nScore = p\nOrder = $A", ha="center", va="center", fontsize=9.5, bbox=bbox_root)
    ax0.text(7.2, 8.2, f"Auto-Approve\nE[Cost] = p * (A + ${c_cb:.0f})\n(Optimal if p <= {c_rev:.0f}/(A+{c_cb:.0f}))", ha="center", va="center", fontsize=9.0, bbox=bbox_app)
    ax0.text(7.2, 5.0, f"Manual Review\nE[Cost] = ${c_rev:.0f} (if 100% catch)\n(Optimal if {c_rev:.0f}/(A+{c_cb:.0f}) < p <= 11/15)", ha="center", va="center", fontsize=9.0, bbox=bbox_rev)
    ax0.text(7.2, 1.8, f"Auto-Block\nE[Cost] = (1 - p) * ${c_fd:.0f}\n(Optimal if p > 11/15 = {p_block_vs_rev:.4f})", ha="center", va="center", fontsize=9.0, bbox=bbox_blk)

    for y_end in (8.2, 5.0, 1.8):
        ax0.annotate("", xy=(4.4, y_end), xytext=(2.7, 5.0), arrowprops=dict(arrowstyle="->", lw=1.6, color="#4A5568"))

    ax1 = axes[1]
    amts = np.geomspace(50.0, 1_000_000.0, 300)
    p_rev_curve = c_rev / (amts + c_cb)
    p_blk_line = np.full_like(amts, p_block_vs_rev)
    ax1.fill_between(amts, 0.0, p_rev_curve, color="#BEE3F8", alpha=0.55, label="Auto-Approve Region")
    ax1.fill_between(amts, p_rev_curve, p_blk_line, color="#FEEBC8", alpha=0.65, label="Manual Review Region (constrained by 5% cap)")
    ax1.fill_between(amts, p_blk_line, 1.0, color="#FED7D7", alpha=0.65, label=f"Auto-Block Region (p > 11/15 = {p_block_vs_rev:.2f})")
    ax1.plot(amts, p_rev_curve, color="#2B6CB0", lw=2.2, label=f"Approve vs Review Breakeven: p = {c_rev:.0f}/(A+{c_cb:.0f})")
    ax1.plot(amts, p_blk_line, color="#C53030", lw=2.2, linestyle="--", label=f"Review vs Block Breakeven: p = 11/15 ({p_block_vs_rev:.3f})")
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.0)
    ax1.set_xlabel("Transaction Amount A (USD, Log Scale)")
    ax1.set_ylabel("Calibrated Fraud Probability p")
    ax1.set_title("Breakeven Policy Boundaries by Transaction Amount A", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="center right", fontsize=8.0)
    plt.tight_layout()
    plt.savefig(fig_dir / "m5_00b_cost_decision_tree.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Markdown Rules & Breakeven Report
    top_rules = _extract_top_dt_rules(dt, feature_names, vocabs, top_k=3)
    rule_lines = "\n".join(
        f"{idx}. **IF** `{r['rule_if']}` **THEN** *{r['action']}* "
        f"(Train weighted fraud share = `{100*r['weighted_fraud_share']:.1f}%`, leaf sample count = `{r['leaf_samples']:,}`)."
        for idx, r in enumerate(top_rules, 1)
    )
    be_rows = "\n".join(
        f"| ${a:,.0f} | {100.0 * c_rev / (a + c_cb):.4f}% (`{c_rev / (a + c_cb):.6f}`) | {100.0 * p_block_vs_rev:.2f}% (`11/15`) |"
        for a in (100, 1000, 10000, 100000, 441423)
    )

    md = f"""# Shallow Decision Tree & Analytical Cost Decision Tree (`{DATA_VERSION}`)

## 1. Interpretable Shallow Decision Tree Baseline (`max_depth=4`, `min_samples_leaf=500`)
- **Validation AUC-PR:** `{dt_meta['val_raw_metrics']['auc_pr']:.5f}` | **Test AUC-PR:** `{dt_meta['test_raw_metrics']['auc_pr']:.5f}`
- **Structure:** Depth `{dt_meta['tree_depth']}`, `{dt_meta['n_leaves']}` leaf nodes, single-row CPU latency `{dt_meta['latency_ms_per_tx']} ms`.
- **Visualizations:** [Shallow Tree](../reports/figures/m5_00_shallow_tree.png) | [Cost Decision Tree](../reports/figures/m5_00b_cost_decision_tree.png) | Full text rules: `reports/decision_tree_rules.txt`.

### Top 3 Human-Readable Analyst Rules (`IF - THEN`)
{rule_lines}

## 2. Analytical Expected-Cost Decision Tree & Breakeven Thresholds
For a single transaction of amount $A$ and calibrated fraud probability $p$, assuming review cost `\\${c_rev:.0f}`, chargeback fee `\\${c_cb:.0f}`, false-decline friction `\\${c_fd:.0f}`, and 100% analyst catch rate:
- **Auto-Approve Expected Cost:** $p \\cdot (A + {c_cb:.0f})$
- **Manual Review Cost:** ${c_rev:.0f}$
- **Auto-Block Expected Cost:** $(1 - p) \\cdot {c_fd:.0f}$

Equating branches yields two closed-form breakeven thresholds:
- **Review becomes cheaper than Approve when:** $p > \\frac{{{c_rev:.0f}}}{{A + {c_cb:.0f}}}$
- **Auto-Block becomes cheaper than Manual Review when:** $(1 - p) \\cdot {c_fd:.0f} < {c_rev:.0f} \\iff p > \\frac{{{c_fd - c_rev:.0f}}}{{{c_fd:.0f}}} = \\frac{{11}}{{15}} \\approx 0.7333$ *(independent of $A$ when analyst catch rate = 100%!)*.

| Order Amount $A$ | Breakeven $p^*$ (Approve vs. Review) | Breakeven $p^{{**}}$ (Review vs. Block) |
| ---: | ---: | ---: |
{be_rows}

### Why Single Global Thresholds Approximate Amount-Dependent Rules
A single probability cutoff $\\tau_{{\\text{{review}}}}$ treats a `\\$50` order and a `\\$500,000` order identically, whereas the true cost-optimal boundary $p > 4/(A+25)$ drops sharply as $A$ rises (`3.2%` at `\\$100` vs. `0.0009%` at median PaySim fraud `\\$441k`). Under a fixed `5%` analyst queue capacity, ranking queued cases by Expected Dollar Exposure ($p \\times A$) and adopting **amount-tiered review thresholds** is recommended as the next policy iteration beyond flat $\\tau_{{\\text{{review}}}}$.
"""
    Path(rules_md_path).write_text(md, encoding="utf-8")
    print(f"[m5-ml] Wrote Shallow DT & Cost Decision Tree rules to {rules_md_path}")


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
    tune = (train_df["step"] >= TUNE_MIN_STEP).to_numpy()  # early stopping and strategy choice, not validation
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
    # 2. Shallow Interpretable Decision Tree (max_depth=4) + Random Forest (~320k subset)
    # -------------------------------------------------------------------------
    print("[m5-ml] Preparing stratified ~320k train subset for Shallow DT & Random Forest...")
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

    print("[m5-ml] 2a/5 Training Shallow Decision Tree (max_depth=4, min_samples_leaf=500)...")
    t_m = time.time()
    dt_shallow = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=500,
        class_weight="balanced",
        random_state=seed,
    )
    dt_shallow.fit(X_tr_rf, y_train[rf_idx])
    fit_sec_dt = round(time.time() - t_m, 2)
    p_va_dt = dt_shallow.predict_proba(X_va_rf)[:, 1].astype(np.float32)
    p_te_dt = dt_shallow.predict_proba(X_te_rf)[:, 1].astype(np.float32)
    p_oo_dt = dt_shallow.predict_proba(X_oo_rf)[:, 1].astype(np.float32)
    lat_dt = _measure_single_tx_latency_ms(dt_shallow.predict_proba, X_te_rf.iloc[:1])
    joblib.dump(dt_shallow, art_p / "dt_shallow.joblib", compress=3)
    np.savez_compressed(pred_p / "dt_shallow.npz", val=p_va_dt, test=p_te_dt, oot=p_oo_dt)
    training_meta["dt_shallow"] = {
        "fit_seconds": fit_sec_dt,
        "train_rows_used": int(len(rf_idx)),
        "max_depth": 4,
        "min_samples_leaf": 500,
        "tree_depth": int(dt_shallow.get_depth()),
        "n_leaves": int(dt_shallow.get_n_leaves()),
        "latency_ms_per_tx": lat_dt,
        "artifact_mb": round((art_p / "dt_shallow.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_dt),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_dt),
    }
    _render_cost_decision_tree_and_doc(
        dt=dt_shallow,
        feature_names=list(X_tr_rf.columns),
        vocabs=vocabs,
        dt_meta=training_meta["dt_shallow"],
        fig_dir=Path(EDA_FIGURES_DIR),
        rules_txt_path=DECISION_TREE_RULES_PATH,
        rules_md_path=DECISION_TREE_REPORT_PATH,
    )
    print(f"  -> Shallow DT Val AUC-PR={training_meta['dt_shallow']['val_raw_metrics']['auc_pr']:.5f}, Test AUC-PR={training_meta['dt_shallow']['test_raw_metrics']['auc_pr']:.5f}")
    del dt_shallow

    print("[m5-ml] 2b/5 Training Random Forest on stratified ~320k train subset...")
    t_m = time.time()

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

    # Boosting: choose the imbalance strategy and the number of trees on the tuning window
    # (last 40 hours of train), then refit that choice on all of train.
    X_fit, y_fit = X_tr_tree[~tune], y_train[~tune]
    X_tune, y_tune = X_tr_tree[tune], y_train[tune]

    # SMOTE Hybrid candidate (RUS 1:40 -> SMOTE 1:10)
    X_tr_numcat = X_fit.copy()
    for c in cat_cols:
        X_tr_numcat[c] = X_tr_numcat[c].astype(np.int32)
    rus_pre = RandomUnderSampler(sampling_strategy=1.0 / 40.0, random_state=seed)
    X_pre, y_pre = rus_pre.fit_resample(X_tr_numcat, y_fit)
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
    print("[m5-ml] 3/4 Training XGBoost...")
    t_m = time.time()
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    sqrt_spw = float(np.sqrt(n_neg / max(1, n_pos)))

    best_xgb = None
    xgb_tuning: Dict[str, float] = {}
    best_xgb_strategy = "full_spw_1.0"
    best_xgb_ap = -1.0
    xgb_candidates = [
        ("full_spw_1.0", X_fit, y_fit, 1.0),
        ("full_spw_5.0", X_fit, y_fit, 5.0),
        (f"full_spw_{sqrt_spw:.1f}", X_fit, y_fit, sqrt_spw),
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
        cand.fit(X_c, y_c, eval_set=[(X_tune, y_tune)], verbose=False)
        ap_cand = float(average_precision_score(y_tune, cand.predict_proba(X_tune)[:, 1]))
        xgb_tuning[strat_name] = round(ap_cand, 5)
        print(f"    XGB ({strat_name}, best_iter={cand.best_iteration}) Tuning AUC-PR={ap_cand:.5f}")
        if ap_cand > best_xgb_ap:
            best_xgb_ap = ap_cand
            best_xgb = cand
            best_xgb_strategy = strat_name

    best_xgb = _refit_xgb(best_xgb, best_xgb_strategy, X_tr_tree, y_train, (X_sm_tree, y_sm))
    fit_sec_xgb = round(time.time() - t_m, 2)
    p_va_xgb = best_xgb.predict_proba(X_va_tree)[:, 1].astype(np.float32)
    p_te_xgb = best_xgb.predict_proba(X_te_tree)[:, 1].astype(np.float32)
    p_oo_xgb = best_xgb.predict_proba(X_oo_tree)[:, 1].astype(np.float32)
    best_xgb.set_params(device="cpu")
    lat_xgb = _measure_single_tx_latency_ms(best_xgb.predict_proba, X_te_tree.iloc[:1])
    joblib.dump(best_xgb, art_p / "xgb.joblib", compress=3)
    best_xgb.save_model(str(art_p / "xgb.ubj"))
    np.savez_compressed(pred_p / "xgb.npz", val=p_va_xgb, test=p_te_xgb, oot=p_oo_xgb)
    training_meta["xgb"] = {
        "fit_seconds": fit_sec_xgb,
        "selected_strategy": best_xgb_strategy,
        "tuning_window_auc_pr": xgb_tuning,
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
    lgb_tuning: Dict[str, float] = {}
    best_lgb_strategy = "full_spw_1.0"
    best_lgb_ap = -1.0
    lgb_candidates = [
        ("full_spw_1.0", X_fit, y_fit, 1.0),
        ("full_spw_5.0", X_fit, y_fit, 5.0),
        (f"full_spw_{sqrt_spw:.1f}", X_fit, y_fit, sqrt_spw),
        ("smote_hybrid_m4", X_sm_tree, y_sm, 1.0),
    ]
    for strat_name, X_c, y_c, spw in lgb_candidates:
        cand = LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            min_child_weight=0.1,
            reg_lambda=1.0,
            max_delta_step=2.0,
            metric="average_precision",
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
            eval_set=[(X_tune, y_tune)],
            callbacks=[early_stopping(50, verbose=False)],
        )
        ap_cand = float(average_precision_score(y_tune, cand.predict_proba(X_tune)[:, 1]))
        lgb_tuning[strat_name] = round(ap_cand, 5)
        print(f"    LGBM ({strat_name}, best_iter={cand.best_iteration_}) Tuning AUC-PR={ap_cand:.5f}")
        if ap_cand > best_lgb_ap:
            best_lgb_ap = ap_cand
            best_lgb = cand
            best_lgb_strategy = strat_name

    lgb_trees = int(best_lgb.best_iteration_)
    params = {**best_lgb.get_params(), "n_estimators": lgb_trees}
    rows = (X_sm_tree, y_sm) if best_lgb_strategy == "smote_hybrid_m4" else (X_tr_tree, y_train)
    best_lgb = LGBMClassifier(**params).fit(*rows, categorical_feature=cat_cols)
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
        "tuning_window_auc_pr": lgb_tuning,
        "best_iteration": lgb_trees,
        "latency_ms_per_tx": lat_lgb,
        "artifact_mb": round((art_p / "lgbm.joblib").stat().st_size / 1e6, 3),
        "val_raw_metrics": compute_classification_metrics(y_val, p_va_lgb),
        "test_raw_metrics": compute_classification_metrics(y_test, p_te_lgb),
    }
    print(f"  -> LGBM ({best_lgb_strategy}) Test AUC-PR={training_meta['lgbm']['test_raw_metrics']['auc_pr']:.5f}")

    training_meta["data_version"] = DATA_VERSION
    (art_p / "classical_training_meta.json").write_text(
        json.dumps(training_meta, indent=2), encoding="utf-8"
    )
    print(f"[m5-ml] Classical ML training finished in {round(time.time() - t0, 2)}s")
    return training_meta


if __name__ == "__main__":
    train_classical_models()
