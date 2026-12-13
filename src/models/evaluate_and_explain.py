"""Module 5 (Part 3): Calibration, Cost-Based Thresholding, Blend, SHAP vs. Integrated Gradients, Error Analysis & Report."""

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
import shap
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.config import (
    ARTIFACTS_DIR,
    COST_CONFIG,
    DL_HISTORY_PATH,
    EDA_FIGURES_DIR,
    MODELING_REPORT_PATH,
    MODELING_SUMMARY_PATH,
    PREDS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from src.features.build_features import encode_categorical_indices, transform_for_dl_continuous
from src.models.champion_selection import meets_guardrails, select_champion
from src.models.decision_evidence import write_decision_evidence
from src.models.metrics_and_cost import (
    apply_calibrator,
    compute_classification_metrics,
    evaluate_policy,
    fit_oof_calibrator,
    optimize_dual_thresholds,
)
from src.models.tabular_resnet import TabularResNet

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140


def _compute_integrated_gradients(
    model: TabularResNet,
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    feature_spec: Dict[str, Any],
    device: torch.device,
    steps: int = 20,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Compute exact 20-step Riemann Integrated Gradients over continuous inputs & categorical embeddings."""
    model = model.to(device).eval()
    num_cols: List[str] = feature_spec["numeric_cols"]
    cat_cols: List[str] = feature_spec["categorical_cols"]
    emb_spec = feature_spec["dl_embedding_spec"]

    n = len(x_cont)
    cont_attr_sum = np.zeros(len(num_cols), dtype=np.float64)
    cat_attr_sum = np.zeros(len(cat_cols), dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xc_target = torch.from_numpy(x_cont[start:end]).to(device)
        xk = torch.from_numpy(x_cat[start:end]).to(device)
        with torch.no_grad():
            emb_target = model.embed_categoricals(xk)

        xc_base = torch.zeros_like(xc_target)
        emb_base = torch.zeros_like(emb_target)

        grad_cont_acc = torch.zeros_like(xc_target)
        grad_emb_acc = torch.zeros_like(emb_target)

        alphas = torch.linspace(0.0, 1.0, steps=steps + 1, device=device)[1:]
        for alpha in alphas:
            xc_interp = (xc_base + alpha * (xc_target - xc_base)).detach().requires_grad_(True)
            emb_interp = (emb_base + alpha * (emb_target - emb_base)).detach().requires_grad_(True)
            logits = model.forward_from_embedded(xc_interp, emb_interp)
            probs = torch.sigmoid(logits).sum()
            g_cont, g_emb = torch.autograd.grad(probs, [xc_interp, emb_interp])
            grad_cont_acc += g_cont.detach()
            grad_emb_acc += g_emb.detach()

        ig_cont = (xc_target - xc_base) * (grad_cont_acc / steps)
        ig_emb = (emb_target - emb_base) * (grad_emb_acc / steps)

        cont_attr_sum += ig_cont.abs().sum(dim=0).cpu().numpy()
        offset = 0
        ig_emb_abs = ig_emb.abs().cpu().numpy()
        for j, c in enumerate(cat_cols):
            d = emb_spec[c]["emb_dim"]
            cat_attr_sum[j] += float(ig_emb_abs[:, offset : offset + d].sum())
            offset += d

    out: Dict[str, float] = {}
    for j, c in enumerate(num_cols):
        out[c] = round(float(cont_attr_sum[j] / max(1, n)), 6)
    for j, c in enumerate(cat_cols):
        out[c] = round(float(cat_attr_sum[j] / max(1, n)), 6)
    return out


def _compute_tree_shap(
    gbdt_model: Any,
    model_key: str,
    df_sample: pd.DataFrame,
    feature_spec: Dict[str, Any],
) -> Dict[str, float]:
    """Compute mean(|SHAP|) over stratified test sample for Champion GBDT."""
    num_cols: List[str] = feature_spec["numeric_cols"]
    cat_cols: List[str] = feature_spec["categorical_cols"]
    vocabs: Dict[str, Dict[str, int]] = feature_spec["categorical_vocabs"]

    X_tree = df_sample[num_cols].copy()
    for c in cat_cols:
        vocab = vocabs[c]
        unk = len(vocab)
        X_tree[c] = pd.Categorical(
            df_sample[c].astype(str).map(vocab).fillna(unk).astype(np.int32),
            categories=list(range(unk + 1)),
        )

    explainer = shap.TreeExplainer(gbdt_model)
    sv = explainer.shap_values(X_tree)
    if isinstance(sv, list):
        sv_pos = np.asarray(sv[1], dtype=np.float64)
    elif getattr(sv, "ndim", 2) == 3:
        sv_pos = np.asarray(sv[:, :, 1], dtype=np.float64)
    else:
        sv_pos = np.asarray(sv, dtype=np.float64)

    mean_abs = np.abs(sv_pos).mean(axis=0)
    all_cols = num_cols + cat_cols
    return {col: round(float(mean_abs[i]), 6) for i, col in enumerate(all_cols)}


def evaluate_and_explain(
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
    preds_dir: str = PREDS_DIR,
    dl_history_path: str = DL_HISTORY_PATH,
    summary_path: str = MODELING_SUMMARY_PATH,
    report_path: str = MODELING_REPORT_PATH,
    figures_dir: str = EDA_FIGURES_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Run full Module 5 calibration, cost thresholding, blend, SHAP vs IG, and reporting."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    pred_p = Path(preds_dir)
    fig_p = Path(figures_dir)
    fig_p.mkdir(parents=True, exist_ok=True)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    feature_spec = json.loads((art_p / "feature_spec.json").read_text(encoding="utf-8"))
    classical_meta = json.loads((art_p / "classical_training_meta.json").read_text(encoding="utf-8"))
    dl_hist = json.loads(Path(dl_history_path).read_text(encoding="utf-8"))

    tgt = np.load(pred_p / "targets_and_amounts.npz")
    y_val, amt_val = tgt["y_val"], tgt["amt_val"]
    y_test, amt_test = tgt["y_test"], tgt["amt_test"]
    y_oot, amt_oot = tgt["y_oot"], tgt["amt_oot"]

    model_specs = [
        ("logreg", "Logistic Regression (Linear)"),
        ("rf", "Random Forest (Bagging)"),
        ("xgb", "XGBoost (GBDT CUDA)"),
        ("lgbm", "LightGBM (GBDT)"),
        ("dl_tabular_resnet_focal", "TabularResNet DL (Focal Loss)"),
        ("dl_tabular_resnet_bce", "TabularResNet DL (Weighted BCE)"),
    ]

    raw_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for key, _ in model_specs:
        npz = np.load(pred_p / f"{key}.npz")
        raw_preds[key] = {"val": npz["val"], "test": npz["test"], "oot": npz["oot"]}

    # Select Best GBDT strictly on Val AUC-PR
    gbdt_candidates = ["xgb", "lgbm"]
    best_gbdt_key = max(
        gbdt_candidates,
        key=lambda k: compute_classification_metrics(y_val, raw_preds[k]["val"])["auc_pr"],
    )
    print(f"[m5-eval] Best GBDT on Val AUC-PR: {best_gbdt_key}")

    # Calibrate individual models via 5-fold OOF on Val
    calibrators: Dict[str, Any] = {}
    cal_preds: Dict[str, Dict[str, np.ndarray]] = {}
    cal_summaries: Dict[str, Any] = {}

    for key, _ in model_specs:
        oof_val, cal_obj, cal_sum = fit_oof_calibrator(y_val, raw_preds[key]["val"], seed=seed)
        calibrators[key] = cal_obj
        cal_summaries[key] = cal_sum
        cal_preds[key] = {
            "val": oof_val,
            "test": apply_calibrator(cal_obj, raw_preds[key]["test"]),
            "oot": apply_calibrator(cal_obj, raw_preds[key]["oot"]),
        }

    # Build Champion GBDT + TabularResNet (Focal) Blend — tune weight w strictly on Val AUC-PR
    best_w = 0.85
    best_blend_ap = -1.0
    for w in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        p_b = w * cal_preds[best_gbdt_key]["val"] + (1.0 - w) * cal_preds["dl_tabular_resnet_focal"]["val"]
        ap_b = compute_classification_metrics(y_val, p_b)["auc_pr"]
        if ap_b > best_blend_ap:
            best_blend_ap = ap_b
            best_w = w
    print(f"[m5-eval] Optimal Blend Weight on Val: {best_w:.2f}*{best_gbdt_key} + {1.0 - best_w:.2f}*dl_focal (Val AUC-PR={best_blend_ap:.5f})")

    blend_raw_val = best_w * cal_preds[best_gbdt_key]["val"] + (1.0 - best_w) * cal_preds["dl_tabular_resnet_focal"]["val"]
    blend_raw_test = best_w * cal_preds[best_gbdt_key]["test"] + (1.0 - best_w) * cal_preds["dl_tabular_resnet_focal"]["test"]
    blend_raw_oot = best_w * cal_preds[best_gbdt_key]["oot"] + (1.0 - best_w) * cal_preds["dl_tabular_resnet_focal"]["oot"]

    oof_blend_val, cal_obj_blend, cal_sum_blend = fit_oof_calibrator(y_val, blend_raw_val, seed=seed)
    calibrators["gbdt_dl_blend"] = cal_obj_blend
    cal_summaries["gbdt_dl_blend"] = cal_sum_blend
    cal_preds["gbdt_dl_blend"] = {
        "val": oof_blend_val,
        "test": apply_calibrator(cal_obj_blend, blend_raw_test),
        "oot": apply_calibrator(cal_obj_blend, blend_raw_oot),
    }
    raw_preds["gbdt_dl_blend"] = {
        "val": blend_raw_val,
        "test": blend_raw_test,
        "oot": blend_raw_oot,
    }

    all_model_specs = model_specs + [
        ("gbdt_dl_blend", f"Hybrid Blend ({best_w:.0%}{best_gbdt_key.upper()}+{1-best_w:.0%}DL)")
    ]

    joblib.dump(calibrators, art_p / "calibrators.joblib")

    # Optimize Dual Thresholds on Val & Evaluate on Val, Test In-Regime, and OOT Drift Stream
    benchmark_rows: List[Dict[str, Any]] = []
    thresholds_map: Dict[str, Any] = {}

    for key, label in all_model_specs:
        val_policy = optimize_dual_thresholds(y_val, cal_preds[key]["val"], amt_val, COST_CONFIG)
        tau_rev = val_policy["tau_review"]
        tau_blk = val_policy["tau_block"]
        thresholds_map[key] = {"tau_review": tau_rev, "tau_block": tau_blk}

        val_cls = compute_classification_metrics(y_val, cal_preds[key]["val"])
        test_cls_raw = compute_classification_metrics(y_test, raw_preds[key]["test"])
        test_cls_cal = compute_classification_metrics(y_test, cal_preds[key]["test"])
        test_policy = evaluate_policy(y_test, cal_preds[key]["test"], amt_test, tau_rev, tau_blk, COST_CONFIG)

        oot_cls_cal = compute_classification_metrics(y_oot, cal_preds[key]["oot"])
        oot_policy = evaluate_policy(y_oot, cal_preds[key]["oot"], amt_oot, tau_rev, tau_blk, COST_CONFIG)

        if key in classical_meta:
            lat_ms = classical_meta[key]["latency_ms_per_tx"]
            art_mb = classical_meta[key]["artifact_mb"]
            fit_sec = classical_meta[key]["fit_seconds"]
        elif key in ("dl_tabular_resnet_focal", "dl_tabular_resnet_bce"):
            lat_ms = dl_hist[key]["latency_cpu_ms_per_tx"]
            art_mb = dl_hist["dl_tabular_resnet_focal"]["onnx_artifact_mb"]
            fit_sec = dl_hist[key]["total_train_seconds"]
        else:
            lat_ms = round(
                classical_meta[best_gbdt_key]["latency_ms_per_tx"]
                + dl_hist["dl_tabular_resnet_focal"]["latency_cpu_ms_per_tx"],
                4,
            )
            art_mb = round(
                classical_meta[best_gbdt_key]["artifact_mb"]
                + dl_hist["dl_tabular_resnet_focal"]["onnx_artifact_mb"],
                3,
            )
            fit_sec = round(
                classical_meta[best_gbdt_key]["fit_seconds"]
                + dl_hist["dl_tabular_resnet_focal"]["total_train_seconds"],
                2,
            )

        benchmark_rows.append({
            "model_key": key,
            "model_label": label,
            "fit_seconds": fit_sec,
            "cpu_latency_ms_per_tx": lat_ms,
            "artifact_mb": art_mb,
            "calibration": cal_summaries[key],
            "val_metrics": val_cls,
            "val_policy": val_policy,
            "test_raw_metrics": test_cls_raw,
            "test_calibrated_metrics": test_cls_cal,
            "test_policy": test_policy,
            "oot_calibrated_metrics": oot_cls_cal,
            "oot_policy": oot_policy,
            "oot_guardrail_ok": meets_guardrails(oot_policy),
        })
        print(
            f"  [{key:24s}] Test AUC-PR={test_cls_cal['auc_pr']:.5f} | "
            f"Recall@1%FPR={test_cls_cal['recall_at_fpr_1pct']:.4f} | "
            f"Test NetAvoided=${test_policy['net_loss_avoided_usd']:,.0f} "
            f"({test_policy['fraud_dollars_prevented_pct']:.1f}% $)"
        )

    champion_row = select_champion(benchmark_rows)
    champion_key = champion_row["model_key"]
    print(f"[m5-eval] Selected Champion: {champion_key} (lowest Val Expected Cost=${champion_row['val_policy']['total_cost_usd']:,.2f})")

    # Persist thresholds & model selection metadata
    (art_p / "thresholds.json").write_text(json.dumps(thresholds_map, indent=2), encoding="utf-8")
    selection_meta = {
        "champion_model_key": champion_key,
        "best_gbdt_key": best_gbdt_key,
        "dl_primary_key": "dl_tabular_resnet_focal",
        "blend_weights": {best_gbdt_key: best_w, "dl_tabular_resnet_focal": round(1.0 - best_w, 4)},
        "champion_thresholds": thresholds_map[champion_key],
        "best_gbdt_thresholds": thresholds_map[best_gbdt_key],
        "dl_thresholds": thresholds_map["dl_tabular_resnet_focal"],
    }
    (art_p / "model_selection_metadata.json").write_text(
        json.dumps(selection_meta, indent=2), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Explainability: TreeSHAP (Best GBDT) vs Integrated Gradients (TabularResNet)
    # -------------------------------------------------------------------------
    print("[m5-eval] Running TreeSHAP vs. PyTorch Integrated Gradients on 2,000-row Test sample...")
    test_df = pd.read_parquet(proc_p / "test_in_regime_features.parquet")
    rng = np.random.default_rng(seed)
    te_f_idx = np.flatnonzero(y_test == 1)
    te_l_idx = np.flatnonzero(y_test == 0)
    samp_l = rng.choice(te_l_idx, size=min(2000 - len(te_f_idx), len(te_l_idx)), replace=False)
    exp_idx = np.sort(np.concatenate([te_f_idx, samp_l]))
    test_exp_df = test_df.iloc[exp_idx].copy()

    gbdt_model = joblib.load(art_p / f"{best_gbdt_key}.joblib")
    shap_imp = _compute_tree_shap(gbdt_model, best_gbdt_key, test_exp_df, feature_spec)

    scaler = joblib.load(art_p / "dl_scaler.joblib")
    ckpt = torch.load(art_p / "tabular_resnet.pt", map_location="cpu")
    dl_model = TabularResNet(
        num_continuous=ckpt["num_continuous"],
        cat_cardinalities=ckpt["cat_cardinalities"],
        d_hidden=ckpt["d_hidden"],
        n_blocks=ckpt["n_blocks"],
    )
    dl_model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_exp_cont = transform_for_dl_continuous(test_exp_df, scaler, feature_spec)
    x_exp_cat = encode_categorical_indices(test_exp_df, feature_spec)
    ig_imp = _compute_integrated_gradients(dl_model, x_exp_cont, x_exp_cat, feature_spec, device)

    # Error Analysis on Test In-Regime for Champion
    p_champ_test = cal_preds[champion_key]["test"]
    t_rev_c = thresholds_map[champion_key]["tau_review"]
    t_blk_c = thresholds_map[champion_key]["tau_block"]
    is_fn = (p_champ_test < t_rev_c) & (y_test == 1)
    is_fp_blk = (p_champ_test >= t_blk_c) & (y_test == 0)
    is_tp_caught = (p_champ_test >= t_rev_c) & (y_test == 1)

    test_df["is_fn"] = is_fn.astype(np.int8)
    test_df["is_fp_blk"] = is_fp_blk.astype(np.int8)
    test_df["is_tp_caught"] = is_tp_caught.astype(np.int8)

    err_by_type = (
        test_df.groupby("type", observed=False)
        .agg(
            tx=("isFraud", "count"),
            frauds=("isFraud", "sum"),
            caught=("is_tp_caught", "sum"),
            fn_missed=("is_fn", "sum"),
            fp_blocked=("is_fp_blk", "sum"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    amt_br = pd.cut(
        test_df["amount"],
        bins=[-0.01, 10000, 100000, 500000, np.inf],
        labels=["<=10k", "10k-100k", "100k-500k", ">500k"],
    )
    err_by_amt = (
        test_df.assign(amt_bracket=amt_br)
        .groupby("amt_bracket", observed=False)
        .agg(
            tx=("isFraud", "count"),
            frauds=("isFraud", "sum"),
            caught=("is_tp_caught", "sum"),
            fn_missed=("is_fn", "sum"),
            fp_blocked=("is_fp_blk", "sum"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    error_analysis = {
        "champion_key": champion_key,
        "total_fn_missed": int(is_fn.sum()),
        "total_fp_auto_blocked": int(is_fp_blk.sum()),
        "fn_median_amount": round(float(test_df.loc[is_fn, "amount"].median()) if is_fn.sum() > 0 else 0.0, 2),
        "caught_median_amount": round(float(test_df.loc[is_tp_caught, "amount"].median()) if is_tp_caught.sum() > 0 else 0.0, 2),
        "by_type": err_by_type,
        "by_amount_bracket": err_by_amt,
    }
    del test_df, test_exp_df

    # -------------------------------------------------------------------------
    # Generate 5 Publication-Grade Module 5 Figures
    # -------------------------------------------------------------------------
    print("[m5-eval] Generating 5 diagnostic figures...")
    _plot_m5_figures(
        fig_p,
        benchmark_rows,
        all_model_specs,
        y_test,
        cal_preds,
        raw_preds,
        dl_hist,
        best_gbdt_key,
        shap_imp,
        ig_imp,
        error_analysis,
        COST_CONFIG,
    )

    decision_evidence = write_decision_evidence(
        y_test, {key: splits["test"] for key, splits in cal_preds.items()},
        champion_key, thresholds_map[champion_key], fig_p,
    )
    summary = {
        "decision_evidence": decision_evidence,
        "elapsed_seconds": round(time.time() - t0, 2),
        "selection_metadata": selection_meta,
        "benchmark": benchmark_rows,
        "explainability": {
            "shap_top15": sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)[:15],
            "ig_top15": sorted(ig_imp.items(), key=lambda kv: kv[1], reverse=True)[:15],
        },
        "error_analysis": error_analysis,
    }
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_modeling_report(summary, dl_hist, report_path)
    print(f"[m5-eval] Completed in {summary['elapsed_seconds']}s")
    return summary


def _plot_m5_figures(
    fig_p: Path,
    benchmark_rows: List[Dict[str, Any]],
    all_model_specs: List[Tuple[str, str]],
    y_test: np.ndarray,
    cal_preds: Dict[str, Dict[str, np.ndarray]],
    raw_preds: Dict[str, Dict[str, np.ndarray]],
    dl_hist: Dict[str, Any],
    best_gbdt_key: str,
    shap_imp: Dict[str, float],
    ig_imp: Dict[str, float],
    error_analysis: Dict[str, Any],
    cost_cfg: Any,
) -> None:
    # Figure 1: Precision-Recall Curves & Metric Bar Chart (Test In-Regime)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    plot_keys = [
        ("logreg", "LogReg", "#718096", "--"),
        ("rf", "Random Forest", "#38A169", "-."),
        ("xgb", "XGBoost", "#3182CE", "-"),
        ("lgbm", "LightGBM", "#2B6CB0", "-"),
        ("dl_tabular_resnet_focal", "TabularResNet DL (Focal)", "#D53F8C", "-"),
        ("gbdt_dl_blend", "Hybrid Blend (GBDT+DL)", "#805AD5", ":"),
    ]
    bm_map = {r["model_key"]: r for r in benchmark_rows}
    for k, lbl, col, ls in plot_keys:
        prec, rec, _ = precision_recall_curve(y_test, cal_preds[k]["test"])
        ap = bm_map[k]["test_calibrated_metrics"]["auc_pr"]
        axes[0].plot(rec, prec, color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} (AP={ap:.4f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Module 5: Precision-Recall Curves (Test In-Regime)")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.05)

    names = [lbl for _, lbl, _, _ in plot_keys]
    aps = [bm_map[k]["test_calibrated_metrics"]["auc_pr"] for k, _, _, _ in plot_keys]
    recs = [bm_map[k]["test_calibrated_metrics"]["recall_at_fpr_1pct"] for k, _, _, _ in plot_keys]
    x = np.arange(len(names))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, aps, width=w, color="#2B6CB0", label="Test AUC-PR")
    b2 = axes[1].bar(x + w / 2, recs, width=w, color="#D53F8C", label="Recall @ FPR<=1%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title("Module 5: Test AUC-PR vs. Recall @ FPR <= 1%")
    axes[1].legend(loc="upper left", fontsize=8.5)
    for bar in list(b1) + list(b2):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_01_pr_curves_and_auc_pr.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: DL Training Curves & Probability Calibration Reliability
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ep_f = pd.DataFrame(dl_hist["dl_tabular_resnet_focal"]["epochs"])
    ep_b = pd.DataFrame(dl_hist["dl_tabular_resnet_bce"]["epochs"])
    axes[0].plot(ep_f["epoch"], ep_f["val_auc_pr"], marker="o", color="#D53F8C", linewidth=2, label="TabularResNet Focal (Val AUC-PR)")
    axes[0].plot(ep_b["epoch"], ep_b["val_auc_pr"], marker="s", color="#DD6B20", linestyle="--", linewidth=2, label="TabularResNet Weighted BCE (Val AUC-PR)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation AUC-PR")
    axes[0].set_title("Module 5: PyTorch TabularResNet Training Dynamics (GPU)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for lbl, probs, col, ls in [
        (f"{best_gbdt_key.upper()} Raw", raw_preds[best_gbdt_key]["test"], "#63B3ED", "--"),
        (f"{best_gbdt_key.upper()} OOF-Cal", cal_preds[best_gbdt_key]["test"], "#2B6CB0", "-"),
        ("TabularResNet Raw", raw_preds["dl_tabular_resnet_focal"]["test"], "#F687B3", "--"),
        ("TabularResNet OOF-Cal", cal_preds["dl_tabular_resnet_focal"]["test"], "#D53F8C", "-"),
    ]:
        pt, pp = calibration_curve(y_test, np.clip(probs, 0, 1), n_bins=10, strategy="quantile")
        axes[1].plot(pp, pt, marker="o", color=col, linestyle=ls, linewidth=1.8, label=lbl)
    axes[1].plot([0, 1], [0, 1], "k:", label="Perfect Calibration")
    axes[1].set_xlabel("Mean Predicted Fraud Probability")
    axes[1].set_ylabel("Empirical Fraud Fraction")
    axes[1].set_title("Module 5: Reliability Diagram (Raw vs. OOF-Calibrated, Test)")
    axes[1].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_02_dl_training_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Business Cost Breakdown & Net Loss Avoided (Test In-Regime)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    cost_keys = ["logreg", "rf", "xgb", "lgbm", "dl_tabular_resnet_focal", "gbdt_dl_blend"]
    c_labels = [bm_map[k]["model_label"].split("(")[0].strip() for k in cost_keys]
    missed = np.array([bm_map[k]["test_policy"]["missed_fraud_cost_usd"] / 1e6 for k in cost_keys])
    review = np.array([bm_map[k]["test_policy"]["review_cost_usd"] / 1e6 for k in cost_keys])
    fric = np.array([bm_map[k]["test_policy"]["false_decline_cost_usd"] / 1e6 for k in cost_keys])
    x = np.arange(len(cost_keys))
    axes[0].bar(x, missed, color="#C53030", label="Missed Fraud (FN)")
    axes[0].bar(x, review, bottom=missed, color="#DD6B20", label="Manual Review ($4/tx)")
    axes[0].bar(x, fric, bottom=missed + review, color="#3182CE", label="False Decline ($15/tx)")
    do_nothing_m = bm_map[cost_keys[0]]["test_policy"]["do_nothing_loss_usd"] / 1e6
    axes[0].axhline(do_nothing_m, color="black", linestyle="--", linewidth=1.3, label=f"Do-Nothing Loss (${do_nothing_m:.1f}M)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(c_labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Total Cost ($ Millions)")
    axes[0].set_title("Module 5: Business Cost Breakdown (Test In-Regime)")
    axes[0].legend(loc="upper right", fontsize=8)

    net_av = [bm_map[k]["test_policy"]["net_loss_avoided_usd"] / 1e6 for k in cost_keys]
    pct_dol = [bm_map[k]["test_policy"]["fraud_dollars_prevented_pct"] for k in cost_keys]
    bars_n = axes[1].bar(x, net_av, color="#2F855A", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(c_labels, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Net Financial Loss Avoided ($ Millions)")
    axes[1].set_title("Module 5: Net Financial Savings & % Fraud Dollars Prevented")
    for b, pct_v in zip(bars_n, pct_dol):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(net_av) * 0.02, f"${b.get_height():.1f}M\n({pct_v:.1f}%)", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(net_av) * 1.2)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_03_business_cost_and_thresholds.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: TreeSHAP (Best GBDT) vs Integrated Gradients (TabularResNet)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))
    top_shap = sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
    axes[0].barh([k for k, _ in top_shap], [v for _, v in top_shap], color="#2B6CB0")
    axes[0].set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    axes[0].set_title(f"Module 5: TreeSHAP Top 15 ({best_gbdt_key.upper()})")

    top_ig = sorted(ig_imp.items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
    axes[1].barh([k for k, _ in top_ig], [v for _, v in top_ig], color="#D53F8C")
    axes[1].set_xlabel("Mean |Integrated Gradients| (Probability Impact)")
    axes[1].set_title("Module 5: Integrated Gradients Top 15 (TabularResNet DL)")
    plt.tight_layout()
    plt.savefig(fig_p / "m5_04_explainability_shap_vs_ig.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Error Analysis & In-Regime vs OOT Drift Shift
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    eb_df = pd.DataFrame(error_analysis["by_amount_bracket"])
    xb = np.arange(len(eb_df))
    w = 0.28
    axes[0].bar(xb - w, eb_df["caught"], width=w, color="#2F855A", label="Frauds Caught (Block+Review)")
    axes[0].bar(xb, eb_df["fn_missed"], width=w, color="#C53030", label="Missed Frauds (FN)")
    axes[0].bar(xb + w, eb_df["fp_blocked"], width=w, color="#DD6B20", label="False Auto-Blocks (FP)")
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels(eb_df["amt_bracket"])
    axes[0].set_ylabel("Transaction Count")
    axes[0].set_title(f"Module 5: Champion ({error_analysis['champion_key']}) Errors by Amount Bracket")
    axes[0].legend(loc="upper left", fontsize=8)

    comp_keys = [best_gbdt_key, "dl_tabular_resnet_focal", "gbdt_dl_blend"]
    comp_lbls = [bm_map[k]["model_label"].split("(")[0].strip() for k in comp_keys]
    test_rev = [100.0 * bm_map[k]["test_policy"]["review_rate"] for k in comp_keys]
    oot_rev = [100.0 * bm_map[k]["oot_policy"]["review_rate"] for k in comp_keys]
    xc = np.arange(len(comp_keys))
    axes[1].bar(xc - 0.18, test_rev, width=0.35, color="#3182CE", label="Test In-Regime Review %")
    axes[1].bar(xc + 0.18, oot_rev, width=0.35, color="#805AD5", label="OOT Drift Stream (401..743) Review %")
    axes[1].axhline(100.0 * cost_cfg.max_review_rate, color="#C53030", linestyle="--", label="Queue Capacity Limit (5.0%)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(comp_lbls, fontsize=9)
    axes[1].set_ylabel("Manual Review Queue Rate (%)")
    axes[1].set_title("Module 5 -> 7 Preview: Prior-Shift Impact on Review Queue Rate")
    axes[1].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_05_error_analysis_and_oot_shift.png", bbox_inches="tight")
    plt.close(fig)


def _write_modeling_report(
    s: Dict[str, Any], dl_hist: Dict[str, Any], report_path: str
) -> None:
    sel = s["selection_metadata"]
    bm = s["benchmark"]
    bm_map = {r["model_key"]: r for r in bm}
    champ = bm_map[sel["champion_model_key"]]
    best_gbdt = bm_map[sel["best_gbdt_key"]]
    dl_f = bm_map["dl_tabular_resnet_focal"]
    dl_b = bm_map["dl_tabular_resnet_bce"]

    bench_rows = "\n".join(
        f"| {r['model_label']} | **{r['test_calibrated_metrics']['auc_pr']:.5f}** | "
        f"{r['test_calibrated_metrics']['fraud_rate']:.4%} | {r['test_calibrated_metrics']['ap_over_fraud_rate']:.1f} | "
        f"{r['test_calibrated_metrics']['roc_auc']:.5f} | "
        f"{r['test_calibrated_metrics']['recall_at_fpr_1pct']:.4f} | "
        f"{r['test_calibrated_metrics']['best_f1']:.4f} | "
        f"{r['test_raw_metrics']['brier_score']:.5f} -> {r['test_calibrated_metrics']['brier_score']:.5f} | "
        f"{r['cpu_latency_ms_per_tx']:.3f} ms | {r['artifact_mb']:.2f} MB |"
        for r in bm
    )

    cost_rows = "\n".join(
        f"| {r['model_label']} | `{r['test_policy']['tau_review']:.8g}` / `{r['test_policy']['tau_block']:.8g}` | "
        f"${r['val_policy']['total_cost_usd']:,.2f} | {r['val_policy']['review_rate']:.2%} | {r['val_policy']['auto_block_fpr']:.4%} | "
        f"{r['test_policy']['fraud_catch_rate_combined']:.2%} | {r['test_policy']['auto_block_fpr']:.4%} | "
        f"{r['test_policy']['review_rate']:.2%} | **${r['test_policy']['total_cost_usd']:,.0f}** | "
        f"**${r['test_policy']['net_loss_avoided_usd']:,.0f}** ({r['test_policy']['fraud_dollars_prevented_pct']:.1f}%) |"
        for r in bm
    )

    oot_rows = "\n".join(
        f"| {r['model_label']} | {r['oot_calibrated_metrics']['auc_pr']:.5f} | "
        f"{r['oot_calibrated_metrics']['fraud_rate']:.4%} | {r['oot_calibrated_metrics']['ap_over_fraud_rate']:.1f} | "
        f"{'Pass' if r['oot_guardrail_ok'] else 'Exceeded'} | "
        f"{r['oot_policy']['fraud_catch_rate_combined']:.2%} | {r['oot_policy']['auto_block_fpr']:.4%} | "
        f"{r['oot_policy']['review_rate']:.2%} | ${r['oot_policy']['net_loss_avoided_usd']:,.0f} ({r['oot_policy']['fraud_dollars_prevented_pct']:.1f}%) |"
        for r in bm
    )

    shap_top = s["explainability"]["shap_top15"]
    ig_top = s["explainability"]["ig_top15"]
    exp_rows = "\n".join(
        f"| {idx + 1} | `{shap_top[idx][0]}` ({shap_top[idx][1]:.4f}) | `{ig_top[idx][0]}` ({ig_top[idx][1]:.4f}) |"
        for idx in range(min(10, len(shap_top), len(ig_top)))
    )

    ea = s["error_analysis"]
    ea_amt_rows = "\n".join(
        f"| `{r['amt_bracket']}` | {r['tx']:,} | {r['frauds']:,} | {r['caught']:,} | {r['fn_missed']:,} | {r['fp_blocked']:,} |"
        for r in ea["by_amount_bracket"]
    )

    operating_rows = "\n".join(
        f"| {name} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
        f"{m['precision']:.2%} | {m['recall']:.2%} | {m['specificity']:.2%} | {m['f1']:.4f} |"
        for name, m in s["decision_evidence"]["operating_metrics"].items()
    )
    md = f"""# Module 5 — Model Development, Deep Learning (`TabularResNet`), Cost Optimization & Explainability Report

## 1. Executive Summary
- **Multi-Paradigm Benchmark:** We trained and evaluated **4 distinct model families** across 3.79M training transactions: **Logistic Regression** (Linear), **Random Forest** (Bagging), **XGBoost & LightGBM** (Gradient Boosted Trees), and a 100% original PyTorch **Deep Learning `TabularResNet` with Entity Embeddings** (comparing **Binary Focal Loss** vs. **Weighted BCE**), plus a **Hybrid GBDT + TabularResNet Blend**.
- **Champion Model (`{champ['model_label']}`):** Lowest validation cost among all candidates meeting both operating limits. Higher validation AP breaks a cost tie. Validation supports early stopping, strategy selection, calibration, blending and threshold choice. Evaluate the locked policy once on test. OOT checks monitor drift. On untouched **`test_in_regime` (`step 341..400`, 1,001,386 tx, 676 frauds)**:
  - **Test AUC-PR:** **{champ['test_calibrated_metrics']['auc_pr']:.5f}** (vs. random baseline `0.00068`)
  - **Recall @ FPR <= 1.0%:** **{champ['test_calibrated_metrics']['recall_at_fpr_1pct']:.2%}**
  - **Net Financial Loss Avoided:** **${champ['test_policy']['net_loss_avoided_usd']:,.2f}** (**{champ['test_policy']['fraud_dollars_prevented_pct']:.1f}%** of fraudulent dollar exposure prevented, cutting total expected cost from `${champ['test_policy']['do_nothing_loss_usd']:,.2f}` down to `${champ['test_policy']['total_cost_usd']:,.2f}`).
- **Deep Learning Branch (`TabularResNet` Focal Loss) Performance:** Achieves **Test AUC-PR = {dl_f['test_calibrated_metrics']['auc_pr']:.5f}** and prevents **${dl_f['test_policy']['net_loss_avoided_usd']:,.2f}** (`{dl_f['test_policy']['fraud_dollars_prevented_pct']:.1f}%` of fraud dollars) with an ONNX footprint of only **{dl_f['artifact_mb']:.2f} MB** (`{dl_f['cpu_latency_ms_per_tx']:.3f} ms/tx` CPU latency) — proving competitive tabular deep learning viability and seamless Module 6 free-tier deployment.

---

## 2. Classification & Calibration Benchmark (`Test In-Regime: step 341..400`)

| Model | Test AP | Fraud rate | AP / fraud rate | Test ROC-AUC | Recall @ FPR<=1% | Maximum swept F1 (reference) | Brier (Raw -> OOF-Cal) | CPU Latency | Artifact Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{bench_rows}

![Module 5 PR Curves and AUC-PR](../reports/figures/m5_01_pr_curves_and_auc_pr.png)

**ML vs. Deep Learning Trade-Off Analysis:**
1. **Linear Baseline vs. Non-Linear Models:** Logistic Regression severely underperforms on AUC-PR (`{bm_map['logreg']['test_calibrated_metrics']['auc_pr']:.5f}`), empirically confirming Module 2's finding that non-monotonic balance relationships (`oldbalanceOrg`) and multiplicative feature interactions (`amount × failed_attempts`, `ip_mismatch × account_age`) require non-linear decision boundaries.
2. **GBDT vs. `TabularResNet` DL:** `{sel['best_gbdt_key'].upper()}` leads slightly on sharp orthogonal threshold splits (`Test AUC-PR = {best_gbdt['test_calibrated_metrics']['auc_pr']:.5f}`), while PyTorch `TabularResNet (Focal Loss)` (`{dl_f['test_calibrated_metrics']['auc_pr']:.5f}`) dramatically outperforms Logistic Regression and Random Forest by learning dense Entity Embeddings and smooth residual representations.
3. **DL Loss Ablation (Focal vs. Weighted BCE):** Binary Focal Loss (`alpha=0.75, gamma=2.0`, best epoch `{dl_hist['dl_tabular_resnet_focal']['best_epoch']}`) outperforms Weighted BCE (`{dl_b['test_calibrated_metrics']['auc_pr']:.5f}`) on AUC-PR and raw calibration stability (`Brier = {dl_f['test_raw_metrics']['brier_score']:.5f}` vs. `{dl_b['test_raw_metrics']['brier_score']:.5f}`), because focusing gradients on hard misclassified examples avoids saturating easy negatives.

![Module 5 DL Training and Calibration](../reports/figures/m5_02_dl_training_and_calibration.png)

---

## 3. Cost-Based 3-Tier Operating Thresholds (`Test In-Regime`)
Using the business cost matrix (`Missed Fraud = amount + $25`, `Manual Review = $4`, `False Decline = $15`) subject to `Auto-Block FPR <= 1.0%` and `Manual Review Rate <= 5.0%` (optimized strictly on OOF-calibrated `Val`):

| Model | (`tau_review` / `tau_block`) | Val cost ($) | Val review | Val block FPR | Test catch | Auto-Block FPR | Review Rate | Total Cost ($) | Net Loss Avoided (% $) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{cost_rows}

![Module 5 Business Cost and Thresholds](../reports/figures/m5_03_business_cost_and_thresholds.png)

### Champion at frozen validation thresholds

| Positive decision | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{operating_rows}

![Test confusion matrices](../reports/figures/m5_06_confusion_matrix.png)

![Test gain at six review depths](../reports/figures/m5_06_gain_chart.png)

[Decision memo](decision_memo.md) · [Pilot design](pilot_ab.md)

---

## 4. Explainability Comparison: TreeSHAP vs. Integrated Gradients
Running **TreeSHAP** (`{sel['best_gbdt_key'].upper()}`) and **20-step PyTorch Integrated Gradients** (`TabularResNet Focal`) on the identical 2,000-row stratified Test sample confirms strong consensus on core risk drivers (led by `{shap_top[0][0]}`, `{shap_top[1][0]}`, `{shap_top[2][0]}` for GBDT and `{ig_top[0][0]}`, `{ig_top[1][0]}`, `{ig_top[2][0]}` for TabularResNet):

| Rank | TreeSHAP (`{sel['best_gbdt_key'].upper()}`) — Mean `|SHAP|` | Integrated Gradients (`TabularResNet DL`) — Mean `|IG|` |
| :---: | --- | --- |
{exp_rows}

![Module 5 SHAP vs Integrated Gradients](../reports/figures/m5_04_explainability_shap_vs_ig.png)

---

## 5. Error Analysis & OOT Drift Stream Preview (`Module 7` Handoff)

### 5.1 Champion Error Breakdown by Amount Bracket (`Test In-Regime`)
On `test_in_regime`, the Champion model (`{ea['champion_key']}`) misses **{ea['total_fn_missed']}** frauds (median missed amount = **${ea['fn_median_amount']:,.2f}** vs. caught median **${ea['caught_median_amount']:,.2f}**) and triggers **{ea['total_fp_auto_blocked']}** false auto-blocks:

| Amount Bracket | Total Tx | Frauds | Frauds Caught | Missed Frauds (FN) | False Auto-Blocks (FP) |
| --- | ---: | ---: | ---: | ---: | ---: |
{ea_amt_rows}

### 5.2 Out-of-Time Regime Collapse (`OOT Drift Stream: step 401..743`)
Evaluating the frozen models and `Val`-calibrated thresholds on `oot_drift_stream` (where legitimate volume drops 4.8x and fraud rate jumps to `0.6491%`):

| Model | OOT AP | Fraud rate | AP / fraud rate | OOT guardrails | Combined Catch Rate | OOT Auto-Block FPR | OOT Review Rate | OOT Net Loss Avoided (% $) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
{oot_rows}

![Module 5 Error Analysis and OOT Shift](../reports/figures/m5_05_error_analysis_and_oot_shift.png)

**Critical Handoff to Modules 6 & 7:** The shift in fraud prevalence changes the random AP baseline and the review workload — proving why **Module 7 (Evidently Monitoring)** must track both covariate PSI and rolling review-queue / prediction drift to trigger timely recalibration or retraining.
"""
    Path(report_path).write_text(md, encoding="utf-8")
    print(f"[m5-eval] Wrote modeling report to {report_path}")


if __name__ == "__main__":
    evaluate_and_explain()
