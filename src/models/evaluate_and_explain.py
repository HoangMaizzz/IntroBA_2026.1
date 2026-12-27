"""Calibrate every model, build the blend, set thresholds by cost and choose the model to deploy.

Validation is used for calibration, the blend weight, thresholds and the final choice. Test and
out-of-time data are only measured. Early stopping and imbalance settings were chosen earlier, on the
last 40 hours of train. The written report is docs/modeling_report.md.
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
import shap
import torch
from sklearn.metrics import precision_recall_curve

from src.config import (
    ARTIFACTS_DIR,
    COST_CONFIG,
    DATA_VERSION,
    DL_HISTORY_PATH,
    EDA_FIGURES_DIR,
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

# The API can score these three. LightGBM is benchmarked but its library is not part of the deployment.
SERVABLE = ("xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend")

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

    feature_spec = json.loads((art_p / "feature_spec.json").read_text(encoding="utf-8"))
    classical_meta = json.loads((art_p / "classical_training_meta.json").read_text(encoding="utf-8"))
    dl_hist = json.loads(Path(dl_history_path).read_text(encoding="utf-8"))

    tgt = np.load(pred_p / "targets_and_amounts.npz")
    y_val, amt_val = tgt["y_val"], tgt["amt_val"]
    y_test, amt_test = tgt["y_test"], tgt["amt_test"]
    y_oot, amt_oot = tgt["y_oot"], tgt["amt_oot"]

    model_specs = [
        ("logreg", "Logistic Regression"),
        ("dt_shallow", "Decision Tree (depth 4)"),
        ("rf", "Random Forest"),
        ("xgb", "XGBoost"),
        ("lgbm", "LightGBM"),
        ("dl_tabular_resnet_focal", "TabularResNet, focal loss"),
        ("dl_tabular_resnet_bce", "TabularResNet, weighted BCE"),
    ]

    raw_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for key, _ in model_specs:
        npz = np.load(pred_p / f"{key}.npz")
        raw_preds[key] = {"val": npz["val"], "test": npz["test"], "oot": npz["oot"]}

    best_gbdt_key = "xgb"  # used in the blend. blend_candidates.py tests the alternatives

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

    # Blend weight of XGBoost: highest validation AP on a coarse grid
    def blend_ap(w: float) -> float:
        p = w * cal_preds[best_gbdt_key]["val"] + (1.0 - w) * cal_preds["dl_tabular_resnet_focal"]["val"]
        return compute_classification_metrics(y_val, p)["auc_pr"]

    weight_search = {w: blend_ap(w) for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    best_w = max(weight_search, key=weight_search.get)
    print(f"[m5-eval] Blend: {best_w:.0%} XGBoost + {1 - best_w:.0%} network (val AP={weight_search[best_w]:.5f})")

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
        ("gbdt_dl_blend", f"Blend ({best_w:.0%} XGBoost + {1 - best_w:.0%} TabularResNet)")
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

    champion_row = select_champion([row for row in benchmark_rows if row["model_key"] in SERVABLE])
    champion_key = champion_row["model_key"]
    print(f"[m5-eval] Selected Champion: {champion_key} (lowest Val Expected Cost=${champion_row['val_policy']['total_cost_usd']:,.2f})")

    # Final calibrator on every split, so serving_replay can check that the API gives the same scores
    np.savez_compressed(pred_p / "champion_calibrated.npz", **{
        split: apply_calibrator(calibrators[champion_key], raw_preds[champion_key][split])
        for split in ("val", "test", "oot")
    })

    # Persist thresholds & model selection metadata
    (art_p / "thresholds.json").write_text(json.dumps(thresholds_map, indent=2), encoding="utf-8")
    selection_meta = {
        "data_version": DATA_VERSION,
        "champion_model_key": champion_key,
        "champion_label": champion_row["model_label"],
        "blend_weight_search_val_ap": {str(w): ap for w, ap in weight_search.items()},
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
    # Figures
    # -------------------------------------------------------------------------
    print("[m5-eval] Drawing figures...")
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
        "data_version": selection_meta["data_version"],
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
        ("logreg", "Logistic Regression", "#718096", "--"),
        ("rf", "Random Forest", "#38A169", "-."),
        ("xgb", "XGBoost", "#3182CE", "-"),
        ("lgbm", "LightGBM", "#DD6B20", "-"),
        ("dl_tabular_resnet_focal", "TabularResNet", "#D53F8C", "-"),
        ("gbdt_dl_blend", "Blend", "#805AD5", ":"),
    ]
    bm_map = {r["model_key"]: r for r in benchmark_rows}
    for k, lbl, col, ls in plot_keys:
        prec, rec, _ = precision_recall_curve(y_test, cal_preds[k]["test"])
        ap = bm_map[k]["test_calibrated_metrics"]["auc_pr"]
        axes[0].plot(rec, prec, color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} (AP={ap:.4f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-recall curves, test")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.05)

    names = [lbl for _, lbl, _, _ in plot_keys]
    aps = [bm_map[k]["test_calibrated_metrics"]["auc_pr"] for k, _, _, _ in plot_keys]
    recs = [bm_map[k]["test_calibrated_metrics"]["recall_at_fpr_1pct"] for k, _, _, _ in plot_keys]
    x = np.arange(len(names))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, aps, width=w, color="#2B6CB0", label="Average precision")
    b2 = axes[1].bar(x + w / 2, recs, width=w, color="#D53F8C", label="Recall at 1% false positives")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 1.25)
    axes[1].set_title("Average precision and recall, test")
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
    axes[0].plot(ep_f["epoch"], ep_f["tuning_auc_pr"], marker="o", color="#D53F8C", linewidth=2, label="Focal loss")
    axes[0].plot(ep_b["epoch"], ep_b["tuning_auc_pr"], marker="s", color="#DD6B20", linestyle="--", linewidth=2, label="Weighted cross-entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Average precision, tuning window")
    axes[0].set_title("Network training")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Fraud is rare, so nine tenths of the scores sit near zero. Logarithmic bins and axes keep them visible.
    edges = np.logspace(-5, 0, 11)
    for lbl, probs, col, ls in [
        ("Blend, before calibration", raw_preds["gbdt_dl_blend"]["test"], "#A0AEC0", "--"),
        ("Blend, calibrated", cal_preds["gbdt_dl_blend"]["test"], "#2B6CB0", "-"),
    ]:
        bins = np.digitize(probs, edges)
        points = [(probs[bins == b].mean(), y_test[bins == b].mean()) for b in np.unique(bins)
                  if y_test[bins == b].sum() >= 3]
        axes[1].plot(*zip(*points), marker="o", color=col, linestyle=ls, linewidth=1.8, label=lbl)
    axes[1].plot([1e-5, 1], [1e-5, 1], "k:", label="Perfect calibration")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Mean predicted probability (log scale)")
    axes[1].set_ylabel("Observed fraud share (log scale)")
    axes[1].set_title("Calibration, test (bins with 3 or more frauds)")
    axes[1].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_02_dl_training_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Business cost by model and by period
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    cost_keys = ["logreg", "rf", "xgb", "lgbm", "dl_tabular_resnet_focal", "gbdt_dl_blend"]
    c_labels = [bm_map[k]["model_label"].split("(")[0].strip() for k in cost_keys]
    missed = np.array([bm_map[k]["test_policy"]["missed_fraud_cost_usd"] / 1e6 for k in cost_keys])
    review = np.array([bm_map[k]["test_policy"]["review_cost_usd"] / 1e6 for k in cost_keys])
    fric = np.array([bm_map[k]["test_policy"]["false_decline_cost_usd"] / 1e6 for k in cost_keys])
    x = np.arange(len(cost_keys))
    axes[0].bar(x, missed, color="#C53030", label="Missed fraud")
    axes[0].bar(x, review, bottom=missed, color="#DD6B20", label="Reviews (USD 4 each)")
    axes[0].bar(x, fric, bottom=missed + review, color="#3182CE", label="False declines (USD 15 each)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(c_labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Cost, USD million")
    axes[0].set_title("Business cost by model, test")
    axes[0].legend(loc="upper right", fontsize=8)

    for offset, (policy, lbl, col, mark) in zip((0.18, 0, -0.18), [
        ("val_policy", "Validation (used to choose)", "#718096", "s"),
        ("test_policy", "Test", "#2B6CB0", "o"),
        ("oot_policy", "Out-of-time", "#805AD5", "^"),
    ]):
        costs = [bm_map[k][policy]["total_cost_usd"] for k in cost_keys]
        axes[1].scatter(costs, x[::-1] + offset, color=col, marker=mark, s=55, label=lbl, zorder=3)
    axes[1].set_xscale("log")
    axes[1].set_yticks(x[::-1])
    axes[1].set_yticklabels(c_labels, fontsize=8.5)
    axes[1].set_xlabel("Total cost, USD (log scale)")
    axes[1].set_title("Total cost by period")
    axes[1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_03_business_cost_and_thresholds.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: TreeSHAP (Best GBDT) vs Integrated Gradients (TabularResNet)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))
    top_shap = sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
    axes[0].barh([k for k, _ in top_shap], [v for _, v in top_shap], color="#2B6CB0")
    axes[0].set_xlabel("Mean absolute SHAP value (log-odds)")
    axes[0].set_title("XGBoost: TreeSHAP, top 15")

    top_ig = sorted(ig_imp.items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
    axes[1].barh([k for k, _ in top_ig], [v for _, v in top_ig], color="#D53F8C")
    axes[1].set_xlabel("Mean absolute integrated gradient (probability)")
    axes[1].set_title("TabularResNet: integrated gradients, top 15")
    plt.tight_layout()
    plt.savefig(fig_p / "m5_04_explainability_shap_vs_ig.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Error Analysis & In-Regime vs OOT Drift Shift
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    eb_df = pd.DataFrame(error_analysis["by_amount_bracket"])
    xb = np.arange(len(eb_df))
    w = 0.28
    axes[0].bar(xb - w, eb_df["caught"], width=w, color="#2F855A", label="Frauds caught")
    axes[0].bar(xb, eb_df["fn_missed"], width=w, color="#C53030", label="Frauds missed")
    axes[0].bar(xb + w, eb_df["fp_blocked"], width=w, color="#DD6B20", label="Legitimate payments blocked")
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels(eb_df["amt_bracket"])
    axes[0].set_ylabel("Payments")
    axes[0].set_title("Errors of the deployed model by amount, test")
    axes[0].legend(loc="upper left", fontsize=8)

    comp_keys = [best_gbdt_key, "dl_tabular_resnet_focal", "gbdt_dl_blend"]
    comp_lbls = [bm_map[k]["model_label"].split("(")[0].strip() for k in comp_keys]
    test_rev = [100.0 * bm_map[k]["test_policy"]["review_rate"] for k in comp_keys]
    oot_rev = [100.0 * bm_map[k]["oot_policy"]["review_rate"] for k in comp_keys]
    xc = np.arange(len(comp_keys))
    axes[1].bar(xc - 0.18, test_rev, width=0.35, color="#3182CE", label="Test")
    axes[1].bar(xc + 0.18, oot_rev, width=0.35, color="#805AD5", label="Out-of-time")
    axes[1].axhline(100.0 * cost_cfg.max_review_rate, color="#C53030", linestyle="--", label="Limit (5%)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(comp_lbls, fontsize=9)
    axes[1].set_ylabel("Payments sent to review (%)")
    axes[1].set_title("Review rate, test and out-of-time")
    axes[1].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_p / "m5_05_error_analysis_and_oot_shift.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_and_explain()
