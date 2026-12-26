"""Module 5 (Deep Learning Branch): Train PyTorch TabularResNet (Focal Loss & Weighted BCE) & Export ONNX."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    ARTIFACTS_DIR,
    DATA_VERSION,
    DL_HISTORY_PATH,
    PREDS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TUNE_MIN_STEP,
)
from src.features.build_features import encode_categorical_indices, transform_for_dl_continuous
from src.models.metrics_and_cost import compute_classification_metrics
from src.models.tabular_resnet import BinaryFocalLoss, TabularResNet


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _predict_probs(
    model: TabularResNet,
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> np.ndarray:
    model.eval()
    n = len(x_cont)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xc = torch.from_numpy(x_cont[start:end]).to(device, non_blocking=True)
        xk = torch.from_numpy(x_cat[start:end]).to(device, non_blocking=True)
        logits = model(xc, xk)
        out[start:end] = torch.sigmoid(logits).cpu().numpy()
    return out


def _measure_dl_latency_ms(
    model: TabularResNet,
    x_cont_sample: np.ndarray,
    x_cat_sample: np.ndarray,
    device: torch.device,
    n_repeats: int = 200,
) -> float:
    model_eval = model.to(device)
    model_eval.eval()
    xc = torch.from_numpy(x_cont_sample[:1]).to(device)
    xk = torch.from_numpy(x_cat_sample[:1]).to(device)
    with torch.no_grad():
        for _ in range(15):
            _ = torch.sigmoid(model_eval(xc, xk))
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_repeats):
            t_s = time.perf_counter()
            _ = torch.sigmoid(model_eval(xc, xk))
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t_s) * 1000.0)
    return round(float(np.median(times)), 4)


def _train_one_dl_run(
    run_name: str,
    criterion: nn.Module,
    x_tr_cont: np.ndarray,
    x_tr_cat: np.ndarray,
    y_tr: np.ndarray,
    x_va_cont: np.ndarray,
    x_va_cat: np.ndarray,
    y_va: np.ndarray,
    cat_cardinalities: List[Tuple[int, int]],
    device: torch.device,
    seed: int,
    max_epochs: int = 16,
    patience: int = 4,
    batch_size: int = 4096,
    legit_per_epoch: int = 1_000_000,
    fixed_epochs: int | None = None,
) -> Tuple[TabularResNet, Dict[str, Any]]:
    """Train one network. Each epoch sees every fraud and a new random draw of legitimate rows.

    With `fixed_epochs` the run stops there and keeps the last weights. That is how the final
    model is refitted on all of train after the tuning window has chosen the number of epochs.
    """
    _set_seed(seed)
    model = TabularResNet(
        num_continuous=x_tr_cont.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_hidden=256,
        n_blocks=3,
        dropout_first=0.2,
        dropout_second=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    # Keep training tensors directly on GPU when available (eliminates 3.79M DataLoader copy overhead)
    x_tr_cont_t = torch.from_numpy(x_tr_cont).to(device)
    x_tr_cat_t = torch.from_numpy(x_tr_cat).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    fraud_rows = torch.nonzero(y_tr_t == 1).squeeze(1)
    legit_rows = torch.nonzero(y_tr_t == 0).squeeze(1)
    n_train = len(fraud_rows) + min(legit_per_epoch, len(legit_rows))

    best_auc_pr = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history_epochs: List[Dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, (fixed_epochs or max_epochs) + 1):
        t_ep = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0
        drawn = legit_rows[torch.randperm(len(legit_rows), device=device)[:legit_per_epoch]]
        perm = torch.cat([fraud_rows, drawn])[torch.randperm(n_train, device=device)]
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xc = x_tr_cont_t[idx]
            xk = x_tr_cat_t[idx]
            yb = y_tr_t[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xc, xk)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = len(yb)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)
        val_probs = _predict_probs(model, x_va_cont, x_va_cat, device)
        val_met = compute_classification_metrics(y_va, val_probs)
        ep_sec = round(time.time() - t_ep, 2)

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "tuning_auc_pr": val_met["auc_pr"],
            "tuning_roc_auc": val_met["roc_auc"],
            "tuning_brier": val_met["brier_score"],
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "epoch_seconds": ep_sec,
        }
        history_epochs.append(ep_rec)
        print(
            f"  [{run_name}] Epoch {epoch:02d}/{max_epochs} | "
            f"loss={train_loss:.5f} | tuning_AUC_PR={val_met['auc_pr']:.5f} | "
            f"tuning_ROC={val_met['roc_auc']:.5f} ({ep_sec}s)"
        )

        if fixed_epochs or val_met["auc_pr"] > best_auc_pr + 1e-5:
            best_auc_pr = val_met["auc_pr"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{run_name}] Early stopping at epoch {epoch} (best={best_epoch}, AUC-PR={best_auc_pr:.5f})")
                break

    del x_tr_cont_t, x_tr_cat_t, y_tr_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.load_state_dict(best_state)
    model = model.to(device)
    run_info = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_tuning_auc_pr": round(float(best_auc_pr), 5),
        "total_train_seconds": round(time.time() - t_start, 2),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "epochs": history_epochs,
    }
    return model, run_info


def _refit(tuned: TabularResNet, history: Dict[str, Any], criterion: nn.Module, x_cont, x_cat, y, tune,
           cat_cardinalities, device: torch.device, seed: int) -> TabularResNet:
    """Refit on all of train for the number of epochs that was best on the tuning window."""
    del tuned
    model, info = _train_one_dl_run(
        run_name=history["run_name"] + "_refit", criterion=criterion, x_tr_cont=x_cont, x_tr_cat=x_cat, y_tr=y,
        x_va_cont=x_cont[tune], x_va_cat=x_cat[tune], y_va=y[tune], cat_cardinalities=cat_cardinalities,
        device=device, seed=seed, fixed_epochs=history["best_epoch"],
    )
    history["refit_seconds"] = info["total_train_seconds"]
    history["total_train_seconds"] = round(history["total_train_seconds"] + info["total_train_seconds"], 2)
    return model


def train_dl_models(
    processed_dir: str = PROCESSED_DATA_DIR,
    artifacts_dir: str = ARTIFACTS_DIR,
    preds_dir: str = PREDS_DIR,
    history_path: str = DL_HISTORY_PATH,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Train TabularResNet (Focal Loss & Weighted BCE), export ONNX, and save predictions."""
    t0 = time.time()
    proc_p = Path(processed_dir)
    art_p = Path(artifacts_dir)
    pred_p = Path(preds_dir)
    pred_p.mkdir(parents=True, exist_ok=True)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[m5-dl] Training PyTorch TabularResNet on device={device}")

    feature_spec = json.loads((art_p / "feature_spec.json").read_text(encoding="utf-8"))
    scaler = joblib.load(art_p / "dl_scaler.joblib")
    cat_cols: List[str] = feature_spec["categorical_cols"]
    emb_spec = feature_spec["dl_embedding_spec"]
    cat_cardinalities = [
        (emb_spec[c]["vocab_size_with_unk"], emb_spec[c]["emb_dim"]) for c in cat_cols
    ]

    print("[m5-dl] Loading & transforming 4 splits for neural network...")
    train_df = pd.read_parquet(proc_p / "train_features.parquet")
    val_df = pd.read_parquet(proc_p / "val_features.parquet")
    test_df = pd.read_parquet(proc_p / "test_in_regime_features.parquet")
    oot_df = pd.read_parquet(proc_p / "oot_drift_stream_features.parquet")

    x_tr_cont = transform_for_dl_continuous(train_df, scaler, feature_spec)
    x_tr_cat = encode_categorical_indices(train_df, feature_spec)
    y_tr = train_df["isFraud"].to_numpy(dtype=np.int8)
    tune = (train_df["step"] >= TUNE_MIN_STEP).to_numpy()  # early stopping reads this window, not validation

    x_va_cont = transform_for_dl_continuous(val_df, scaler, feature_spec)
    x_va_cat = encode_categorical_indices(val_df, feature_spec)
    y_va = val_df["isFraud"].to_numpy(dtype=np.int8)

    x_te_cont = transform_for_dl_continuous(test_df, scaler, feature_spec)
    x_te_cat = encode_categorical_indices(test_df, feature_spec)
    y_te = test_df["isFraud"].to_numpy(dtype=np.int8)

    x_oo_cont = transform_for_dl_continuous(oot_df, scaler, feature_spec)
    x_oo_cat = encode_categorical_indices(oot_df, feature_spec)
    del train_df, val_df, test_df, oot_df

    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    sqrt_pos_weight = float(np.sqrt(n_neg / max(1, n_pos)))

    # 1. Primary DL Branch: Binary Focal Loss (alpha=0.75, gamma=2.0)
    print("[m5-dl] Training Run 1: TabularResNet + BinaryFocalLoss(alpha=0.75, gamma=2.0)...")
    model_focal, hist_focal = _train_one_dl_run(
        run_name="dl_tabular_resnet_focal",
        criterion=BinaryFocalLoss(alpha=0.75, gamma=2.0),
        x_tr_cont=x_tr_cont[~tune],
        x_tr_cat=x_tr_cat[~tune],
        y_tr=y_tr[~tune],
        x_va_cont=x_tr_cont[tune],
        x_va_cat=x_tr_cat[tune],
        y_va=y_tr[tune],
        cat_cardinalities=cat_cardinalities,
        device=device,
        seed=seed,
    )
    model_focal = _refit(model_focal, hist_focal, BinaryFocalLoss(alpha=0.75, gamma=2.0), x_tr_cont, x_tr_cat, y_tr,
                         tune, cat_cardinalities, device, seed)
    p_va_f = _predict_probs(model_focal, x_va_cont, x_va_cat, device)
    p_te_f = _predict_probs(model_focal, x_te_cont, x_te_cat, device)
    p_oo_f = _predict_probs(model_focal, x_oo_cont, x_oo_cat, device)
    np.savez_compressed(
        pred_p / "dl_tabular_resnet_focal.npz", val=p_va_f, test=p_te_f, oot=p_oo_f
    )
    lat_gpu_f = _measure_dl_latency_ms(model_focal, x_te_cont, x_te_cat, device)
    lat_cpu_f = _measure_dl_latency_ms(model_focal, x_te_cont, x_te_cat, torch.device("cpu"))
    hist_focal["latency_gpu_ms_per_tx"] = lat_gpu_f
    hist_focal["latency_cpu_ms_per_tx"] = lat_cpu_f
    hist_focal["test_raw_metrics"] = compute_classification_metrics(y_te, p_te_f)

    # Save primary PyTorch checkpoint
    ckpt = {
        "model_state_dict": {k: v.cpu() for k, v in model_focal.state_dict().items()},
        "num_continuous": int(x_tr_cont.shape[1]),
        "cat_cardinalities": cat_cardinalities,
        "d_hidden": 256,
        "n_blocks": 3,
    }
    torch.save(ckpt, art_p / "tabular_resnet.pt")

    # Export primary TabularResNet to ONNX (CPU) and verify with onnx.checker
    model_cpu = model_focal.to(torch.device("cpu")).eval()
    dummy_cont = torch.from_numpy(x_te_cont[:2])
    dummy_cat = torch.from_numpy(x_te_cat[:2])
    onnx_path = art_p / "tabular_resnet.onnx"
    export_kwargs: Dict[str, Any] = {
        "input_names": ["continuous", "categorical"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "continuous": {0: "batch_size"},
            "categorical": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(
        model_cpu,
        (dummy_cont, dummy_cat),
        str(onnx_path),
        **export_kwargs,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    hist_focal["pt_artifact_mb"] = round((art_p / "tabular_resnet.pt").stat().st_size / 1e6, 3)
    hist_focal["onnx_artifact_mb"] = round(onnx_path.stat().st_size / 1e6, 3)
    print(f"[m5-dl] Verified ONNX export: {onnx_path} ({hist_focal['onnx_artifact_mb']} MB)")

    # 2. Ablation DL Branch: Weighted BCEWithLogitsLoss(sqrt(pos_weight))
    print(f"[m5-dl] Training Run 2 (Ablation): TabularResNet + BCEWithLogitsLoss(pos_weight={sqrt_pos_weight:.1f})...")
    bce_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([sqrt_pos_weight], device=device))
    model_bce, hist_bce = _train_one_dl_run(
        run_name="dl_tabular_resnet_bce",
        criterion=bce_crit,
        x_tr_cont=x_tr_cont[~tune],
        x_tr_cat=x_tr_cat[~tune],
        y_tr=y_tr[~tune],
        x_va_cont=x_tr_cont[tune],
        x_va_cat=x_tr_cat[tune],
        y_va=y_tr[tune],
        cat_cardinalities=cat_cardinalities,
        device=device,
        seed=seed + 1,
    )
    model_bce = _refit(model_bce, hist_bce, bce_crit, x_tr_cont, x_tr_cat, y_tr, tune, cat_cardinalities, device, seed + 1)
    p_va_b = _predict_probs(model_bce, x_va_cont, x_va_cat, device)
    p_te_b = _predict_probs(model_bce, x_te_cont, x_te_cat, device)
    p_oo_b = _predict_probs(model_bce, x_oo_cont, x_oo_cat, device)
    np.savez_compressed(
        pred_p / "dl_tabular_resnet_bce.npz", val=p_va_b, test=p_te_b, oot=p_oo_b
    )
    hist_bce["latency_gpu_ms_per_tx"] = _measure_dl_latency_ms(model_bce, x_te_cont, x_te_cat, device)
    hist_bce["latency_cpu_ms_per_tx"] = _measure_dl_latency_ms(model_bce, x_te_cont, x_te_cat, torch.device("cpu"))
    hist_bce["test_raw_metrics"] = compute_classification_metrics(y_te, p_te_b)

    summary = {
        "data_version": DATA_VERSION,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "dl_tabular_resnet_focal": hist_focal,
        "dl_tabular_resnet_bce": hist_bce,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(history_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[m5-dl] DL training finished in {summary['elapsed_seconds']}s")
    return summary


if __name__ == "__main__":
    train_dl_models()
