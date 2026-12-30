"""Module 5: Classification Metrics, OOF Probability Calibration & Cost-Based Dual Thresholding."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from src.config import BusinessCostConfig, COST_CONFIG, RANDOM_SEED


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        else:
            mask = (y_prob >= edges[i]) & (y_prob < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute imbalanced fraud detection metrics + calibration error."""
    y_prob = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    auc_pr = float(average_precision_score(y_true, y_prob))
    roc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx_1pct = np.searchsorted(fpr, 0.01, side="right") - 1
    idx_05pct = np.searchsorted(fpr, 0.005, side="right") - 1
    rec_1pct = float(tpr[max(0, idx_1pct)])
    rec_05pct = float(tpr[max(0, idx_05pct)])

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    best_f1 = float(np.max(2 * precision * recall / np.maximum(precision + recall, 1e-12)))
    return {
        "auc_pr": round(auc_pr, 5),
        "fraud_rate": float(np.mean(y_true)),
        "ap_over_fraud_rate": auc_pr / float(np.mean(y_true)),
        "roc_auc": round(roc, 5),
        "recall_at_fpr_1pct": round(rec_1pct, 5),
        "recall_at_fpr_0_5pct": round(rec_05pct, 5),
        "best_f1": round(best_f1, 5),
        "brier_score": round(brier, 6),
        "ece_10bin": round(ece, 6),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


def apply_calibrator(cal_obj: Dict[str, Any], raw_probs: np.ndarray) -> np.ndarray:
    """Apply a calibrator made by `export_calibrator` to raw probabilities."""
    method = cal_obj["method"]
    if method == "isotonic":
        out = np.interp(np.clip(raw_probs.astype(np.float64), 0.0, 1.0), cal_obj["x"], cal_obj["y"])
    elif method == "platt":
        out = 1.0 / (1.0 + np.exp(-(cal_obj["coef"] * _logit(raw_probs)[:, 0] + cal_obj["intercept"])))
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    return np.clip(out.astype(np.float64), 0.0, 1.0)


def export_calibrator(method: str, model: IsotonicRegression | LogisticRegression) -> Dict[str, Any]:
    """Keep only the fitted numbers. Training and serving use different scikit-learn versions,
    and a pickled estimator from one does not load reliably in the other."""
    if method == "isotonic":
        return {"method": method, "x": model.X_thresholds_.tolist(), "y": model.y_thresholds_.tolist()}
    return {"method": method, "coef": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}


def fit_oof_calibrator(
    y_val: np.ndarray,
    raw_val_prob: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Compare 5-fold OOF Isotonic vs. Platt calibration on Val; return best OOF probs & final fit."""
    raw_val_prob = np.clip(raw_val_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    oof_iso = np.zeros_like(raw_val_prob)
    oof_platt = np.zeros_like(raw_val_prob)

    for tr_idx, va_idx in skf.split(raw_val_prob, y_val):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_val_prob[tr_idx], y_val[tr_idx])
        oof_iso[va_idx] = iso.predict(raw_val_prob[va_idx])

        lr = LogisticRegression(C=1.0, max_iter=200)
        lr.fit(_logit(raw_val_prob[tr_idx]), y_val[tr_idx])
        oof_platt[va_idx] = lr.predict_proba(_logit(raw_val_prob[va_idx]))[:, 1]

    raw_brier = float(brier_score_loss(y_val, raw_val_prob))
    iso_brier = float(brier_score_loss(y_val, oof_iso))
    platt_brier = float(brier_score_loss(y_val, oof_platt))

    raw_ece = compute_ece(y_val, raw_val_prob)
    iso_ece = compute_ece(y_val, oof_iso)
    platt_ece = compute_ece(y_val, oof_platt)

    if iso_brier <= platt_brier:
        chosen = "isotonic"
        oof_best = oof_iso
        final_model = IsotonicRegression(out_of_bounds="clip").fit(raw_val_prob, y_val)
    else:
        chosen = "platt"
        oof_best = oof_platt
        final_model = LogisticRegression(C=1.0, max_iter=200).fit(_logit(raw_val_prob), y_val)

    cal_obj = export_calibrator(chosen, final_model)
    cal_summary = {
        "chosen_method": chosen,
        "raw_brier": round(raw_brier, 6),
        "oof_isotonic_brier": round(iso_brier, 6),
        "oof_platt_brier": round(platt_brier, 6),
        "raw_ece": round(raw_ece, 6),
        "oof_isotonic_ece": round(iso_ece, 6),
        "oof_platt_ece": round(platt_ece, 6),
    }
    return np.clip(oof_best, 0.0, 1.0), cal_obj, cal_summary


def evaluate_policy(
    y_true: np.ndarray,
    cal_prob: np.ndarray,
    amounts: np.ndarray,
    tau_review: float,
    tau_block: float,
    cost_cfg: BusinessCostConfig = COST_CONFIG,
    analyst_catch_rate: float = 1.0,
    fn_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate 3-tier decisioning policy (Auto-Approve / Manual Review / Auto-Block)."""
    is_fraud = y_true == 1
    is_legit = ~is_fraud

    auto_block = cal_prob >= tau_block
    manual_review = (cal_prob >= tau_review) & (~auto_block)
    auto_approve = ~auto_block & ~manual_review

    fn_mask = auto_approve & is_fraud
    fp_block_mask = auto_block & is_legit
    tp_block_mask = auto_block & is_fraud
    tp_review_mask = manual_review & is_fraud

    _validate_cost_assumptions(analyst_catch_rate, fn_multiplier)
    review_miss_loss = (1 - analyst_catch_rate) * float(
        (amounts[tp_review_mask] + cost_cfg.chargeback_fee_usd).sum()
    )
    missed_fraud_cost = fn_multiplier * (float((amounts[fn_mask] + cost_cfg.chargeback_fee_usd).sum())
                                         + review_miss_loss)
    review_cost = float(manual_review.sum()) * cost_cfg.manual_review_cost_usd
    friction_cost = float(fp_block_mask.sum()) * cost_cfg.false_decline_friction_cost_usd
    total_cost = missed_fraud_cost + review_cost + friction_cost

    do_nothing_loss = fn_multiplier * float((amounts[is_fraud] + cost_cfg.chargeback_fee_usd).sum())
    net_loss_avoided = do_nothing_loss - total_cost

    total_fraud_dollars = max(1.0, float(amounts[is_fraud].sum()))
    prevented_fraud_dollars = float(amounts[tp_block_mask].sum()) + analyst_catch_rate * float(amounts[tp_review_mask].sum())

    n_total = max(1, len(y_true))
    n_legit = max(1, int(is_legit.sum()))
    n_fraud = max(1, int(is_fraud.sum()))

    return {
        "tau_review": float(tau_review),
        "tau_block": float(tau_block),
        "total_cost_usd": round(total_cost, 2),
        "missed_fraud_cost_usd": round(missed_fraud_cost, 2),
        "review_cost_usd": round(review_cost, 2),
        "false_decline_cost_usd": round(friction_cost, 2),
        "do_nothing_loss_usd": round(do_nothing_loss, 2),
        "net_loss_avoided_usd": round(net_loss_avoided, 2),
        "fraud_dollars_prevented_pct": round(100.0 * prevented_fraud_dollars / total_fraud_dollars, 2),
        "auto_block_fpr": float(fp_block_mask.sum()) / n_legit,
        "review_rate": float(manual_review.sum()) / n_total,
        "auto_block_rate": round(float(auto_block.sum()) / n_total, 6),
        "fraud_catch_rate_combined": round((tp_block_mask.sum() + analyst_catch_rate * tp_review_mask.sum()) / n_fraud, 5),
        "fraud_catch_rate_auto_block": round(float(tp_block_mask.sum()) / n_fraud, 5),
        "precision_auto_block": round(float(tp_block_mask.sum()) / max(1, int(auto_block.sum())), 5),
        "auto_block_count": int(auto_block.sum()),
        "manual_review_count": int(manual_review.sum()),
        "auto_approve_count": int(auto_approve.sum()),
        "fn_count": int(fn_mask.sum()),
        "fp_block_count": int(fp_block_mask.sum()),
    }


def _validate_cost_assumptions(analyst_catch_rate, fn_multiplier):
    if not 0 <= analyst_catch_rate <= 1 or not np.isfinite(fn_multiplier) or fn_multiplier < 0:
        raise ValueError("Expected analyst_catch_rate in [0, 1] and finite fn_multiplier >= 0")


def candidate_thresholds(prob: np.ndarray, extra_thresholds: Tuple[float, ...] = ()) -> np.ndarray:
    """Thresholds worth trying: tail quantiles of the scores plus fixed round values."""
    return np.unique(np.concatenate([
        np.quantile(prob, np.linspace(0.92, 0.99995, 110)),
        np.asarray(extra_thresholds, dtype=float),
        np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 0.95, 0.99, 1.0001]),
    ]))


def optimize_dual_thresholds(
    y_val: np.ndarray,
    cal_val_prob: np.ndarray,
    amounts_val: np.ndarray,
    cost_cfg: BusinessCostConfig = COST_CONFIG,
    analyst_catch_rate: float = 1.0,
    fn_multiplier: float = 1.0,
    extra_thresholds: Tuple[float, ...] = (),
) -> Dict[str, Any]:
    """Vectorized O(N log N + M^2) search for (tau_review, tau_block) minimizing Total Cost."""
    _validate_cost_assumptions(analyst_catch_rate, fn_multiplier)
    n = len(y_val)
    order = np.argsort(-cal_val_prob, kind="mergesort")
    p_sorted = cal_val_prob[order]
    y_sorted = y_val[order]
    amt_sorted = amounts_val[order]

    is_fraud_s = (y_sorted == 1).astype(np.int64)
    is_legit_s = 1 - is_fraud_s
    fraud_loss_s = np.where(is_fraud_s == 1, amt_sorted + cost_cfg.chargeback_fee_usd, 0.0)

    # Prefix sums over descending probability
    cum_legit = np.concatenate([[0], np.cumsum(is_legit_s)])
    cum_fraud_loss = np.concatenate([[0.0], np.cumsum(fraud_loss_s)])
    total_fraud_loss = float(cum_fraud_loss[-1])
    total_legit = max(1, int(cum_legit[-1]))

    cand_probs = candidate_thresholds(cal_val_prob, extra_thresholds)
    # Count of elements >= t in descending array via searchsorted on -p_sorted
    neg_p = -p_sorted
    counts_ge = np.searchsorted(neg_p, -cand_probs, side="right")

    best_cost = float("inf")
    best_pair = (float(cand_probs[-2]), float(cand_probs[-1]))

    for j_idx, t_block in enumerate(cand_probs):
        k_block = int(counts_ge[j_idx])
        fpr_block = float(cum_legit[k_block]) / total_legit
        if fpr_block > cost_cfg.target_max_fpr:
            continue
        friction_cost = float(cum_legit[k_block]) * cost_cfg.false_decline_friction_cost_usd

        for i_idx in range(j_idx + 1):
            t_rev = cand_probs[i_idx]
            k_rev = int(counts_ge[i_idx])
            rev_count = k_rev - k_block
            if (rev_count / max(1, n)) > cost_cfg.max_review_rate:
                continue
            review_loss = cum_fraud_loss[k_rev] - cum_fraud_loss[k_block]
            missed_cost = fn_multiplier * (total_fraud_loss - float(cum_fraud_loss[k_rev])
                                           + (1 - analyst_catch_rate) * review_loss)
            rev_cost = rev_count * cost_cfg.manual_review_cost_usd
            tot_cost = missed_cost + rev_cost + friction_cost
            if tot_cost < best_cost:
                best_cost = tot_cost
                best_pair = (float(t_rev), float(t_block))

    return evaluate_policy(
        y_val,
        cal_val_prob,
        amounts_val,
        tau_review=best_pair[0],
        tau_block=best_pair[1],
        cost_cfg=cost_cfg,
        analyst_catch_rate=analyst_catch_rate,
        fn_multiplier=fn_multiplier,
    )


def paired_difference(new, old, payroll_difference: float, draws: int = 2000, seed: int = RANDOM_SEED) -> dict:
    """New minus old cost with a 95% Poisson-bootstrap interval over transactions."""
    values, counts = np.unique(np.round(new - old, 6), return_counts=True)
    rng = np.random.default_rng(seed)
    totals = np.array([rng.poisson(counts) @ values for _ in range(draws)]) + payroll_difference
    low, high = np.percentile(totals, [2.5, 97.5])
    return {"difference_usd": float((new - old).sum() + payroll_difference), "low": float(low), "high": float(high)}
