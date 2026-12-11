"""Module 7 (Part 2): PSI, KS-Test Drift Metrics & Formal Retraining Trigger Evaluator."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy import stats

MONITORED_FEATURES: List[str] = [
    "amount",
    "oldbalanceOrg",
    "ip_to_billing_distance_km",
    "account_age_days",
    "failed_payment_attempts_24h",
    "prior_tx_count_24h",
    "velocity_burst_score",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    exp = expected[np.isfinite(expected)]
    act = actual[np.isfinite(actual)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        # Fallback for discrete / zero-inflated features (e.g. failed_payment_attempts_24h)
        uniq = np.unique(np.concatenate([exp, act]))
        if len(uniq) <= 1:
            return 0.0
        exp_c = np.array([(exp == u).sum() for u in uniq], dtype=np.float64)
        act_c = np.array([(act == u).sum() for u in uniq], dtype=np.float64)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_c, _ = np.histogram(exp, bins=edges)
        act_c, _ = np.histogram(act, bins=edges)

    exp_p = np.clip(exp_c / max(1.0, exp_c.sum()), 1e-6, None)
    act_p = np.clip(act_c / max(1.0, act_c.sum()), 1e-6, None)
    return round(float(np.sum((act_p - exp_p) * np.log(act_p / exp_p))), 5)


def compute_feature_drift(
    ref_vals: np.ndarray, cur_vals: np.ndarray
) -> Dict[str, Any]:
    """Return PSI and two-sample Kolmogorov-Smirnov test for one monitored feature."""
    psi = compute_psi(ref_vals, cur_vals)
    ks_stat, ks_p = stats.ks_2samp(ref_vals, cur_vals)
    return {
        "psi": psi,
        "ks_stat": round(float(ks_stat), 4),
        "ks_pvalue": float(f"{ks_p:.3e}"),
    }


def evaluate_window_triggers(
    feature_psi: Dict[str, float],
    score_psi: float,
    review_rate: float,
    auto_block_fpr: float,
    rolling_auc_pr: float,
    baseline_auc_pr: float,
    shadow_disagreement: float,
    baseline_disagreement: float,
    prev_high_drift_flag: bool,
) -> Dict[str, Any]:
    """Evaluate formal retraining triggers across Covariate, Operational, Performance & Shadow axes."""
    feats_gt_020 = [f for f, v in feature_psi.items() if v > 0.20]
    feats_gt_010 = [f for f, v in feature_psi.items() if v > 0.10]
    high_cov_drift_now = len(feats_gt_020) >= 2

    fired_triggers: List[str] = []
    warnings: List[str] = []

    # 1. Covariate Drift Trigger: >=2 features PSI > 0.20 for >=2 consecutive windows
    if high_cov_drift_now and prev_high_drift_flag:
        fired_triggers.append(
            f"Covariate Drift (>=2 features PSI>0.20 for 2 consecutive windows: {', '.join(feats_gt_020)})"
        )
    elif high_cov_drift_now:
        warnings.append(
            f"Covariate Drift Persistence Watch (1st window with >=2 features PSI>0.20: {', '.join(feats_gt_020)})"
        )
    elif feats_gt_010:
        warnings.append(f"Moderate Covariate Shift (PSI>0.10: {', '.join(feats_gt_010)})")

    # 2. Prediction / Operational Drift Trigger
    if score_psi > 0.20:
        fired_triggers.append(f"Prediction Score Drift (XGB Score PSI={score_psi:.3f} > 0.20)")
    elif score_psi > 0.10:
        warnings.append(f"Prediction Score Watch (PSI={score_psi:.3f} > 0.10)")

    if review_rate > 0.05:
        fired_triggers.append(f"Manual Review Capacity Breach (Review Rate={review_rate:.2%} > 5.00%)")

    # 3. Rolling Performance Drop Trigger
    rel_drop = (baseline_auc_pr - rolling_auc_pr) / max(1e-6, baseline_auc_pr)
    if rel_drop > 0.05:
        fired_triggers.append(
            f"Rolling AUC-PR Degradation (AUC-PR={rolling_auc_pr:.4f}, -{rel_drop:.1%} vs baseline {baseline_auc_pr:.4f})"
        )
    if auto_block_fpr > 0.01:
        fired_triggers.append(f"Auto-Block FPR Breach (FPR={auto_block_fpr:.2%} > 1.00%)")

    # 4. Champion-vs-DL Shadow Disagreement Trigger
    if baseline_disagreement > 0 and shadow_disagreement > 2.0 * baseline_disagreement:
        warnings.append(
            f"Champion-vs-DL Shadow Disagreement Elevated ({shadow_disagreement:.4f} > 2x baseline {baseline_disagreement:.4f})"
        )

    if fired_triggers:
        status = "TRIGGER_RETRAIN"
    elif warnings:
        status = "WARNING"
    else:
        status = "HEALTHY"

    return {
        "trigger_status": status,
        "high_cov_drift_flag": high_cov_drift_now,
        "features_above_retrain_psi": len(feats_gt_020),
        "features_above_warning_psi": len(feats_gt_010),
        "fired_triggers": fired_triggers,
        "warnings": warnings,
    }
