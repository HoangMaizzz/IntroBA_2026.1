"""Features watched for drift, and the population stability index that measures it."""

from __future__ import annotations

from typing import List

import numpy as np

# History columns such as device_age_hours are left out: they grow with the calendar even when nobody changes.
MONITORED_FEATURES: List[str] = [
    "amount",
    "oldbalanceOrg",
    "ip_to_billing_distance_km",
    "account_age_days",
    "failed_payment_attempts_24h",
    "prior_tx_count_24h",
    "velocity_burst_score",
    "is_new_device",
    "dev_other_customers",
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
