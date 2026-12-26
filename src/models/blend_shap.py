"""Shapley attribution for the deployed XGBoost + TabularResNet blend.

TreeSHAP can only read the XGBoost branch, which carries part of the deployed score. This module
estimates Shapley values for the blended score itself, so both branches are explained together.

- Players are signal groups (balance, amount, device, ...), not single columns. Engineered columns
  that describe one signal always move together, which avoids impossible inputs such as
  `tx_hour_of_day = 3` with `is_night_tx = 0`.
- A missing group takes its values from reference transactions, so a contribution reads
  "compared with ordinary legitimate transactions".
- Values are on the log-odds scale of the blend before its final monotone calibrator.
- Contributions add up exactly to score(transaction) - mean score(reference).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

# Signal group of every model feature. The analyst console reuses this mapping.
FEATURE_GROUP: Dict[str, str] = {
    "type": "type", "is_high_risk_type": "type",
    "oldbalanceOrg": "balance", "is_zero_oldbalance_org": "balance",
    "amount": "amount", "is_extreme_amount": "amount", "is_zero_amount": "amount",
    "is_new_device": "device", "dev_hist_tx_count": "device", "dev_hist_amount_mean": "device",
    "dev_amount_ratio_to_hist": "device", "dev_tx_prev_step": "device",
    "device_age_hours": "device", "dev_other_customers": "device",
    "cust_hist_tx_count": "customer", "cust_hist_amount_mean": "customer", "cust_amount_ratio_to_hist": "customer",
    "prior_tx_count_1h": "velocity",
    "new_device_x_shipping_mismatch": "device_ship",
    "account_age_days": "age", "is_missing_age_sentinel": "age", "is_first_customer_tx": "age",
    "ip_mismatch_div_account_age": "ip_young",
    "ip_billing_mismatch": "geo_ip", "ip_country": "geo_ip", "ip_to_billing_distance_km": "geo_ip",
    "is_missing_geoip": "geo_ip",
    "shipping_billing_mismatch": "geo_ship", "shipping_country_mismatch": "geo_ship",
    "shipping_country": "geo_ship", "billing_country": "geo_ship",
    "failed_payment_attempts_24h": "failed", "failed_attempts_x_log_amount": "failed",
    "prior_tx_count_24h": "velocity", "velocity_burst_score": "velocity", "time_since_last_tx_hours": "velocity",
    "tx_hour_of_day": "hour", "is_night_tx": "hour", "hour_sin": "hour", "hour_cos": "hour",
    "channel": "channel", "browser_family": "channel", "is_missing_browser": "channel",
    "oldbalanceDest": "dest", "is_zero_oldbalance_dest": "dest", "dest_hist_tx_count": "dest",
    "dest_hist_amount_mean": "dest", "dest_is_new_counterparty": "dest", "is_merchant_dest": "dest",
}
PROB_FLOOR = 1e-6


def log_odds(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=np.float64), PROB_FLOOR, 1.0 - PROB_FLOOR)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class Explanation:
    groups: List[str]
    values: np.ndarray      # (groups,) log-odds contribution
    std_error: np.ndarray   # (groups,) sampling error of the estimate
    base: float             # mean reference score
    score: float            # score of the explained transaction


def group_columns(features: Sequence[str]) -> Dict[str, np.ndarray]:
    """Column positions of each signal group, in order of first appearance."""
    unknown = [f for f in features if f not in FEATURE_GROUP]
    if unknown:
        raise ValueError(f"Features without a signal group: {unknown}")
    groups: Dict[str, List[int]] = {}
    for position, feature in enumerate(features):
        groups.setdefault(FEATURE_GROUP[feature], []).append(position)
    return {name: np.asarray(cols) for name, cols in groups.items()}


def shapley_values(
    score: Callable[[np.ndarray], np.ndarray],
    row: np.ndarray,
    reference: np.ndarray,
    groups: Dict[str, np.ndarray],
    seed: int = 42,
) -> Explanation:
    """Permutation-sampling Shapley values, one antithetic permutation pair per reference row.

    Walking a random group order from a reference row to the transaction and crediting each score
    change to the group just switched gives an unbiased Shapley sample. The reversed order is used
    as well, which cancels much of the order noise.
    """
    names = list(groups)
    n_ref, n_groups = len(reference), len(names)
    rng = np.random.default_rng(seed)
    orders = np.stack([rng.permutation(n_groups) for _ in range(n_ref)])
    orders = np.concatenate([orders, orders[:, ::-1]])
    starts = np.concatenate([reference, reference])

    # path[k] = reference row after its first k groups were switched to the transaction's values
    path = np.repeat(starts[None, :, :], n_groups + 1, axis=0)
    for walk, order in enumerate(orders):
        for k, group in enumerate(order):
            path[k + 1:, walk, groups[names[group]]] = row[groups[names[group]]]
    scores = score(path.reshape(-1, path.shape[-1])).reshape(n_groups + 1, len(orders))

    steps = np.diff(scores, axis=0)
    samples = np.empty((len(orders), n_groups))
    np.put_along_axis(samples, orders, steps.T, axis=1)
    pairs = (samples[:n_ref] + samples[n_ref:]) / 2.0
    error = pairs.std(axis=0, ddof=1) / np.sqrt(n_ref) if n_ref > 1 else np.full(n_groups, np.nan)
    return Explanation(names, pairs.mean(axis=0), error, float(scores[0].mean()), float(scores[-1].mean()))
