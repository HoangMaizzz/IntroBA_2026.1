"""History features computed in the same way by the training pipeline and the API."""

import numpy as np

# The data starts at step 1, so an uncapped device age would grow with the calendar and look like drift.
DEVICE_AGE_CAP_HOURS = 168.0


def amount_ratio(amount, hist_mean, hist_count) -> np.ndarray:
    """Amount against the usual amount. 1 (neutral) with no history, missing when the history is unknown."""
    amount, mean, count = (np.asarray(v, dtype=np.float64) for v in (amount, hist_mean, hist_count))
    ratio = np.where(count == 0, 1.0, amount / (mean + 1.0))
    return np.where(np.isnan(count) | np.isnan(mean), np.nan, ratio).astype(np.float32)


def cap_device_age(hours) -> np.ndarray:
    """Device age in hours, at most one week. Missing stays missing."""
    return np.minimum(np.asarray(hours, dtype=np.float32), np.float32(DEVICE_AGE_CAP_HOURS))
