"""Hour-by-hour simulation for a fixed fraud decision and staffing policy."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.config import COST_CONFIG, RANDOM_SEED, OpsConfig

PRIORITY_RULES = ("fifo", "prob", "expected_loss", "net_value")


@dataclass(frozen=True)
class QueuePolicy:
    tau_review: float
    tau_block: float
    priority_rule: str
    n_analysts: int
    fallback: str = "STEP_UP_OTP"

    def __post_init__(self):
        if not 0 <= self.tau_review <= self.tau_block <= 1:
            raise ValueError("Expected 0 <= tau_review <= tau_block <= 1.")
        if self.priority_rule not in PRIORITY_RULES:
            raise ValueError(f"Unknown priority rule: {self.priority_rule}.")
        if not isinstance(self.n_analysts, (int, np.integer)) or self.n_analysts < 0:
            raise ValueError("n_analysts must be a nonnegative integer.")
        if self.fallback not in ("STEP_UP_OTP", "approve"):
            raise ValueError(f"Unknown SLA fallback: {self.fallback}.")


def _inputs(step, amount, y, p):
    step, amount, y, p = map(np.asarray, (step, amount, y, p))
    if any(x.ndim != 1 or x.shape != step.shape for x in (step, amount, y, p)) or not step.size:
        raise ValueError("step, amount, y and p must be nonempty vectors of equal length.")
    if not all(np.isfinite(x).all() for x in (step, amount, y, p)):
        raise ValueError("Queue inputs must be finite.")
    if (step < 0).any() or (step != np.floor(step)).any() or (amount < 0).any():
        raise ValueError("Hours must be nonnegative integers and amounts must be nonnegative.")
    if not np.isin(y, (0, 1)).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Labels must be binary and probabilities must be between zero and one.")
    return step.astype(np.int64, copy=False), amount, y.astype(bool, copy=False), p


def _priorities(rule, probabilities, loss, analyst_catch_rate):
    if rule == "fifo":
        return np.zeros_like(probabilities)
    if rule == "prob":
        return probabilities
    expected_loss = probabilities * loss
    if rule == "expected_loss":
        return expected_loss
    return expected_loss * analyst_catch_rate - COST_CONFIG.manual_review_cost_usd


def simulate_queue(step, amount, y, p, policy, params=OpsConfig(), seed=RANDOM_SEED, *, stochastic=False,
                   drain=False, return_rows=False) -> dict:
    """Evaluate a queue through the last observed hour, leaving pending cases open.

    In hour t, enqueue all arrivals, expire cases waiting strictly longer than
    the SLA, then use that hour's capacity. Ties preserve arrival order. A
    fraud left pending at the cutoff earns no savings. Hours without arrivals
    between the first and last observation still have staffed capacity.

    `drain` keeps the desk open after the last arrival until every case is
    resolved, so policies are not judged on where the data happens to end.
    `return_rows` adds the realised cost of each transaction, without payroll,
    and which transactions an analyst reviewed.
    """
    if (
        not isinstance(params.cases_per_analyst_hour, (int, np.integer))
        or not isinstance(params.sla_hours, (int, np.integer))
        or min(params.cases_per_analyst_hour, params.sla_hours) < 0
        or not 0 <= params.analyst_catch_rate <= 1
        or not 0 <= params.otp_fraud_stop_rate <= 1
        or not np.isfinite([params.analyst_hour_cost_usd, params.otp_friction_usd]).all()
        or min(params.analyst_hour_cost_usd, params.otp_friction_usd) < 0
    ):
        raise ValueError("Invalid operations assumptions.")
    step, amount, fraud, probability = _inputs(step, amount, y, p)
    loss = amount + COST_CONFIG.chargeback_fee_usd
    blocked = probability >= policy.tau_block
    candidates = np.flatnonzero((probability >= policy.tau_review) & ~blocked)
    chronological = np.argsort(step[candidates], kind="stable")
    candidates = candidates[chronological]
    arrival = step[candidates]
    priority = _priorities(
        policy.priority_rule, probability[candidates], loss[candidates], params.analyst_catch_rate
    )
    # Common random numbers pair alternatives when measuring uncertainty.
    if stochastic:
        random = np.random.default_rng(seed)
        catches = random.random(candidates.size) < params.analyst_catch_rate
        otp_stops = random.random(candidates.size) < params.otp_fraud_stop_rate
    else:
        catches, otp_stops = None, None
    stopped = (blocked & fraud).astype(float)
    review_mask, otp_mask = np.zeros(step.size, dtype=bool), np.zeros(step.size, dtype=bool)
    gross = {"auto_block": float(loss[blocked & fraud].sum()), "analyst": 0.0, "otp": 0.0}
    fp_block = int(np.count_nonzero(blocked & ~fraud))
    fp_loss = fp_block * COST_CONFIG.false_decline_friction_cost_usd
    baseline_cost = float(loss[fraud & ~blocked].sum() + fp_loss)

    pending = np.zeros(candidates.size, dtype=bool)
    ordered, ranked = deque(), []
    waits, timeline = [], []
    cursor = backlog = reviewed = expired = otp_legit = 0
    capacity = policy.n_analysts * params.cases_per_analyst_hour
    first, last = int(step.min()), int(step.max())
    if drain:
        last += params.sla_hours + 1
    for hour in range(first, last + 1):
        next_cursor = int(arrival.searchsorted(hour, side="right"))
        newly_queued = next_cursor - cursor
        while cursor < next_cursor:
            pending[cursor] = True
            ordered.append(cursor)
            if capacity:
                heapq.heappush(ranked, (-priority[cursor], cursor))
            cursor += 1
        backlog += newly_queued

        waited_this_hour = []
        expired_this_hour = otp_fraud_count = 0
        otp_fraud_amount = 0.0
        while ordered:
            case = ordered[0]
            if not pending[case]:
                ordered.popleft()
                continue
            waited = hour - int(arrival[case])
            if waited <= params.sla_hours:
                break
            ordered.popleft()
            pending[case] = False
            waited_this_hour.append(waited)
            expired_this_hour += 1
            index = candidates[case]
            if policy.fallback == "STEP_UP_OTP":
                otp_mask[index] = True
                if fraud[index]:
                    otp_fraud_count += 1
                    otp_fraud_amount += float(amount[index])
                    stopped[index] = otp_stops[case] if stochastic else params.otp_fraud_stop_rate
                    gross["otp"] += stopped[index] * loss[index]
                else:
                    otp_legit += 1

        reviewed_this_hour = 0
        while ranked and reviewed_this_hour < capacity:
            _, case = heapq.heappop(ranked)
            if not pending[case]:
                continue
            pending[case] = False
            waited_this_hour.append(hour - int(arrival[case]))
            reviewed_this_hour += 1
            index = candidates[case]
            review_mask[index] = True
            if fraud[index]:
                stopped[index] = catches[case] if stochastic else params.analyst_catch_rate
                gross["analyst"] += stopped[index] * loss[index]

        reviewed += reviewed_this_hour
        expired += expired_this_hour
        backlog -= reviewed_this_hour + expired_this_hour
        waits.extend(waited_this_hour)
        timeline.append({
            "resolved_wait_hours": waited_this_hour,
            "step": hour, "n_candidates": newly_queued, "n_reviewed": reviewed_this_hour,
            "n_sla_breached": expired_this_hour, "queue_backlog": backlog,
            "n_fraud_to_otp": otp_fraud_count, "usd_fraud_to_otp": otp_fraud_amount,
        })

    analyst_hours = int(policy.n_analysts * (last - first + 1))
    review_cost = reviewed * COST_CONFIG.manual_review_cost_usd
    otp_cost = otp_legit * params.otp_friction_usd
    analyst_cost = analyst_hours * params.analyst_hour_cost_usd
    policy_cost = float((loss[fraud] * (1.0 - stopped[fraud])).sum() + fp_loss + review_cost + otp_cost + analyst_cost)
    net_saved = baseline_cost - policy_cost
    legitimate = int(np.count_nonzero(~fraud))
    rows = {}
    if return_rows:
        rows["reviewed"] = review_mask
        rows["row_cost_usd"] = (
            np.where(fraud, loss * (1.0 - stopped), 0.0)
            + (blocked & ~fraud) * COST_CONFIG.false_decline_friction_cost_usd
            + review_mask * COST_CONFIG.manual_review_cost_usd
            + (otp_mask & ~fraud) * params.otp_friction_usd
        )
    return {
        **rows,
        "net_usd_saved": net_saved,
        "net_usd_saved_per_analyst_hour": net_saved / analyst_hours if analyst_hours else None,
        "usd_fraud_stopped": float(np.dot(amount, stopped)),
        "n_fraud_caught": float(stopped.sum()),
        "n_candidates": int(candidates.size),
        "n_reviewed": reviewed,
        "n_sla_breached": expired,
        "n_pending": backlog,
        "gross_loss_avoided_by_source_usd": gross,
        "net_vs_approve_all_usd": net_saved + gross["auto_block"] - fp_loss,
        "sla_breach_rate": expired / candidates.size if candidates.size else 0.0,
        "wait_p95_hours": float(np.percentile(waits, 95)) if waits else None,
        "review_rate": float(candidates.size / step.size),
        "reviewed_rate": reviewed / step.size,
        "block_fpr": fp_block / legitimate if legitimate else None,
        "analyst_hours": analyst_hours,
        "cost_baseline_usd": baseline_cost,
        "cost_policy_usd": policy_cost,
        "review_cost_usd": review_cost,
        "otp_cost_usd": otp_cost,
        "analyst_cost_usd": analyst_cost,
        "timeline": timeline,
    }
