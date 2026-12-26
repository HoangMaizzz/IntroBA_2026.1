"""Choose the action with the best expected value for each contacted transaction, under limited analyst time.

The deployed queue treats an analyst and a step-up OTP as alternatives: a case waits for an analyst and
only gets an OTP when it has waited too long. Here every hour is a small constrained optimisation:

    maximise    expected USD saved = fraud stopped - review cost - OTP friction
    subject to  reviews in the hour <= analysts x cases per analyst-hour

The choice depends on one number per transaction, the USD at risk: e = p x (amount + chargeback fee).
All reviews use the same capacity, so taking the cases with the largest gain until the hour is full is
the exact optimum, not a heuristic. The gain of the first case left out is the shadow price of analyst
time: what one more review slot would have been worth. Staffing follows from it. Hire while a slot is
expected to be worth more than it costs.

Who is contacted stays as deployed (tau_review and tau_block), so differences come from the action, not
from bothering more customers. The staffing choice reads scores and amounts on validation, never labels.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from src.config import COST_CONFIG, RANDOM_SEED, OpsConfig
from src.ops.queue_sim import QueuePolicy, simulate_queue

APPROVE, OTP, REVIEW_OTP, BLOCK = range(4)
ACTION_NAMES = ("approve", "otp", "review_and_otp", "block")
FOLLOW_UP_RATES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.7)
SPLITS = ("val", "test", "oot")


def usd_at_risk(p, amount):
    return np.asarray(p, dtype=np.float64) * (np.asarray(amount, dtype=np.float64) + COST_CONFIG.chargeback_fee_usd)


def stop_rates(params: OpsConfig) -> np.ndarray:
    """Share of fraud stopped by each action. A miss needs both the analyst and the OTP to fail."""
    both = 1.0 - (1.0 - params.analyst_catch_rate) * (1.0 - params.otp_after_review_stop_rate)
    return np.array([0.0, params.otp_fraud_stop_rate, both, 1.0])


def expected_gains(p, amount, params: OpsConfig) -> tuple[np.ndarray, np.ndarray]:
    """Expected USD saved versus approving, for OTP alone and for OTP plus an analyst."""
    risk, rate = usd_at_risk(p, amount), stop_rates(params)
    friction = (1.0 - np.asarray(p, dtype=np.float64)) * params.otp_friction_usd
    return (rate[OTP] * risk - friction,
            rate[REVIEW_OTP] * risk - friction - COST_CONFIG.manual_review_cost_usd)


def route(step, p, amount, contact, tau_block: float, capacity: int,
          params: OpsConfig) -> tuple[np.ndarray, np.ndarray]:
    """Best action per transaction, and the shadow price of a review slot in each hour."""
    step, p = np.asarray(step), np.asarray(p, dtype=np.float64)
    otp, review = expected_gains(p, amount, params)
    blocked = p >= tau_block
    contact = np.asarray(contact) & ~blocked
    actions = np.where(contact & (otp > 0), OTP, APPROVE).astype(np.int8)
    actions[blocked] = BLOCK

    gain = np.where(contact, review - np.maximum(otp, 0.0), -np.inf)
    wanted = np.flatnonzero(gain > 0)
    ordered = wanted[np.lexsort((-gain[wanted], step[wanted]))]
    hours, start, count = np.unique(step[ordered], return_index=True, return_counts=True)
    rank = np.arange(len(ordered)) - np.repeat(start, count)
    actions[ordered[rank < capacity]] = REVIEW_OTP

    shadow_price = np.zeros(int(step.max()) - int(step.min()) + 1)
    full = count > capacity
    shadow_price[hours[full] - int(step.min())] = gain[ordered[start[full] + capacity]]
    return actions, shadow_price


def payroll(step, analysts: int, params: OpsConfig) -> float:
    hours = int(np.max(step)) - int(np.min(step)) + 1
    return float(analysts * hours * params.analyst_hour_cost_usd)


def expected_net_value(p, amount, actions, params: OpsConfig) -> float:
    """Expected USD saved by OTP and review before payroll, from scores alone."""
    otp, review = expected_gains(p, amount, params)
    return float(otp[actions == OTP].sum() + review[actions == REVIEW_OTP].sum())


def realised_rows(y, amount, actions, params: OpsConfig) -> np.ndarray:
    """Cost of each transaction given its true label, without payroll."""
    loss = np.asarray(amount, dtype=np.float64) + COST_CONFIG.chargeback_fee_usd
    fixed = np.array([0.0, 0.0, COST_CONFIG.manual_review_cost_usd, 0.0])
    legit = np.array([0.0, params.otp_friction_usd, params.otp_friction_usd,
                      COST_CONFIG.false_decline_friction_cost_usd])
    return fixed[actions] + np.where(np.asarray(y) == 1, loss * (1.0 - stop_rates(params)[actions]), legit[actions])


def paired_difference(new, old, payroll_difference: float, draws: int = 2000, seed: int = RANDOM_SEED) -> dict:
    """New minus old cost with a 95% Poisson-bootstrap interval over transactions."""
    values, counts = np.unique(np.round(new - old, 6), return_counts=True)
    rng = np.random.default_rng(seed)
    totals = np.array([rng.poisson(counts) @ values for _ in range(draws)]) + payroll_difference
    low, high = np.percentile(totals, [2.5, 97.5])
    return {"difference_usd": float((new - old).sum() + payroll_difference), "low": float(low), "high": float(high)}


def staffing_curve(step, amount, p, contact, tau_block, params, analysts) -> list[dict]:
    """Expected value by headcount. Labels are not an input."""
    curve = []
    for n in analysts:
        actions, price = route(step, p, amount, contact, tau_block, n * params.cases_per_analyst_hour, params)
        curve.append({"n_analysts": int(n), "mean_shadow_price_usd": float(price.mean()),
                      "expected_net_value_usd": expected_net_value(p, amount, actions, params)
                      - payroll(step, n, params)})
    return curve


def review_cutoff(shadow_price: float, params: OpsConfig) -> float:
    """USD at risk above which an analyst is worth more than the shadow price of the slot."""
    rate = stop_rates(params)
    return (COST_CONFIG.manual_review_cost_usd + shadow_price) / (rate[REVIEW_OTP] - rate[OTP])


def recommend(p: float, amount: float, contacted: bool, blocked: bool, policy: dict) -> str:
    """Route of a single transaction as it arrives, from the saved policy."""
    if blocked:
        return ACTION_NAMES[BLOCK]
    risk = float(usd_at_risk(p, amount))
    if not contacted or risk < policy["otp_from_usd_at_risk"]:
        return ACTION_NAMES[APPROVE]
    return ACTION_NAMES[REVIEW_OTP if risk >= policy["review_from_usd_at_risk"] else OTP]


def _queue_reference(values, policy: QueuePolicy, params: OpsConfig) -> dict:
    """The deployed queue, and the same queue when reviewed customers also get an OTP."""
    step, amount, y, p = values
    result = simulate_queue(step, amount, y, p, policy, params, drain=True, return_rows=True)
    rows, reviewed, fraud = result["row_cost_usd"], result["reviewed"], np.asarray(y) == 1
    loss = np.asarray(amount, dtype=np.float64) + COST_CONFIG.chargeback_fee_usd
    with_otp = rows + reviewed * np.where(
        fraud, -loss * (stop_rates(params)[REVIEW_OTP] - params.analyst_catch_rate), params.otp_friction_usd)
    return {"rows": rows, "rows_with_otp": with_otp, "payroll": result["analyst_cost_usd"],
            "wait_p95_hours": result["wait_p95_hours"], "sla_breach_rate": result["sla_breach_rate"],
            "reviews": int(reviewed.sum())}


def evaluate(arrays: dict, contract: dict, deployed: dict, params: OpsConfig) -> dict:
    tau_review, tau_block = contract["tau_review"], contract["tau_block"]
    queue = QueuePolicy(tau_review, tau_block, deployed["priority_rule"], deployed["n_analysts"])
    step, amount, _, p = arrays["val"]
    busiest = int(np.unique(step[(p >= tau_review) & (p < tau_block)], return_counts=True)[1].max())
    curve = staffing_curve(step, amount, p, p >= tau_review, tau_block, params,
                           range(busiest // max(1, params.cases_per_analyst_hour) + 2))
    best = max(curve, key=lambda r: r["expected_net_value_usd"])
    most = best["expected_net_value_usd"]
    lean = next(r for r in curve if r["expected_net_value_usd"] >= 0.99 * most)

    def routed(split, analysts, assumptions=params):
        step, amount, y, p = arrays[split]
        actions, price = route(step, p, amount, p >= tau_review, tau_block,
                               analysts * assumptions.cases_per_analyst_hour, assumptions)
        return realised_rows(y, amount, actions, assumptions), payroll(step, analysts, assumptions), actions, price

    references = {split: _queue_reference(arrays[split], queue, params) for split in SPLITS}
    policies, sweep = {}, []
    for split in SPLITS:
        ref = references[split]
        old = float(ref["rows"].sum()) + ref["payroll"]
        entry = {
            "deployed_queue": {"analysts": queue.n_analysts, "total_cost_usd": old, "reviews": ref["reviews"],
                               "wait_p95_hours": ref["wait_p95_hours"], "sla_breach_rate": ref["sla_breach_rate"]},
            "deployed_queue_plus_otp": {
                "analysts": queue.n_analysts, "total_cost_usd": float(ref["rows_with_otp"].sum()) + ref["payroll"],
                "vs_deployed_queue": paired_difference(ref["rows_with_otp"], ref["rows"], 0.0)},
        }
        for name, n in (("routed_same_analysts", queue.n_analysts), ("routed_best_analysts", best["n_analysts"]),
                        ("routed_lean_analysts", lean["n_analysts"])):
            rows, pay, actions, _ = routed(split, n)
            difference = paired_difference(rows, ref["rows"], pay - ref["payroll"])
            entry[name] = {"analysts": n, "total_cost_usd": float(rows.sum()) + pay,
                           "action_counts": {a: int((actions == i).sum()) for i, a in enumerate(ACTION_NAMES)},
                           "vs_deployed_queue": difference, "change_pct": 100 * difference["difference_usd"] / old}
        policies[split] = entry
        for rate in FOLLOW_UP_RATES:
            rows, pay, _, _ = routed(split, queue.n_analysts, replace(params, otp_after_review_stop_rate=rate))
            difference = paired_difference(rows, ref["rows"], pay - ref["payroll"])
            sweep.append({"split": split, "otp_after_review_stop_rate": rate, **difference,
                          **{f"{k}_pct": 100 * difference[v] / old for k, v in
                             (("change", "difference_usd"), ("low", "low"), ("high", "high"))}})

    headcount = []
    for n in sorted({5, 10, 15, 20, queue.n_analysts, 35, best["n_analysts"], 50}):
        ref = _queue_reference(arrays["test"], replace(queue, n_analysts=n), params)
        rows, pay, _, _ = routed("test", n)
        headcount.append({"n_analysts": n, "deployed_queue_usd": float(ref["rows"].sum()) + ref["payroll"],
                          "queue_plus_otp_usd": float(ref["rows_with_otp"].sum()) + ref["payroll"],
                          "routed_usd": float(rows.sum()) + pay})
    policy = {
        "data_version": "v3", "tau_review": tau_review, "tau_block": tau_block,
        "n_analysts": best["n_analysts"], "shadow_price_usd": best["mean_shadow_price_usd"],
        "otp_from_usd_at_risk": params.otp_friction_usd / params.otp_fraud_stop_rate,
        "review_from_usd_at_risk": review_cutoff(best["mean_shadow_price_usd"], params),
        "chosen_on": "validation scores and amounts, without labels",
    }
    return {
        "data_version": "v3", "assumptions": asdict(params), "policy": policy,
        "wage_per_review_slot_usd": params.analyst_hour_cost_usd / params.cases_per_analyst_hour,
        "staffing_curve_validation": curve, "policies": policies, "follow_up_otp_sensitivity": sweep,
        "test_cost_by_headcount": headcount,
        "note": ("Expected-value simulation on PaySim. Queues stay open until every case is resolved. "
                 "Intervals resample transactions and do not cover the assumed rates."),
    }


def save_figure(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    rows = report["test_cost_by_headcount"]
    n = [r["n_analysts"] for r in rows]
    for key, label, color, marker in (("deployed_queue_usd", "Deployed queue", "#f47230", "o"),
                                      ("routed_usd", "OTP for all, analyst on the largest risk", "#257de0", "s")):
        left.plot(n, [r[key] / 1e6 for r in rows], color=color, marker=marker, lw=2, ms=7, label=label)
    left.set(xlabel="Analysts per hour", ylabel="Total cost on test (million USD)", ylim=(0, None))
    left.set_title("Test cost falls at every headcount", loc="left", fontsize=11, color=ink)
    left.legend(frameon=False, fontsize=9, loc="lower left")

    for split, label, color, marker, shift in (("val", "Validation", "#257de0", "o", -0.008),
                                               ("test", "Test", "#f47230", "s", 0.0),
                                               ("oot", "Out-of-time", "#00b894", "^", 0.008)):
        points = [r for r in report["follow_up_otp_sensitivity"] if r["split"] == split]
        x = [r["otp_after_review_stop_rate"] + shift for r in points]
        right.vlines(x, [r["low_pct"] for r in points], [r["high_pct"] for r in points], color=color, lw=2)
        right.plot(x, [r["change_pct"] for r in points], color=color, marker=marker, lw=1, ms=7, label=label)
    base = report["assumptions"]["otp_after_review_stop_rate"]
    right.axhline(0, color=muted, lw=1)
    right.axvline(base, color=muted, lw=1, ls=":")
    right.annotate("assumed", (base, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0),
                   textcoords="offset points", fontsize=9, color=muted)
    right.set(xlabel="Share of analyst misses that the extra OTP stops",
              ylabel="Cost change vs deployed queue (%), 95% interval")
    right.set_title("The gain depends on the extra OTP (same headcount)", loc="left", fontsize=11, color=ink)
    right.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Source: reports/optimal_routing_v3.json (PaySim simulation, assumed review and OTP rates)",
             fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from src.ops.run_capacity import _load_inputs, _write_json

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    arrays, contract, _, _ = _load_inputs(args.root, "v3", args.processed_dir)
    deployed = json.loads((args.root / "artifacts/ops_policy.json").read_text(encoding="utf-8"))
    report = evaluate(arrays, contract, deployed, OpsConfig())
    _write_json(args.root / "reports/optimal_routing_v3.json", report)
    _write_json(args.root / "artifacts/routing_policy.json", report["policy"])
    save_figure(report, args.root / "reports/figures/m6_13_optimal_routing.png")
    print(json.dumps(report["policy"], indent=1))
    for split, entry in report["policies"].items():
        for name, row in entry.items():
            print(split, name, row["analysts"], f"{row['total_cost_usd']:,.0f}", row.get("vs_deployed_queue"))


if __name__ == "__main__":
    main()
