"""How far can the block threshold be justified from labels and amounts alone?

Lowering the threshold stops more fraud without a person, and wrongly blocks more customers. Both sides
can be counted. Every cost assumption about them collapses into one number, the exchange rate R:

    R = cost of a wrong block / share of reviewed fraud that analysts let through

A threshold is better than another when (fraud USD left for people) + R * (customers wrongly blocked)
is lower. This module reports:

1. the break-even R between the chosen threshold and common alternatives, with a bootstrap interval;
2. the threshold with the smallest worst-case ratio to the best one over a wide range of R (validation only);
3. a walk-forward run, where the threshold for each day is chosen from labels at least 24 hours old.

The USD 4 saved on each payment that no longer needs a review is left out, which favours high thresholds.
4. the business cost of each block threshold under the 16 assumptions that chose the deployed one.

Nothing here changes the deployed threshold.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import COST_CONFIG, RANDOM_SEED
from src.models.cost_sensitivity import CATCH_RATES as COST_CATCH_RATES, FALSE_BLOCK_COSTS
from src.models.metrics_and_cost import candidate_thresholds

CLEAN = {"val": "val_clean.parquet", "test": "test_in_regime_clean.parquet", "oot": "oot_drift_stream_clean.parquet"}
GRID = np.unique(np.r_[0.001, 0.002, 0.005, np.arange(1, 100) / 100])
RATES = np.geomspace(100, 10_000, 9)
LABEL_DELAY_HOURS = 24
LABEL_DELAYS_TESTED = (24, 72, 168)
COST_THRESHOLDS = (0.001, 0.0025, 0.005, 0.01, 0.05, 0.1, 0.2)
CATCH_RATES = (0.8, 0.9, 0.95, 0.99, 0.999)


def curves(y, score, amount, thresholds=GRID) -> tuple[np.ndarray, np.ndarray]:
    """For each threshold: fraud USD that is not blocked, and legitimate payments that are."""
    fraud = np.asarray(y) == 1
    thresholds = np.asarray(thresholds)
    order = np.argsort(score[fraud])
    money = np.r_[0.0, np.cumsum(amount[fraud][order])]
    left = money[np.searchsorted(score[fraud][order], thresholds, side="left")]
    legit = np.sort(score[~fraud])
    return left, len(legit) - np.searchsorted(legit, thresholds, side="left")


def total(left, wrong, rates=RATES) -> np.ndarray:
    """Rows are thresholds, columns are exchange rates."""
    return np.asarray(left)[:, None] + np.asarray(rates)[None, :] * np.asarray(wrong)[:, None]


def cost_parts(y, score, amount, tau_review, thresholds) -> pd.DataFrame:
    """What each block threshold leads to, before any assumption about analysts or wrong blocks.

    With analysts who catch a share c, and a wrong block that costs k, the cost of a threshold is
    approved_fraud_usd + (1 - c) * reviewed_fraud_usd + review_usd + k * wrong_blocks, as in evaluate_policy.
    """
    y, score, fee = np.asarray(y), np.asarray(score), COST_CONFIG.chargeback_fee_usd
    fraud, flagged = y == 1, score >= tau_review
    loss = np.where(fraud, np.asarray(amount) + fee, 0.0)
    rows = []
    for tau in thresholds:
        block = score >= tau
        review = flagged & ~block
        rows.append({
            "threshold": float(tau), "frauds_blocked": int((block & fraud).sum()), "wrong_blocks": int((block & ~fraud).sum()),
            "reviews": int(review.sum()), "review_usd": float(review.sum() * COST_CONFIG.manual_review_cost_usd),
            "approved_fraud_usd": float(loss[~flagged & ~block].sum()), "reviewed_fraud_usd": float(loss[review].sum()),
        })
    return pd.DataFrame(rows)


def cost_by_threshold(y, score, amount, tau_review, thresholds) -> list[dict]:
    """Cost parts of each threshold, with its average cost and worst regret over the 16 assumptions of
    `cost_sensitivity.choose_block_threshold`. Regret is measured against every candidate of that rule."""
    candidates = candidate_thresholds(score, tuple(thresholds))
    parts = cost_parts(y, score, amount, tau_review, candidates[(candidates >= tau_review) & (candidates <= 1)])
    catch, friction = (g.ravel() for g in np.meshgrid(COST_CATCH_RATES, FALSE_BLOCK_COSTS, indexing="ij"))
    column = {name: parts[name].to_numpy()[:, None] for name in parts}
    cost = (column["approved_fraud_usd"] + (1 - catch) * column["reviewed_fraud_usd"] + column["review_usd"]
            + friction * column["wrong_blocks"])
    allowed = parts["wrong_blocks"].to_numpy() / (np.asarray(y) == 0).sum() <= COST_CONFIG.target_max_fpr
    allowed &= parts["reviews"].to_numpy() / len(y) <= COST_CONFIG.max_review_rate
    best = cost[allowed].min(axis=0)
    parts["average_cost_usd"], parts["worst_regret_usd"] = cost.mean(axis=1).round(2), (cost - best).max(axis=1).round(2)
    return parts[parts["threshold"].isin(thresholds)].to_dict("records")


def robust_threshold(left, wrong) -> tuple[float, np.ndarray]:
    """Smallest worst-case ratio to the best threshold over RATES."""
    cost = total(left, wrong)
    worst = (cost / np.maximum(cost.min(axis=0), 1e-9)).max(axis=1)
    return float(GRID[worst.argmin()]), worst


def max_f1_threshold(y, score) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def break_even(frame, new, old, draws: int = 2000, seed: int = RANDOM_SEED) -> dict:
    """Extra fraud USD stopped per extra customer wrongly blocked, when the threshold moves from old to new.

    Each threshold is one number or one value per payment. Customers are resampled, because the two
    payments of one attack belong to the same customer.
    """
    change = (frame["score"] >= new).astype(int) - (frame["score"] >= old).astype(int)
    band, change = frame[change != 0], change[change != 0]
    fraud = band["y"] == 1
    grouped = pd.DataFrame({"customer": band["customer_id"], "usd": change * band["amount"].where(fraud, 0.0),
                            "wrong": change * (~fraud)}).groupby("customer")[["usd", "wrong"]].sum().to_numpy(dtype=float)
    result = {"extra_fraud_usd_stopped": float(grouped[:, 0].sum()), "extra_frauds_stopped": int(change[fraud].sum()),
              "extra_wrong_blocks": int(grouped[:, 1].sum()),
              "break_even_usd": float(grouped[:, 0].sum() / max(1, grouped[:, 1].sum()))}
    if draws:
        weights = np.random.default_rng(seed).poisson(1.0, (draws, len(grouped)))
        usd, wrong = (weights @ grouped).T
        low, high = np.percentile(usd / np.maximum(wrong, 1), [2.5, 97.5])
        result |= {"low": float(low), "high": float(high)}
    return result


def walk_forward(frame, delay: int = LABEL_DELAY_HOURS) -> dict[int, float]:
    """Threshold for each day after validation, chosen from every payment whose label is old enough."""
    chosen = {}
    for day, today in frame[frame["split"] != "val"].groupby("day"):
        known = frame[frame["step"] < today["step"].min() - delay]
        chosen[int(day)] = robust_threshold(*curves(known["y"], known["score"].to_numpy(), known["amount"].to_numpy()))[0]
    return chosen


def plot(report: dict, output: Path) -> None:
    """Left: how far each threshold is from the best one. Right: fraud USD left, by day."""
    ink, muted = "#0b0b0b", "#52514e"
    later = report["periods"]["test_and_oot"]
    lines = [("Old threshold, 70%", later["previous_70pct"]["ratio_to_best"], "#2a78d6"),
             ("Default, 50%", later["default_50pct"]["ratio_to_best"], "#1baf7a"),
             ("Fixed, 2%", later["deployed"]["ratio_to_best"], "#eda100"),
             ("Chosen again each day", report["walk_forward"]["ratio_to_best"], "#008300")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, values, color in lines:
        a.plot(report["exchange_rates"], values, color=color, lw=2, marker="o", ms=4, label=name)
    a.axhline(1, color=muted, lw=0.8)
    a.set(xscale="log", yscale="log")
    a.set_yticks([1, 3, 10, 30, 100], ["1x", "3x", "10x", "30x", "100x"])
    a.set_xticks([100, 1000, 10_000], ["100", "1,000", "10,000"])
    a.set_title("Total loss compared with the best single threshold", loc="left", fontsize=11, color=ink)
    a.set_xlabel("USD of fraud worth one wrongly blocked customer (R)", color=muted)
    a.legend(frameon=False, fontsize=9)
    days = report["walk_forward"]["days"]
    x = np.arange(len(days))
    for name, key, color in (("Old threshold, 70%", "previous_usd_left", "#2a78d6"), ("Fixed, 2%", "fixed_usd_left", "#eda100"),
                             ("Chosen again each day", "fraud_usd_left", "#008300")):
        b.plot(x, [d[key] / 1e6 for d in days], color=color, lw=2, marker="o", ms=4, label=name)
    b.set_xticks(x, [d["day"] for d in days])
    b.set_ylim(0)
    b.set_title("Fraud not blocked automatically, million USD per day", loc="left", fontsize=11, color=ink)
    b.set_xlabel("Day (15 to 17: test, 17 to 31: later period)", color=muted)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def load(root: Path, processed: Path) -> pd.DataFrame:
    parts = []
    with np.load(root / "artifacts/preds/targets_and_amounts.npz") as target, \
            np.load(root / "artifacts/preds/serving_calibrated_v3.npz") as score:
        for split, name in CLEAN.items():
            source = pd.read_parquet(processed / name, columns=["step", "customer_id", "isFraud"])
            if not (np.array_equal(source["step"], target[f"step_{split}"])
                    and np.array_equal(source["isFraud"], target[f"y_{split}"])):
                raise ValueError(f"Scores and {name} are not in the same order")
            parts.append(pd.DataFrame({"split": split, "step": source["step"], "customer_id": source["customer_id"],
                                       "y": target[f"y_{split}"], "amount": target[f"amt_{split}"], "score": score[split]}))
    frame = pd.concat(parts, ignore_index=True)
    frame["day"] = (frame["step"] - 1) // 24 + 1
    return frame


def run(root: Path, processed: Path) -> dict:
    frame = load(root, processed)
    champion = json.loads((root / "artifacts/champion.json").read_text(encoding="utf-8"))
    deployed, previous = champion["tau_block"], champion["comparison_thresholds"]["tau_block"]
    val = frame[frame["split"] == "val"]
    robust, worst = robust_threshold(*curves(val["y"], val["score"].to_numpy(), val["amount"].to_numpy()))
    policies = {"deployed": deployed, "robust_rule": robust, "max_f1": max_f1_threshold(val["y"], val["score"]),
                "default_50pct": 0.5, "previous_70pct": previous}
    periods = {"val": val, "test": frame[frame["split"] == "test"], "oot": frame[frame["split"] == "oot"],
               "test_and_oot": frame[frame["split"] != "val"]}

    report = {"data_version": "v3", "thresholds": policies, "exchange_rates": RATES.tolist(),
              "chosen_on": "validation", "validation_worst_ratio": dict(zip(map(str, GRID), worst.round(3))),
              "periods": {}, "break_even": {}, "by_day": {}, "walk_forward": {}, "other_label_delays": []}
    for name, part in periods.items():
        y, score, amount = part["y"].to_numpy(), part["score"].to_numpy(), part["amount"].to_numpy()
        left, wrong = curves(y, score, amount)
        best = total(left, wrong).min(axis=0)
        report["periods"][name] = {"payments": len(part), "frauds": int(y.sum()), "fraud_usd": float(amount[y == 1].sum())}
        for policy, tau in policies.items():
            p_left, p_wrong = curves(y, score, amount, [tau])
            ratio = (total(p_left, p_wrong)[0] / best)
            report["periods"][name][policy] = {
                "fraud_usd_left": float(p_left[0]), "frauds_left": int(((y == 1) & (score < tau)).sum()),
                "wrong_blocks": int(p_wrong[0]), "wrong_block_rate": float(p_wrong[0] / (y == 0).sum()),
                "ratio_to_best": ratio.round(3).tolist(), "worst_ratio": float(ratio.max())}
        report["break_even"][name] = {policy: break_even(part, deployed, policies[policy])
                                      for policy in ("max_f1", "default_50pct", "previous_70pct")}
    shown = sorted({*COST_THRESHOLDS, *policies.values()})
    report["costs"] = {
        "analyst_catch_rates": COST_CATCH_RATES, "false_block_costs": FALSE_BLOCK_COSTS, "tau_review": champion["tau_review"],
        "periods": {name: cost_by_threshold(part["y"].to_numpy(), part["score"].to_numpy(), part["amount"].to_numpy(),
                                            champion["tau_review"], shown)
                    for name, part in periods.items() if name != "test_and_oot"},
    }
    later = periods["test_and_oot"]
    for policy in ("max_f1", "default_50pct", "previous_70pct"):
        days = [{"day": int(d), **break_even(g, deployed, policies[policy], draws=0)} for d, g in later.groupby("day")]
        report["by_day"][policy] = [{k: r[k] for k in ("day", "extra_fraud_usd_stopped", "extra_wrong_blocks", "break_even_usd")}
                                    for r in days]
    y, score, amount = later["y"].to_numpy(), later["score"].to_numpy(), later["amount"].to_numpy()
    best = total(*curves(y, score, amount)).min(axis=0)
    for delay in LABEL_DELAYS_TESTED:
        chosen = walk_forward(frame, delay)
        tau = later["day"].map(chosen).to_numpy()
        missed, wrong = (y == 1) & (score < tau), (y == 0) & (score >= tau)
        ratio = total([amount[missed].sum()], [wrong.sum()])[0] / best
        result = {"label_delay_hours": delay, "fraud_usd_left": float(amount[missed].sum()), "frauds_left": int(missed.sum()),
                  "wrong_blocks": int(wrong.sum()), "wrong_block_rate": float(wrong.sum() / (y == 0).sum()),
                  "worst_ratio": float(ratio.max()), "ratio_to_best": ratio.round(3).tolist(),
                  "vs_deployed": break_even(later, tau, deployed)}
        if delay == LABEL_DELAY_HOURS:
            daily = later.assign(left=amount * missed, wrong=wrong, fixed=amount * ((y == 1) & (score < deployed)),
                                 fixed_wrong=(y == 0) & (score >= deployed), old=amount * ((y == 1) & (score < previous)))
            sums = daily.groupby("day")[["y", "left", "wrong", "fixed", "fixed_wrong", "old"]].sum()
            result["days"] = [{"day": int(d), "threshold": chosen[d], "frauds": int(r["y"]), "fraud_usd_left": float(r["left"]),
                               "wrong_blocks": int(r["wrong"]), "fixed_usd_left": float(r["fixed"]),
                               "fixed_wrong_blocks": int(r["fixed_wrong"]), "previous_usd_left": float(r["old"])}
                              for d, r in sums.iterrows()]
            report["walk_forward"] = result
        else:
            report["other_label_delays"].append(result)
    rate = report["break_even"]["test_and_oot"]["previous_70pct"]["break_even_usd"]
    report["break_even_wrong_block_cost_vs_previous"] = {str(c): round(rate * (1 - c), 2) for c in CATCH_RATES}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/v3"))
    args = parser.parse_args()
    report = run(args.root, args.processed)
    (args.root / "reports/threshold_exchange_v3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot(report, args.root / "reports/figures/m5_13_threshold_exchange.png")
    print(json.dumps({k: v for k, v in report.items() if k != "validation_worst_ratio"}, indent=1))


if __name__ == "__main__":
    main()
