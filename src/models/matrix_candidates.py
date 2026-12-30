"""Does a setting picked by the imbalance matrix beat the deployed blend?

Same steps as blend_candidates.py: out-of-fold calibration, weights with the highest validation AP, thresholds by
validation cost, five calibration folds. Only the list of members is new. Scores come from matrix_refits.py.

The rule was fixed before the run. A candidate replaces the deployed blend only if, on validation,
  1. its median cost is lower at both analyst catch rates (100% and 90%) and it meets the 5% and 1% limits, and
  2. the 95% interval of the paired cost difference is below zero at both catch rates.
Networks trained from three seeds show how much of a difference is only the random start. Test and OOT are reported.

    python -m src.models.matrix_candidates --workers 4
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import OUT_ROOT, PROCESSED_DATA_DIR
from src.models.blend_candidates import CATCH_RATES, FOLD_SEEDS, HOLDOUTS, ap_difference, build, summarize
from src.models.imbalance_matrix import SPLITS
from src.models.matrix_refits import OUT
from src.models.metrics_and_cost import paired_difference

CURRENT = "xgb+net_deployed"
SINGLES = ("xgb", "lgbm", "lgbm_full", "net_deployed", "net_focal_43", "net_focal_44",
           "net_plain_42", "net_plain_43", "net_plain_44", "rf", "logreg", "tree")
BLENDS = ("xgb+net_deployed", "xgb+net_focal_43", "xgb+net_focal_44", "xgb+net_plain_42", "xgb+net_plain_43",
          "xgb+net_plain_44", "xgb+lgbm", "xgb+lgbm_full", "lgbm_full+net_deployed", "lgbm_full+net_plain_42",
          "xgb+lgbm_full+net_deployed", "xgb+lgbm_full+net_plain_42", "xgb+rf")


def load(names) -> tuple[dict, dict]:
    targets, raw = {}, {}
    for split in HOLDOUTS:
        df = pd.read_parquet(Path(PROCESSED_DATA_DIR) / f"{SPLITS[split]}_features.parquet", columns=["isFraud", "amount"])
        targets[split] = {"y": df["isFraud"].to_numpy(np.int8), "amount": df["amount"].to_numpy(np.float64)}
    for name in names:
        with np.load(OUT / f"{name}.npz") as stored:
            raw[name] = {s: stored[s] for s in HOLDOUTS}
    return targets, raw


def evaluate(name: str) -> tuple[str, dict]:
    """All folds of one candidate, and its paired differences against the deployed blend on the first fold."""
    members = tuple(name.split("+"))
    targets, raw = load(set(members) | set(CURRENT.split("+")))
    built = [build(members, raw, targets, seed) for seed in FOLD_SEEDS]
    runs = [{"fold_seed": s, **b["result"]} for s, b in zip(FOLD_SEEDS, built)]
    out = {"summary": summarize(runs), "runs": runs}
    if name != CURRENT:
        base = build(tuple(CURRENT.split("+")), raw, targets, FOLD_SEEDS[0])
        out["cost_difference_vs_current"] = {
            f"{split}_{c}": paired_difference(built[0]["costs"][split, c], base["costs"][split, c], 0.0)
            for split in HOLDOUTS for c in CATCH_RATES}
        out["ap_difference_vs_current"] = {
            s: ap_difference(targets[s]["y"], built[0]["scores"][s], base["scores"][s]) for s in HOLDOUTS}
    return name, out


def replaces_current(candidate: dict, current: dict) -> dict:
    """The rule in the module docstring, one entry per condition."""
    def cost(c, rate):
        return c["summary"]["val"][rate]["total_cost_usd"]["median"]

    cheaper = all(cost(candidate, r) < cost(current, r) for r in CATCH_RATES)
    limits = all(run["val"][r]["guardrails_pass"] for run in candidate["runs"] for r in CATCH_RATES)
    clear = all(candidate["cost_difference_vs_current"][f"val_{r}"]["high"] < 0 for r in CATCH_RATES)
    return {"cheaper_at_both_catch_rates": cheaper, "meets_limits": limits, "interval_below_zero": clear,
            "replace": cheaper and limits and clear}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    names = [n for n in SINGLES + BLENDS if all((OUT / f"{m}.npz").exists() for m in n.split("+"))]
    with ProcessPoolExecutor(ap.parse_args().workers) as pool:
        results = {}
        for name, out in pool.map(evaluate, names):
            results[name] = out
            v, t = out["summary"]["val"], out["summary"]["test"]
            print(f"{name:28} val AP {v['average_precision']['median']:.4f} cost", *(
                f"{v[c]['total_cost_usd']['median']:,.0f}" for c in CATCH_RATES), "| test AP",
                f"{t['average_precision']['median']:.4f} cost", *(f"{t[c]['total_cost_usd']['median']:,.0f}" for c in CATCH_RATES),
                "| weights", [tuple(r["weights"].values()) for r in out["runs"]], flush=True)
    for name, out in results.items():
        if name != CURRENT:
            out["decision"] = replaces_current(out, results[CURRENT])
    report = {"data_version": "v3", "current": CURRENT, "fold_seeds": FOLD_SEEDS, "rule": " ".join(__doc__.split("\n\n")[2].split()),
              "candidates": results, "replacements": [n for n, o in results.items() if o.get("decision", {}).get("replace")]}
    (Path(OUT_ROOT) / "reports/matrix_candidates_v3.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("replace current with:", report["replacements"] or "nothing")


if __name__ == "__main__":
    main()
