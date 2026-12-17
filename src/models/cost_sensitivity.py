"""B23: python -m src.models.cost_sensitivity --data-version v1

Use the raw validation and test predictions saved by the training stage, in
the same row order as targets_and_amounts.npz. Refit calibration once on val.
For P3's v2 export use --data-version v2 --champion reports/modeling_summary_v2.json
--calibrated --targets artifacts/targets_and_amounts.npz.
"""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from src.config import COST_CONFIG, DATA_VERSION, OUT_ROOT, PREDS_DIR
from src.models.champion_selection import meets_guardrails
from src.models.metrics_and_cost import (
    apply_calibrator, evaluate_policy, fit_oof_calibrator, optimize_dual_thresholds,
)


def load_split(targets, predictions, split):
    labels = targets[f"y_{split}"]
    amounts = targets[f"amt_{split}"].astype(np.float64)
    scores = predictions[split]
    if labels.ndim != 1 or not labels.size or labels.shape != amounts.shape or labels.shape != scores.shape:
        raise ValueError(f"{split}: expected matching non-empty vectors for labels, amounts and scores")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{split}: invalid fraud labels")
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError(f"{split}: expected finite non-negative amounts")
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(f"{split}: expected probabilities in [0, 1]")
    return labels, scores, amounts


def run_grid(validation, test, extra_thresholds=()):
    """Optimize each policy on calibrated validation scores, then freeze it for test."""
    rows = []
    for review, decline, catch, multiplier in product((4, 10), (15, 50), (.8, .9, 1.), (.6, 1., 1.4)):
        config = replace(COST_CONFIG, manual_review_cost_usd=review,
                         false_decline_friction_cost_usd=decline)
        val_policy = optimize_dual_thresholds(*validation, config, catch, multiplier, extra_thresholds)
        if not meets_guardrails(val_policy, config):
            raise ValueError("Optimized validation policy exceeds operational limits")
        test_policy = evaluate_policy(*test, val_policy["tau_review"], val_policy["tau_block"],
                                      config, catch, multiplier)
        rows.append({
            "review_cost": review, "false_decline_cost": decline,
            "analyst_catch_rate": catch, "fn_multiplier": multiplier,
            "val_policy": val_policy, "test_policy": test_policy,
            "test_guardrail_ok": meets_guardrails(test_policy, config),
        })
    return rows


def run_sensitivity(preds_dir: Path, champion_path: Path, data_version: str, amount_scale="original",
                    *, calibrated=False, targets_path=None):
    selection = json.loads(champion_path.read_text(encoding="utf-8"))
    version = selection.get("data_version", "v1")
    if version != data_version:
        raise ValueError(f"Champion version {version} differs from requested {data_version}")
    contract = selection.get("champion_contract", selection)
    model = contract.get("model_name") or contract["champion"]
    target_file = targets_path or preds_dir / "targets_and_amounts.npz"
    score_file = preds_dir / ("champion_calibrated.npz" if calibrated else f"{model}.npz")
    missing = [str(p) for p in (target_file, score_file) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing training outputs: " + ", ".join(missing))
    with np.load(target_file) as targets, np.load(score_file) as predictions:
        y_val, raw_val, amt_val = load_split(targets, predictions, "val")
        y_test, raw_test, amt_test = load_split(targets, predictions, "test")
    if not calibrated and min(np.count_nonzero(y_val == label) for label in (0, 1)) < 5:
        raise ValueError("Five-fold calibration requires at least five samples of each class on val")
    if amount_scale == "divide1000":
        amt_val, amt_test = amt_val / 1000, amt_test / 1000
    elif amount_scale == "cap5000":
        amt_val, amt_test = np.minimum(amt_val, 5000), np.minimum(amt_test, 5000)
    anchors = ()
    if calibrated:
        val_scores, test_scores = raw_val, raw_test
        calibration = {"source": score_file.name, "already_calibrated": True}
        # Include P3's policy in every search, alongside full-precision validation quantiles.
        thresholds = selection.get("selection_metadata", {}).get("champion_thresholds", contract)
        anchors = (thresholds["tau_review"], thresholds["tau_block"])
    else:
        val_scores, calibrator, calibration = fit_oof_calibrator(y_val, raw_val)
        test_scores = apply_calibrator(calibrator, raw_test)
    rows = run_grid((y_val, val_scores, amt_val), (y_test, test_scores, amt_test), anchors)
    return {
        "extra_thresholds": anchors,
        "data_version": data_version, "champion": model, "amount_scale": amount_scale,
        "calibration": calibration, "val_rows": len(y_val), "test_rows": len(y_test),
        "max_review_rate": COST_CONFIG.max_review_rate, "max_block_fpr": COST_CONFIG.target_max_fpr,
        "chargeback_fee_usd": COST_CONFIG.chargeback_fee_usd, "scenarios": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-version", choices=("v1", "v2"), default=DATA_VERSION)
    parser.add_argument("--preds-dir", type=Path, default=Path(PREDS_DIR))
    parser.add_argument("--targets", type=Path, help="Path to targets_and_amounts.npz")
    parser.add_argument("--calibrated", action="store_true", help="Use P3's champion_calibrated.npz directly")
    parser.add_argument("--champion", type=Path, help="B21 replay JSON or versioned champion.json")
    parser.add_argument("--amount-scale", choices=("original", "divide1000", "cap5000"), default="original")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(OUT_ROOT)
    source = "reports/cost_champion_v1.json" if args.data_version == "v1" else "artifacts/champion.json"
    suffix = "" if args.amount_scale == "original" else f"_{args.amount_scale}"
    output = args.output or root / "reports" / f"cost_sensitivity_{args.data_version}{suffix}.json"
    try:
        results = run_sensitivity(args.preds_dir, args.champion or root / source,
                                  args.data_version, args.amount_scale,
                                  calibrated=args.calibrated, targets_path=args.targets)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))
    payload = json.dumps(results, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload + "\n", encoding="utf-8")
    print(f"{results['champion']}: {len(results['scenarios'])} scenarios written to {output}")


if __name__ == "__main__":
    main()
