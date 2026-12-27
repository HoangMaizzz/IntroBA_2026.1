"""What each group of columns is worth: the same LightGBM trained with and without them.

The number of trees comes from the tuning window (the last days of train), then the model is refitted on
all of train. Validation is used only for thresholds, and test only for measuring.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import average_precision_score

from src.config import OUT_ROOT, RANDOM_SEED, TUNE_MIN_STEP
from src.models.metrics_and_cost import evaluate_policy, optimize_dual_thresholds

PAYSIM = (
    "amount", "oldbalanceOrg", "oldbalanceDest", "type", "is_high_risk_type",
    "is_zero_oldbalance_org", "is_zero_oldbalance_dest", "is_zero_amount",
    "is_extreme_amount", "is_merchant_dest", "dest_hist_tx_count",
    "dest_hist_amount_mean", "dest_is_new_counterparty", "tx_hour_of_day",
    "hour_sin", "hour_cos",
)
BALANCE = {"oldbalanceOrg", "oldbalanceDest", "is_zero_oldbalance_org", "is_zero_oldbalance_dest"}
SPLITS = {"train": "train_features.parquet", "val": "val_features.parquet",
          "test": "test_in_regime_features.parquet"}


SEEDS = (42, 43, 44, 45, 46)


def feature_sets(spec: dict) -> dict[str, list[str]]:
    # Uses every candidate column, also those the production model drops, so that A is part of C.
    full = [*spec["all_candidate_numeric_cols"], *spec["categorical_cols"]]
    missing = set(PAYSIM).difference(full)
    if missing:
        raise ValueError(f"Feature spec lacks expected PaySim features: {sorted(missing)}")
    return {
        "A_paysim_only": list(PAYSIM),
        "B_synthetic_only": [col for col in full if col not in PAYSIM],
        "C_full": full,
        "D_full_no_balance": [col for col in full if col not in BALANCE],
        "E_paysim_no_balance": [col for col in PAYSIM if col not in BALANCE],
    }


def recall_at_depth(y: np.ndarray, amount: np.ndarray, score: np.ndarray, share: float) -> tuple[float, float]:
    order = np.argsort(-score, kind="stable")[:max(1, int(np.ceil(len(score) * share)))]
    return float(y[order].sum() / y.sum()), float((y[order] * amount[order]).sum() / (y * amount).sum())


def prepare_categories(frame: pd.DataFrame, spec: dict) -> None:
    """Map validation/test to the training vocab, with unseen values in the same bucket."""
    for col, vocab in spec["categorical_vocabs"].items():
        frame[col] = pd.Categorical(frame[col].astype(str).map(vocab).fillna(len(vocab)),
                                    categories=range(len(vocab) + 1))


def load_splits(directory: Path, spec: dict, limit_legitimate_train: int | None) -> tuple[dict, dict]:
    cols = [*feature_sets(spec)["C_full"], "isFraud"]
    frames = {}
    counts = {}
    for split, filename in SPLITS.items():
        frame = pd.read_parquet(directory / filename, columns=[*cols, "step"])
        original_rows = len(frame)
        if limit_legitimate_train is not None and split == "train":
            legit = frame.index[frame["isFraud"].eq(0)]
            fraud = frame.index[frame["isFraud"].eq(1)]
            rng = np.random.default_rng(RANDOM_SEED)
            picked = rng.choice(legit, size=min(len(legit), limit_legitimate_train), replace=False)
            frame = frame.loc[np.sort(np.r_[picked, fraud])].reset_index(drop=True)
        prepare_categories(frame, spec)
        y = frame["isFraud"].to_numpy()
        if set(np.unique(y)) != {0, 1} or float((y * frame["amount"]).sum()) <= 0:
            raise ValueError(f"{split} must contain both classes and positive fraudulent amount")
        frames[split] = frame
        counts[split] = {"original_rows": original_rows, "used_rows": len(frame),
                         "frauds": int(y.sum())}
    return frames, counts


def undersample(y: np.ndarray, seed: int, ratio: int = 20) -> np.ndarray:
    """Rows for one training draw: every fraud plus `ratio` random legitimate rows per fraud."""
    fraud, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    picked = np.random.default_rng(seed).choice(legit, size=min(len(legit), ratio * len(fraud)), replace=False)
    return np.sort(np.r_[fraud, picked])


def repeat_case(columns: list[str], frames: dict, params: dict, seeds=SEEDS) -> tuple[dict, LGBMClassifier]:
    """Average a configuration over several training draws, so one unlucky draw cannot decide it."""
    draws, first_model = [], None
    for seed in seeds:
        rows = undersample(frames["train"]["isFraud"].to_numpy(), seed)
        result, model = run_case(columns, {**frames, "train": frames["train"].iloc[rows]},
                                 {**params, "random_state": seed})
        draws.append(result)
        first_model = first_model or model
    keys = [k for k, v in draws[0].items() if isinstance(v, (int, float))]
    summary = {k: float(np.mean([d[k] for d in draws])) for k in keys}
    summary.update({f"{k}_sd": float(np.std([d[k] for d in draws], ddof=1)) for k in
                    ("val_ap", "test_ap", "value_recall_at_1pct", "value_recall_at_5pct", "test_cost_usd")})
    summary.update(n_features=len(columns), features=columns, best_iterations=[d["best_iteration"] for d in draws],
                   test_ap_by_seed=[d["test_ap"] for d in draws])
    return summary, first_model


def run_case(columns: list[str], frames: dict, params: dict) -> tuple[dict, LGBMClassifier]:
    X = {split: frame[columns] for split, frame in frames.items()}
    y = {split: frame["isFraud"].to_numpy() for split, frame in frames.items()}
    amounts = {split: frame["amount"].to_numpy() for split, frame in frames.items()}
    tune = frames["train"]["step"].to_numpy() >= TUNE_MIN_STEP
    search = LGBMClassifier(**params)
    search.fit(X["train"][~tune], y["train"][~tune], eval_set=[(X["train"][tune], y["train"][tune])],
               callbacks=[early_stopping(50, verbose=False)])
    model = LGBMClassifier(**{**params, "n_estimators": search.best_iteration_}).fit(X["train"], y["train"])
    val_score = model.predict_proba(X["val"])[:, 1]
    test_score = model.predict_proba(X["test"])[:, 1]
    selected = optimize_dual_thresholds(y["val"], val_score, amounts["val"])
    test = evaluate_policy(y["test"], test_score, amounts["test"],
                           selected["tau_review"], selected["tau_block"])
    case_recall_5pct, value_recall_5pct = recall_at_depth(y["test"], amounts["test"], test_score, 0.05)
    _, value_recall_1pct = recall_at_depth(y["test"], amounts["test"], test_score, 0.01)
    fraud_rate = float(y["test"].mean())
    test_ap = float(average_precision_score(y["test"], test_score))
    return {
        "n_features": len(columns), "features": columns,
        "best_iteration": search.best_iteration_,
        "val_ap": float(average_precision_score(y["val"], val_score)),
        "val_fraud_rate": float(y["val"].mean()),
        "test_ap": test_ap, "fraud_rate": fraud_rate, "ap_over_fraud_rate": test_ap / fraud_rate,
        "recall_at_5pct": case_recall_5pct,
        "value_recall_at_1pct": value_recall_1pct, "value_recall_at_5pct": value_recall_5pct,
        "test_cost_usd": test["total_cost_usd"], "review_rate": test["review_rate"],
        "block_fpr": test["auto_block_fpr"],
        "tau_review": selected["tau_review"], "tau_block": selected["tau_block"],
    }, model


def tree_shap(model: LGBMClassifier, features: pd.DataFrame, output: Path, version: str) -> list[dict]:
    sample = features.sample(n=min(4000, len(features)), random_state=RANDOM_SEED)
    # LightGBM's native pred_contrib returns exact TreeSHAP on the raw-score scale.
    contributions = model.booster_.predict(sample, pred_contrib=True)[:, :-1]
    mean_abs = pd.Series(np.abs(contributions).mean(axis=0), index=features.columns).nlargest(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    mean_abs.iloc[::-1].plot.barh(ax=ax, color="#16766e")
    ax.set(title="Feature contribution without bank balance features",
           xlabel="Mean absolute TreeSHAP value (log-odds)", ylabel="Feature")
    fig.text(0.09, 0.02, f"Source: {version} test sample, configuration D ({len(sample):,} transactions)",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return [{"feature": key, "mean_abs_shap": float(value)} for key, value in mean_abs.items()]


def selection_audit(spec: dict, groups: dict, checklist: Path) -> list[dict]:
    retained = set(spec["numeric_cols"]) | set(spec["categorical_cols"])
    entries = {}
    for line in checklist.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            feature, source, timing, _, _, risk, decision = (cell.strip() for cell in line.split("|")[1:8])
            entries[feature.strip("`")] = {"source": source, "available_at": timing,
                                            "risk_level": risk, "reason": decision.replace("**", "")}
    required = set(groups["C_full"]) | set(spec["excluded_paysim_simulator_shortcuts"]["columns"])
    absent = required - set(entries)
    if absent:
        raise ValueError(f"Leakage checklist lacks metadata for {sorted(absent)}")
    for column in spec["excluded_leakage_and_id_cols"]:
        if column not in entries:
            entries[column] = (
                {"source": "Synthetic v3 Design", "available_at": "Known at checkout",
                 "risk_level": "Identifier", "reason": "Synthetic identifier excluded from model inputs"}
                if column in {"customer_id", "device_id"} else
                {"source": "PaySim Raw", "available_at": "Known at checkout",
                 "risk_level": "Identifier", "reason": "Raw identifier excluded from model inputs"}
            )
    return [
        {"feature": name, **metadata, "keep": name in retained,
         "ablation_groups": [group for group, columns in groups.items() if name in columns]}
        for name, metadata in sorted(entries.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-version", default="v3")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--max-legitimate-train", type=int)
    args = parser.parse_args()
    if args.jobs < 1 or (args.max_legitimate_train is not None and args.max_legitimate_train < 1):
        parser.error("--jobs and --max-legitimate-train must be positive")

    root = Path(OUT_ROOT)
    outputs = root / "reports"
    outputs.mkdir(parents=True, exist_ok=True)
    spec_path = root / "artifacts/feature_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec["data_version"] != args.data_version:
        parser.error(f"{spec_path} is {spec['data_version']}, requested {args.data_version}")
    directory = args.processed_dir or root / "data/processed"
    if args.processed_dir is None and args.data_version != "v1":
        directory = directory / args.data_version

    groups = feature_sets(spec)
    audit = selection_audit(spec, groups, root / "docs/feature_leakage_checklist.md")
    frames, counts = load_splits(directory, spec, args.max_legitimate_train)
    fixed = dict(n_estimators=1500, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=1.0,
                 min_child_weight=0.1, reg_lambda=1.0, max_delta_step=2.0,
                 random_state=RANDOM_SEED, n_jobs=args.jobs, verbosity=-1, metric="average_precision")
    meta = {"data_version": args.data_version, "created_at": datetime.now(timezone.utc).isoformat()}
    metrics = {}
    top_shap = []
    for group, columns in groups.items():
        print(f"Training {group} ({len(columns)} features)", flush=True)
        results, model = repeat_case(columns, frames, fixed)
        metrics[group] = results
        print(f"  test AP={results['test_ap']:.5f} (sd {results['test_ap_sd']:.5f}); "
              f"iterations={results['best_iterations']}", flush=True)
        if group == "D_full_no_balance":
            top_shap = tree_shap(model, frames["test"][columns],
                                outputs / "figures/m5_06_ablation_shap_no_balance.png", args.data_version)
        del model

    report = {
        **meta, "fixed_lightgbm_parameters": fixed,
        "training_note": ("Five draws per configuration: all frauds plus 20 random legitimate rows each. The same "
                          "draws are used for every configuration. The number of trees comes from the last days of "
                          "train. Values are means, *_sd is the spread over draws."),
        "seeds": list(SEEDS),
        "evaluation_note": "Thresholds selected on validation. Test recall ranks raw model scores and breaks ties by original file order.",
        "source_files": ["artifacts/feature_spec.json", *SPLITS.values()],
        "counts": counts, "configurations": metrics, "configuration_d_top_shap": top_shap,
    }
    (outputs / f"ablation_{args.data_version}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (outputs / "feature_selection.json").write_text(
        json.dumps({**meta, "sources": ["artifacts/feature_spec.json", "docs/feature_leakage_checklist.md"],
                    "features": audit}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
