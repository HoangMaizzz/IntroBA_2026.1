"""Run the synthetic-only test-window check and fingerprint its data inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from openpyxl import load_workbook
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import RANDOM_SEED
from src.data.generate_synthetic import MULTI_COLS, P, V1_BASELINE_AUC

CATEGORIES = ("browser_family", "channel", "billing_country", "shipping_country", "ip_country")
SPLITS = ("train", "val", "test_in_regime", "oot_drift_stream")
SOURCE = "https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset"


def score_leakage(frame, train_legit_limit=250_000, seed=RANDOM_SEED):
    """Fit on steps <= 340. Retain the natural prevalence in test steps 341–400."""
    train = frame.loc[frame["step"] <= 340]
    test = frame.loc[frame["step"].between(341, 400)]
    original_legit = train.loc[train["isFraud"] == 0]
    fraud = train.loc[train["isFraud"] == 1]
    if train_legit_limit is not None and train_legit_limit < len(original_legit):
        train = pd.concat([
            fraud, original_legit.sample(n=train_legit_limit, random_state=seed),
        ])
    y_train, y_test = train["isFraud"], test["isFraud"].to_numpy()
    if set(y_train.unique()) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Training and test windows must both contain fraud and genuine rows.")
    x_train, x_test = train[MULTI_COLS].copy(), test[MULTI_COLS].copy()
    for name in CATEGORIES:
        levels = sorted(x_train[name].dropna().unique())
        codes = {label: index for index, label in enumerate(levels)}
        for x in (x_train, x_test):
            x[name] = x[name].map(codes)
    model = HistGradientBoostingClassifier(max_iter=300, random_state=seed)
    scores = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
    top_n = (len(y_test) + 19) // 20
    top_indices = np.argsort(-scores, kind="stable")[:top_n]
    return {
        "columns": list(MULTI_COLS),
        "train_step_max": 340,
        "test_step_min": 341,
        "test_step_max": 400,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_fraud_rows": len(fraud),
        "train_legit_sampling_rate": (len(train) - len(fraud)) / len(original_legit),
        "test_legit_sampling_rate": 1.0,
        "test_fraud_rate": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "recall_at_5pct": float(y_test[top_indices].sum() / y_test.sum()),
        "baseline": {"v1_roc_auc": V1_BASELINE_AUC,
                     "method_note": "Historical team figure; v1 was not rerun on this test window."},
    }


def manifest_entry(path, root):
    """Hash the actual file and count fraud while reading only the label column."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    parquet = pq.ParquetFile(path)
    fraud_count = sum(
        pc.sum(pc.equal(batch.column(0), 1)).as_py() or 0
        for batch in parquet.iter_batches(columns=["isFraud"])
    )
    return {
        "path": path.relative_to(root).as_posix(),
        "rows": parquet.metadata.num_rows,
        "fraud_count": fraud_count,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
    }


def update_dictionary(path):
    """Refresh the parameter sheet from the generator's parameter table."""
    book = load_workbook(path)
    if "Synthetic_Parameters" in book:
        del book["Synthetic_Parameters"]
    sheet = book.create_sheet("Synthetic_Parameters")
    sheet.append(["Parameter", "Base or validation setting", "Fraud event setting", "Source", "Reason"])
    for name, (value, source, reason) in P.items():
        event_setting = name.startswith(("fraud_", "ato_", "mule_", "velocity_"))
        setting = json.dumps(value)
        sheet.append([name, None if event_setting else setting,
                      setting if event_setting else None, source, reason])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column, width in zip("ABCDE", (38, 29, 24, 20, 94), strict=True):
        sheet.column_dimensions[column].width = width
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-version", default=os.environ.get("DATA_VERSION", "v2"))
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("FRAUD_OUT_ROOT", ".")))
    parser.add_argument("--out-root", type=Path, default=Path("."))
    parser.add_argument("--train-legit-limit", type=int, default=250_000)
    parser.add_argument("--data-git-commit", default="HEAD",
                        help="Commit used to produce the input Parquets")
    args = parser.parse_args()
    if args.train_legit_limit < 1:
        parser.error("--train-legit-limit must be positive")
    if args.data_version not in ("v1", "v2"):
        parser.error("--data-version must be v1 or v2")
    version_dir = "" if args.data_version == "v1" else args.data_version
    enriched = args.data_root / "data" / "synthetic" / version_dir / "paysim_enriched.parquet"
    processed = args.data_root / "data" / "processed" / version_dir
    inputs = [enriched, *(processed / f"{split}_{kind}.parquet"
                           for split in SPLITS for kind in ("clean", "features"))]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        parser.exit(1, "Missing required data files:\n" + "\n".join(missing) + "\n")

    reports = args.out_root / "reports"
    summary_path = args.data_root / "reports" / "synthetic_generation_summary.json"
    if not summary_path.is_file():
        parser.exit(1, f"Missing generator summary: {summary_path}\n")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("data_version") != args.data_version:
        parser.exit(1, f"Generator summary does not match {args.data_version}: {summary_path}\n")
    commit = subprocess.check_output(["git", "rev-parse", f"{args.data_git_commit}^{{commit}}"], text=True).strip()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = {"data_version": args.data_version, "created_at": created_at}
    frame = pd.read_parquet(enriched, columns=["step", "isFraud", *MULTI_COLS],
                            filters=[("step", "<=", 400)])
    result = score_leakage(frame, args.train_legit_limit)
    del frame
    manifest = {**common, "source": SOURCE, "git_commit": commit, "seed": RANDOM_SEED,
                "files": [manifest_entry(path, args.data_root) for path in inputs]}
    summary.update(common)
    generator_validation = summary.get("validation", {}).get("multivariate", {})
    summary.setdefault("synthetic_only_multivariate", {})["test_341_400"] = result
    reports.mkdir(parents=True, exist_ok=True)
    payloads = {
        "leakage_multivariate.json": {**common, "synthetic_only_multivariate": result,
                                      "generator_validation": generator_validation},
        "data_manifest.json": manifest,
        summary_path.name: summary,
    }
    for name, payload in payloads.items():
        (reports / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    update_dictionary(args.out_root / "docs" / "data_dictionary.xlsx")
    print(f"Synthetic-only test ROC-AUC = {result['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
