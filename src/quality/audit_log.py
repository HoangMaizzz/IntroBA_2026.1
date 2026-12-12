"""Cleaning audit log: one row per cleaning step, with before/after counts."""
import csv
import os
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

COLUMNS = [
    "step_id", "issue", "dimension", "rule", "rows_affected",
    "rows_before", "rows_after", "fraud_rate_before", "fraud_rate_after",
    "fraud_amount_before", "fraud_amount_after", "approved_by", "date",
    "commit", "data_version",
]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class AuditLog:
    def __init__(self, data_version: str = "v1", approved_by: str | None = None):
        self.data_version = data_version
        self.approved_by = approved_by or os.environ.get("AUDIT_APPROVED_BY", "P1 (DE)")
        self.commit = _git_commit()
        self.date = date.today().isoformat()
        self.rows: list[dict] = []

    @staticmethod
    def snapshot(data) -> dict:
        """rows, fraud rate and fraud amount of a DataFrame or an iterable of DataFrames."""
        frames = [data] if isinstance(data, pd.DataFrame) else list(data)
        rows = sum(len(f) for f in frames)
        fraud = sum(int((f["isFraud"] == 1).sum()) for f in frames)
        fraud_amt = float(sum(f.loc[f["isFraud"] == 1, "amount"].sum() for f in frames))
        return {"rows": rows, "fraud_rate": fraud / rows if rows else 0.0, "fraud_amount": fraud_amt}

    def add(self, step_id, issue, dimension, rule, rows_affected, before: dict, after: dict) -> None:
        self.rows.append({
            "step_id": step_id, "issue": issue, "dimension": dimension, "rule": rule,
            "rows_affected": int(rows_affected),
            "rows_before": before["rows"], "rows_after": after["rows"],
            "fraud_rate_before": round(before["fraud_rate"], 8),
            "fraud_rate_after": round(after["fraud_rate"], 8),
            "fraud_amount_before": round(before["fraud_amount"], 2),
            "fraud_amount_after": round(after["fraud_amount"], 2),
            "approved_by": self.approved_by, "date": self.date,
            "commit": self.commit, "data_version": self.data_version,
        })

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(self.rows)
        print(f"[audit] Wrote {len(self.rows)} audit rows to {path}")