"""SQLite operational store for real-time scored transactions & analyst review queue."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


from src.config import COST_CONFIG


DEFAULT_DB_PATH = "data/runtime/fraud_ops.db"
# Same rules as src/ops/queue_sim.py. Ties follow arrival order. "newest" is for history lists.
QUEUE_ORDERS = {
    "fifo": "created_at ASC",
    "prob": "calibrated_prob DESC, created_at ASC",
    "expected_loss": f"(expected_dollar_risk + calibrated_prob * {COST_CONFIG.chargeback_fee_usd}) DESC, created_at ASC",
    "newest": "created_at DESC",
}
QUEUE_ORDERS["net_value"] = QUEUE_ORDERS["expected_loss"]  # the same order, see docs/ops_capacity.md


class FraudOpsStore:
    """Thread-safe lightweight SQLite store for review queue & analyst dispositions."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = Path(db_path or os.environ.get("FRAUD_DB_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    tx_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    tx_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    channel TEXT NOT NULL,
                    calibrated_prob REAL NOT NULL,
                    decision TEXT NOT NULL,
                    expected_dollar_risk REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    top_risk_factors_json TEXT NOT NULL,
                    comparison_scores_json TEXT NOT NULL,
                    disposition TEXT NOT NULL,
                    analyst_note TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_decision_risk "
                "ON transactions (decision, expected_dollar_risk DESC)"
            )
            conn.commit()

    def insert_transaction(
        self,
        tx_id: str,
        model_name: str,
        payload: Dict[str, Any],
        calibrated_prob: float,
        decision: str,
        expected_dollar_risk: float,
        top_risk_factors: List[Dict[str, Any]],
        comparison_scores: Dict[str, float],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        disposition = "PENDING" if decision == "MANUAL_REVIEW" else "AUTO_RESOLVED"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO transactions (
                    tx_id, created_at, model_name, tx_type, amount, channel,
                    calibrated_prob, decision, expected_dollar_risk,
                    payload_json, top_risk_factors_json, comparison_scores_json,
                    disposition, analyst_note, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', NULL)
                """,
                (
                    tx_id,
                    now,
                    model_name,
                    str(payload.get("type", "")),
                    float(payload.get("amount", 0.0)),
                    str(payload.get("channel", "")),
                    float(calibrated_prob),
                    decision,
                    float(expected_dollar_risk),
                    json.dumps(payload),
                    json.dumps(top_risk_factors),
                    json.dumps(comparison_scores),
                    disposition,
                ),
            )
            conn.commit()

    def list_queue(
        self,
        decision: Optional[str] = "MANUAL_REVIEW",
        disposition: Optional[str] = None,
        limit: int = 100,
        order: str = "fifo",
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if decision and decision != "ALL":
            clauses.append("decision = ?")
            params.append(decision)
        if disposition and disposition != "ALL":
            clauses.append("disposition = ?")
            params.append(disposition)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM transactions {where_sql} ORDER BY {QUEUE_ORDERS[order]}, tx_id ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        items = []
        for r in rows:
            items.append({
                "tx_id": r["tx_id"],
                "created_at": r["created_at"],
                "model_name": r["model_name"],
                "amount": float(r["amount"]),
                "tx_type": r["tx_type"],
                "channel": r["channel"],
                "calibrated_prob": float(r["calibrated_prob"]),
                "decision": r["decision"],
                "expected_dollar_risk": float(r["expected_dollar_risk"]),
                "disposition": r["disposition"],
                "analyst_note": r["analyst_note"],
                "reviewed_at": r["reviewed_at"],
                "payload": json.loads(r["payload_json"]),
                "top_risk_factors": json.loads(r["top_risk_factors_json"]),
                "comparison_scores": json.loads(r["comparison_scores_json"]),
            })
        return items

    def update_disposition(
        self, tx_id: str, disposition: str, analyst_note: str = ""
    ) -> Optional[Dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE transactions
                SET disposition = ?, analyst_note = ?, reviewed_at = ?
                WHERE tx_id = ?
                """,
                (disposition, analyst_note, now, tx_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM transactions WHERE tx_id = ?", (tx_id,)).fetchone()
        return {
            "tx_id": row["tx_id"],
            "created_at": row["created_at"],
            "model_name": row["model_name"],
            "amount": float(row["amount"]),
            "tx_type": row["tx_type"],
            "channel": row["channel"],
            "calibrated_prob": float(row["calibrated_prob"]),
            "decision": row["decision"],
            "expected_dollar_risk": float(row["expected_dollar_risk"]),
            "disposition": row["disposition"],
            "analyst_note": row["analyst_note"],
            "reviewed_at": row["reviewed_at"],
            "payload": json.loads(row["payload_json"]),
            "top_risk_factors": json.loads(row["top_risk_factors_json"]),
            "comparison_scores": json.loads(row["comparison_scores_json"]),
        }

    def backdate(self, tx_id: str, minutes_ago: float) -> None:
        """Demo helper: stagger a simulated transaction's arrival time so queue ages look realistic."""
        ts = (datetime.now(timezone.utc) - timedelta(minutes=float(minutes_ago))).isoformat()
        with self._connect() as conn:
            conn.execute("UPDATE transactions SET created_at = ? WHERE tx_id = ?", (ts, tx_id))
            conn.commit()

    def reset(self) -> int:
        """Delete every logged transaction (demo reset). Returns number of deleted rows."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM transactions")
            conn.commit()
            return int(cur.rowcount)

    def count_transactions(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM transactions").fetchone()
        return int(row["cnt"])

    def get_ops_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scored,
                    SUM(CASE WHEN decision = 'AUTO_APPROVE' THEN 1 ELSE 0 END) AS auto_approve_count,
                    SUM(CASE WHEN decision = 'MANUAL_REVIEW' THEN 1 ELSE 0 END) AS manual_review_count,
                    SUM(CASE WHEN decision = 'AUTO_BLOCK' THEN 1 ELSE 0 END) AS auto_block_count,
                    SUM(CASE WHEN disposition = 'PENDING' THEN 1 ELSE 0 END) AS pending_review_count,
                    SUM(CASE WHEN disposition = 'CONFIRMED_FRAUD' THEN 1 ELSE 0 END) AS confirmed_fraud_count,
                    SUM(CASE WHEN disposition = 'FALSE_POSITIVE' THEN 1 ELSE 0 END) AS false_positive_count,
                    COALESCE(SUM(CASE WHEN disposition = 'PENDING' THEN amount ELSE 0 END), 0.0) AS pending_exposure_usd,
                    COALESCE(SUM(CASE WHEN disposition = 'CONFIRMED_FRAUD' THEN amount ELSE 0 END), 0.0) AS confirmed_fraud_usd,
                    COALESCE(SUM(CASE WHEN disposition = 'FALSE_POSITIVE' THEN amount ELSE 0 END), 0.0) AS released_legit_usd,
                    COALESCE(SUM(CASE WHEN decision = 'AUTO_BLOCK' THEN amount ELSE 0 END), 0.0) AS auto_blocked_usd,
                    MIN(CASE WHEN disposition = 'PENDING' THEN created_at END) AS oldest_pending_at
                FROM transactions
                """
            ).fetchone()

        total = int(row["total_scored"] or 0)
        approve = int(row["auto_approve_count"] or 0)
        review = int(row["manual_review_count"] or 0)
        block = int(row["auto_block_count"] or 0)
        pending = int(row["pending_review_count"] or 0)
        conf_fraud = int(row["confirmed_fraud_count"] or 0)
        fp = int(row["false_positive_count"] or 0)
        reviewed_done = conf_fraud + fp
        return {
            "total_scored": total,
            "auto_approve_count": approve,
            "manual_review_count": review,
            "auto_block_count": block,
            "pending_review_count": pending,
            "confirmed_fraud_count": conf_fraud,
            "false_positive_count": fp,
            "review_rate_pct": round(100.0 * review / max(1, total), 2),
            "auto_block_rate_pct": round(100.0 * block / max(1, total), 2),
            "reviewed_precision_pct": round(100.0 * conf_fraud / max(1, reviewed_done), 2)
            if reviewed_done > 0
            else 0.0,
            "pending_exposure_usd": round(float(row["pending_exposure_usd"] or 0.0), 2),
            "confirmed_fraud_usd": round(float(row["confirmed_fraud_usd"] or 0.0), 2),
            "released_legit_usd": round(float(row["released_legit_usd"] or 0.0), 2),
            "auto_blocked_usd": round(float(row["auto_blocked_usd"] or 0.0), 2),
            "oldest_pending_at": row["oldest_pending_at"],
        }
