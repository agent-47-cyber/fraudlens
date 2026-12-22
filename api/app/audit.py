"""SQLite audit log for human analyst Approve / Block decisions."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class AuditStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    action TEXT NOT NULL CHECK (action IN ('approve', 'block')),
                    analyst TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    model_score REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_decisions(case_id, id DESC)"
            )
            conn.commit()

    def record_decision(
        self,
        case_id: str,
        action: str,
        analyst: str,
        note: str,
        model_score: float,
    ) -> dict[str, Any]:
        if action not in {"approve", "block"}:
            raise ValueError(f"Invalid decision action: {action}")
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_decisions (case_id, action, analyst, note, model_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (case_id, action, analyst, note, float(model_score), created_at),
            )
            row_id = int(cur.lastrowid)
            conn.commit()
        return {
            "id": row_id,
            "case_id": case_id,
            "action": action,
            "analyst": analyst,
            "note": note,
            "model_score": float(model_score),
            "created_at": created_at,
        }

    def list_decisions(self, case_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._lock, self._connect() as conn:
            if case_id:
                rows = conn.execute(
                    """
                    SELECT id, case_id, action, analyst, note, model_score, created_at
                    FROM audit_decisions
                    WHERE case_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (case_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, case_id, action, analyst, note, model_score, created_at
                    FROM audit_decisions
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [dict(r) for r in rows]
