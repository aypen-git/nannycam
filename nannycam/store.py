"""Alerts, their deliveries and the family's verdicts on them, in one SQLite file."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from nannycam.types import PipelineEvent

FEEDBACK = ("false_alarm", "real")

_COLUMNS = {
    "created_at": "REAL",
    "feedback": "TEXT",
    "feedback_at": "REAL",
    "metadata": "TEXT",
}


class AlertStore:
    """Thread-safe storage. Every call opens and closes its own connection."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS alerts (
                    event_id TEXT PRIMARY KEY, timestamp REAL, tier INTEGER,
                    source TEXT, message TEXT, snapshot_path TEXT, clip_path TEXT,
                    false_alarm INTEGER DEFAULT 0)"""
            )
            have = {row["name"] for row in conn.execute("PRAGMA table_info(alerts)")}
            for name, kind in _COLUMNS.items():
                if name not in have:
                    conn.execute(f"ALTER TABLE alerts ADD COLUMN {name} {kind}")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS deliveries (
                    event_id TEXT, channel TEXT, status TEXT, attempts INTEGER DEFAULT 0,
                    last_error TEXT, updated_at REAL, PRIMARY KEY (event_id, channel))"""
            )
        os.chmod(self.db_path, 0o600)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's own context manager commits but never closes, which leaks a
        # file handle per call in a process meant to run for months.
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=10)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    # -- alerts ------------------------------------------------------------

    def add(self, event: PipelineEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO alerts
                   (event_id, timestamp, tier, source, message, snapshot_path,
                    clip_path, created_at, metadata)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    event.event_id, event.timestamp, int(event.tier), event.source,
                    event.message, event.snapshot_path, event.clip_path, time.time(),
                    json.dumps(event.metadata, default=str),
                ),
            )

    def get(self, event_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM alerts WHERE event_id = ?", (event_id,)
            ).fetchone()
        return dict(row) if row else None

    def recent(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
            failed = {
                r["event_id"]
                for r in conn.execute("SELECT event_id FROM deliveries WHERE status != 'sent'")
            }
        return [dict(r) | {"undelivered": r["event_id"] in failed} for r in rows]

    def set_feedback(self, event_id: str, verdict: str | None) -> bool:
        """Record what the family says it was. Returns False for an unknown alert."""
        if verdict is not None and verdict not in FEEDBACK:
            raise ValueError(f"unknown feedback {verdict!r}")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE alerts SET feedback=?, feedback_at=?, false_alarm=? WHERE event_id=?",
                (verdict, time.time() if verdict else None,
                 int(verdict == "false_alarm"), event_id),
            )
        return cursor.rowcount > 0

    # -- deliveries --------------------------------------------------------

    def record_delivery(
        self, event_id: str, channel: str, status: str, attempts: int, error: str = ""
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO deliveries VALUES (?,?,?,?,?,?)",
                (event_id, channel, status, attempts, error, time.time()),
            )

    def pending_deliveries(self) -> list[dict]:
        """Unsent messages left by a previous run."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT d.channel, d.attempts, a.* FROM deliveries d
                   JOIN alerts a USING (event_id) WHERE d.status = 'pending'
                   ORDER BY a.created_at"""
            ).fetchall()
        return [dict(r) for r in rows]

    # -- retention ---------------------------------------------------------

    def purge(self, older_than_days: float) -> int:
        """Delete old alerts along with their pictures. Returns how many went."""
        cutoff = time.time() - older_than_days * 86_400
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event_id, snapshot_path, clip_path FROM alerts WHERE created_at < ?",
                (cutoff,),
            ).fetchall()
            for row in rows:
                for path in (row["snapshot_path"], row["clip_path"]):
                    if path:
                        Path(path).unlink(missing_ok=True)
                conn.execute("DELETE FROM deliveries WHERE event_id=?", (row["event_id"],))
                conn.execute("DELETE FROM alerts WHERE event_id=?", (row["event_id"],))
        return len(rows)
