from __future__ import annotations

import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class FLStore:
    """SQLite WAL storage for FedAvg experiments, per-round convergence metrics, and coordinator events."""

    def __init__(self, data_dir: str) -> None:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        self.db_path = os.path.join(data_dir, "federated_runs.db")
        self._lock = Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA foreign_keys=ON;
                PRAGMA busy_timeout=5000;

                CREATE TABLE IF NOT EXISTS federated_runs (
                    id TEXT PRIMARY KEY,
                    num_nodes INTEGER NOT NULL,
                    rounds INTEGER NOT NULL,
                    dp_noise REAL NOT NULL,
                    final_loss REAL NOT NULL,
                    final_accuracy REAL NOT NULL,
                    weights_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_fl_created ON federated_runs(created_at DESC);

                CREATE TABLE IF NOT EXISTS fl_audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def ping(self) -> None:
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()

    def save_run(self, entry: dict[str, Any]) -> dict[str, Any]:
        rid = "fed-" + secrets.token_hex(6)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO federated_runs (
                    id, num_nodes, rounds, dp_noise, final_loss, final_accuracy, weights_json, history_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    int(entry["num_nodes"]),
                    int(entry["rounds"]),
                    float(entry["dp_noise"]),
                    float(entry["final_loss"]),
                    float(entry["final_accuracy"]),
                    json.dumps(entry["global_weights"]),
                    json.dumps(entry["round_history"]),
                    now,
                ),
            )
            self._conn.commit()
        return {**entry, "id": rid, "created_at": now}

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM federated_runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["global_weights"] = json.loads(d.pop("weights_json"))
                d["round_history"] = json.loads(d.pop("history_json"))
                out.append(d)
            return out

    def record_event(self, actor: str, action: str, detail: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO fl_audit_events (actor, action, detail, created_at) VALUES (?, ?, ?, ?)",
                (actor, action, detail, datetime.now(timezone.utc).isoformat()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
