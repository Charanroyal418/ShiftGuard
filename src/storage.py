"""SQLite persistence layer for ShiftGuard predictions, experiment runs, and activity logs."""

from contextlib import contextmanager
import json
import os
import sqlite3
import threading


class ShiftGuardStorage:
    """Thread-safe SQLite store for research session history and settings."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS activity_logs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    time TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    def save_prediction(self, pred: dict):
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO predictions (id, timestamp, model, status, payload_json) VALUES (?, ?, ?, ?, ?)",
                (pred["id"], pred["timestamp"], pred["model"], pred["status"], json.dumps(pred)),
            )

    def load_predictions(self, limit: int = 25) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM predictions ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def save_experiment(self, job: dict):
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO experiments (job_id, created_at, model, dataset, status, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (job["job_id"], job["created_at"], job["model"], job["dataset"], job["status"], json.dumps(job)),
            )

    def load_experiments(self, limit: int = 30) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM experiments ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def append_activity(self, time_str: str, kind: str, message: str):
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_logs (time, kind, message) VALUES (?, ?, ?)",
                (time_str, kind, message),
            )

    def load_activity(self, limit: int = 40) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT time, kind as type, message FROM activity_logs ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def save_settings(self, settings: dict):
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value_json) VALUES ('app_settings', ?)",
                (json.dumps(settings),),
            )

    def load_settings(self) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM settings WHERE key='app_settings'"
            ).fetchone()
        return json.loads(row["value_json"]) if row else None

    def clear_history(self):
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM predictions")
            conn.execute("DELETE FROM experiments")
            conn.execute("DELETE FROM activity_logs")
