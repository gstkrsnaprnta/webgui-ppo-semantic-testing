"""SQLite bootstrap and connection management."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL
);

INSERT OR IGNORE INTO schema_version (version, applied_at)
VALUES (1, CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS targets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  base_url TEXT NOT NULL,
  config_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  target_id TEXT NOT NULL,
  variant TEXT NOT NULL,
  seed INTEGER NOT NULL,
  status TEXT NOT NULL,
  artifacts_dir TEXT NOT NULL,
  config_json TEXT NOT NULL,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  FOREIGN KEY(target_id) REFERENCES targets(id)
);

CREATE TABLE IF NOT EXISTS states (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  url TEXT,
  title TEXT,
  fingerprint TEXT NOT NULL,
  features_json TEXT NOT NULL,
  screenshot_path TEXT,
  dom_path TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS actions (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  action_type TEXT NOT NULL,
  element_uid TEXT,
  params_json TEXT,
  source TEXT NOT NULL,
  success INTEGER NOT NULL,
  latency_ms INTEGER,
  reward REAL NOT NULL,
  error_type TEXT,
  error_message TEXT
);

CREATE TABLE IF NOT EXISTS stagnation_events (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  repeated_ratio REAL NOT NULL,
  failed_action_ratio REAL NOT NULL,
  reason_json TEXT NOT NULL,
  confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_calls (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  provider TEXT NOT NULL,
  model_name TEXT,
  request_json TEXT NOT NULL,
  response_json TEXT,
  parsed_ok INTEGER NOT NULL,
  latency_ms INTEGER,
  token_usage_json TEXT
);

CREATE TABLE IF NOT EXISTS failures (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  episode_no INTEGER NOT NULL,
  step_no INTEGER NOT NULL,
  failure_class TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  message TEXT,
  stack_top TEXT,
  screenshot_path TEXT,
  dom_path TEXT,
  dedup_group TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  step_no INTEGER NOT NULL,
  path TEXT NOT NULL,
  meta_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_target_id ON runs(target_id);
CREATE INDEX IF NOT EXISTS idx_states_run_step ON states(run_id, episode_no, step_no);
CREATE INDEX IF NOT EXISTS idx_actions_run_step ON actions(run_id, episode_no, step_no);
CREATE INDEX IF NOT EXISTS idx_failures_run_step ON failures(run_id, episode_no, step_no);
"""


class Database:
    """Thin SQLite wrapper tuned for local research runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._connection: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        """Create or reuse the SQLite connection."""

        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(self.path, check_same_thread=False)
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON;")
            self._connection.execute("PRAGMA journal_mode = WAL;")
            self._connection.execute("PRAGMA synchronous = NORMAL;")
        return self._connection

    def initialize(self) -> None:
        """Create the database schema if it does not already exist."""

        connection = self.connect()
        connection.executescript(SCHEMA_SQL)
        connection.commit()

    def execute(self, sql: str, parameters: tuple[object, ...] = ()) -> sqlite3.Cursor:
        cursor = self.connect().execute(sql, parameters)
        self.connect().commit()
        return cursor

    def fetchone(self, sql: str, parameters: tuple[object, ...] = ()) -> sqlite3.Row | None:
        cursor = self.connect().execute(sql, parameters)
        return cursor.fetchone()

    def fetchall(self, sql: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        cursor = self.connect().execute(sql, parameters)
        return list(cursor.fetchall())

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "Database":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
