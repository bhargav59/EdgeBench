"""SQLite persistence layer for EdgeBench runs, requests, and telemetry."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from edgebench.models import BenchmarkRun, EvalResult, RequestRecord, TelemetrySample

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at_utc TEXT NOT NULL,
    backend TEXT NOT NULL,
    backend_version TEXT,
    model TEXT NOT NULL,
    model_digest TEXT,
    quantization_level TEXT,
    host_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    request_index INTEGER NOT NULL,
    concurrency INTEGER NOT NULL,
    is_warmup INTEGER NOT NULL,
    success INTEGER NOT NULL,
    error TEXT,
    ttft_ms REAL,
    tpot_ms REAL,
    total_latency_ms REAL NOT NULL,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    decode_tok_per_s REAL,
    backend_load_ms REAL,
    backend_eval_ms REAL
);

CREATE INDEX IF NOT EXISTS idx_requests_run_stage ON requests(run_id, stage);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    ts_mono_ns INTEGER NOT NULL,
    cpu_percent REAL NOT NULL,
    ram_used_mb REAL NOT NULL,
    ram_available_mb REAL NOT NULL,
    swap_used_mb REAL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run_stage ON telemetry(run_id, stage);

CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    category TEXT NOT NULL,
    passed INTEGER NOT NULL,
    reason TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    response_preview TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results(run_id);
"""


class SQLiteStore:
    """Thread-safe local SQLite store using WAL mode and foreign-key enforcement."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def create_run(self, run: BenchmarkRun) -> None:
        """Insert a top-level benchmark run record."""
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, started_at_utc, backend, backend_version,
                model, model_digest, quantization_level,
                host_json, config_json, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.started_at_utc.isoformat(),
                run.backend,
                run.backend_version,
                run.model,
                run.model_digest,
                run.quantization_level,
                run.host.model_dump_json(),
                run.config_json,
                run.notes,
            ),
        )
        self._conn.commit()

    def insert_requests(self, records: Sequence[RequestRecord]) -> None:
        """Bulk insert request timing records."""
        if not records:
            return
        self._conn.executemany(
            """
            INSERT INTO requests (
                run_id, stage, prompt_id, request_index, concurrency,
                is_warmup, success, error, ttft_ms, tpot_ms,
                total_latency_ms, prompt_tokens, output_tokens,
                decode_tok_per_s, backend_load_ms, backend_eval_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.run_id,
                    r.stage,
                    r.prompt_id,
                    r.request_index,
                    r.concurrency,
                    int(r.is_warmup),
                    int(r.success),
                    r.error,
                    r.ttft_ms,
                    r.tpot_ms,
                    r.total_latency_ms,
                    r.prompt_tokens,
                    r.output_tokens,
                    r.decode_tok_per_s,
                    r.backend_load_ms,
                    r.backend_eval_ms,
                )
                for r in records
            ],
        )
        self._conn.commit()

    def insert_telemetry(self, samples: Sequence[TelemetrySample]) -> None:
        """Bulk insert host telemetry snapshots."""
        if not samples:
            return
        self._conn.executemany(
            """
            INSERT INTO telemetry (
                run_id, stage, ts_mono_ns, cpu_percent,
                ram_used_mb, ram_available_mb, swap_used_mb
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.run_id,
                    s.stage,
                    s.ts_mono_ns,
                    s.cpu_percent,
                    s.ram_used_mb,
                    s.ram_available_mb,
                    s.swap_used_mb,
                )
                for s in samples
            ],
        )
        self._conn.commit()

    def insert_eval_results(self, results: Sequence[EvalResult]) -> None:
        """Bulk insert deterministic micro-evaluation results."""
        if not results:
            return
        self._conn.executemany(
            """
            INSERT INTO eval_results (
                run_id, task_id, category, passed, reason, latency_ms, response_preview
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.run_id,
                    r.task_id,
                    r.category,
                    int(r.passed),
                    r.reason,
                    r.latency_ms,
                    r.response_preview,
                )
                for r in results
            ],
        )
        self._conn.commit()

    def get_run_eval_results(self, run_id: str) -> list[EvalResult]:
        """Fetch all micro-evaluation rows belonging to ``run_id``."""
        rows = self._conn.execute(
            """
            SELECT run_id, task_id, category, passed, reason, latency_ms, response_preview
            FROM eval_results
            WHERE run_id = ?
            ORDER BY id ASC
            """,
            (run_id,),
        ).fetchall()
        return [EvalResult(**{**dict(row), "passed": bool(row["passed"])}) for row in rows]

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent runs ordered newest first."""
        rows = self._conn.execute(
            """
            SELECT r.run_id, r.started_at_utc, r.backend, r.backend_version, r.model,
                   r.model_digest, r.quantization_level, r.host_json, r.config_json, r.notes,
                   COUNT(CASE WHEN req.is_warmup = 0 THEN 1 END) AS measured_requests,
                   SUM(
                       CASE WHEN req.is_warmup = 0 AND req.success = 1 THEN 1 ELSE 0 END
                   ) AS succeeded
            FROM runs r
            LEFT JOIN requests req ON req.run_id = r.run_id
            GROUP BY r.run_id
            ORDER BY r.started_at_utc DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_run_requests(self, run_id: str) -> list[RequestRecord]:
        """Fetch all request records belonging to ``run_id``."""
        rows = self._conn.execute(
            """
            SELECT run_id, stage, prompt_id, request_index, concurrency,
                   is_warmup, success, error, ttft_ms, tpot_ms,
                   total_latency_ms, prompt_tokens, output_tokens,
                   decode_tok_per_s, backend_load_ms, backend_eval_ms
            FROM requests
            WHERE run_id = ?
            ORDER BY id ASC
            """,
            (run_id,),
        ).fetchall()
        return [
            RequestRecord(
                **{
                    **dict(row),
                    "is_warmup": bool(row["is_warmup"]),
                    "success": bool(row["success"]),
                }
            )
            for row in rows
        ]

    def get_run_telemetry(self, run_id: str) -> list[TelemetrySample]:
        """Fetch all telemetry samples belonging to ``run_id``."""
        rows = self._conn.execute(
            """
            SELECT run_id, stage, ts_mono_ns, cpu_percent,
                   ram_used_mb, ram_available_mb, swap_used_mb
            FROM telemetry
            WHERE run_id = ?
            ORDER BY id ASC
            """,
            (run_id,),
        ).fetchall()
        return [TelemetrySample(**dict(row)) for row in rows]
