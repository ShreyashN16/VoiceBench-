"""SQLite persistence layer for VoiceBench."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.config import settings
from backend.models.schemas import (
    AudioSessionRecord,
    ConversationTrace,
    EvaluationResult,
    FailureRecord,
)

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Thread-safe SQLite manager for traces, evaluations, and failures."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not already exist."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    call_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    conversation_language TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    scenario TEXT,
                    is_synthetic INTEGER NOT NULL DEFAULT 1,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE INDEX IF NOT EXISTS idx_traces_version ON traces(agent_version);
                CREATE INDEX IF NOT EXISTS idx_traces_lang ON traces(conversation_language);

                CREATE TABLE IF NOT EXISTS evaluations (
                    call_id TEXT PRIMARY KEY,
                    agent_version TEXT NOT NULL,
                    conversation_language TEXT NOT NULL,
                    wer REAL,
                    cer REAL,
                    field_exact_match_accuracy REAL,
                    required_field_completeness REAL,
                    task_completed INTEGER,
                    task_completion_score REAL,
                    turn_count INTEGER NOT NULL,
                    interruption_count INTEGER NOT NULL,
                    error_count INTEGER NOT NULL,
                    error_rate REAL NOT NULL,
                    end_to_end_ms REAL,
                    evaluation_json TEXT NOT NULL,
                    evaluated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    FOREIGN KEY (call_id) REFERENCES traces(call_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS failures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    affected_event_id TEXT,
                    affected_event_type TEXT,
                    suggested_investigation TEXT NOT NULL,
                    FOREIGN KEY (call_id) REFERENCES traces(call_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_failures_call ON failures(call_id);
                CREATE INDEX IF NOT EXISTS idx_failures_cat ON failures(category);

                CREATE TABLE IF NOT EXISTS audio_sessions (
                    audio_session_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    format TEXT NOT NULL,
                    conversation_language TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    sample_rate_hz INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    acoustic_health_score REAL NOT NULL,
                    wer REAL,
                    cer REAL,
                    hypothesis_transcript TEXT,
                    reference_transcript TEXT,
                    asr_model TEXT,
                    session_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        logger.info("Initialized SQLite database at %s", self.db_path)

    def trace_exists(self, call_id: str) -> bool:
        with self.connection() as conn:
            row = conn.execute("SELECT 1 FROM traces WHERE call_id = ?", (call_id,)).fetchone()
            return row is not None

    def insert_trace_if_new(self, trace: ConversationTrace) -> bool:
        """Insert trace only if call_id does not exist. Returns True if inserted, False if duplicate."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO traces (
                    call_id, session_id, timestamp, conversation_language,
                    agent_version, scenario, is_synthetic, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.call_id,
                    trace.session_id,
                    trace.timestamp.isoformat(),
                    trace.conversation_language,
                    trace.agent_version,
                    trace.scenario,
                    1 if trace.is_synthetic else 0,
                    trace.model_dump_json(),
                ),
            )
            return cursor.rowcount > 0

    def get_trace(self, call_id: str) -> ConversationTrace | None:
        with self.connection() as conn:
            row = conn.execute("SELECT trace_json FROM traces WHERE call_id = ?", (call_id,)).fetchone()
            if not row:
                return None
            return ConversationTrace.model_validate_json(row["trace_json"])

    def list_traces(
        self,
        agent_version: str | None = None,
        language: str | None = None,
        limit: int = 500,
    ) -> list[ConversationTrace]:
        query = "SELECT trace_json FROM traces WHERE 1=1"
        params: list[object] = []
        if agent_version:
            query += " AND agent_version = ?"
            params.append(agent_version)
        if language:
            query += " AND conversation_language = ?"
            params.append(language)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [ConversationTrace.model_validate_json(r["trace_json"]) for r in rows]

    def save_evaluation(self, evaluation: EvaluationResult) -> None:
        """Upsert evaluation and replace failure records for a call_id."""
        with self.connection() as conn:
            task_int = None if evaluation.task_completed is None else (1 if evaluation.task_completed else 0)
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations (
                    call_id, agent_version, conversation_language, wer, cer,
                    field_exact_match_accuracy, required_field_completeness,
                    task_completed, task_completion_score, turn_count,
                    interruption_count, error_count, error_rate,
                    end_to_end_ms, evaluation_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (
                    evaluation.call_id,
                    evaluation.agent_version,
                    evaluation.conversation_language,
                    evaluation.wer,
                    evaluation.cer,
                    evaluation.field_exact_match_accuracy,
                    evaluation.required_field_completeness,
                    task_int,
                    evaluation.task_completion_score,
                    evaluation.turn_count,
                    evaluation.interruption_count,
                    evaluation.error_count,
                    evaluation.error_rate,
                    evaluation.latency.end_to_end_ms,
                    evaluation.model_dump_json(),
                ),
            )
            conn.execute("DELETE FROM failures WHERE call_id = ?", (evaluation.call_id,))
            for f in evaluation.failures:
                conn.execute(
                    """
                    INSERT INTO failures (
                        call_id, category, severity, confidence, evidence,
                        affected_event_id, affected_event_type, suggested_investigation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f.call_id,
                        f.category,
                        f.severity,
                        f.confidence,
                        f.evidence,
                        f.affected_event_id,
                        f.affected_event_type,
                        f.suggested_investigation,
                    ),
                )

    def get_evaluation(self, call_id: str) -> EvaluationResult | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT evaluation_json FROM evaluations WHERE call_id = ?", (call_id,)
            ).fetchone()
            if not row:
                return None
            return EvaluationResult.model_validate_json(row["evaluation_json"])

    def list_evaluations(
        self,
        agent_version: str | None = None,
        language: str | None = None,
    ) -> list[EvaluationResult]:
        query = "SELECT evaluation_json FROM evaluations WHERE 1=1"
        params: list[object] = []
        if agent_version:
            query += " AND agent_version = ?"
            params.append(agent_version)
        if language:
            query += " AND conversation_language = ?"
            params.append(language)
        query += " ORDER BY evaluated_at DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [EvaluationResult.model_validate_json(r["evaluation_json"]) for r in rows]

    def list_failures(
        self,
        category: str | None = None,
        severity: str | None = None,
        call_id: str | None = None,
    ) -> list[FailureRecord]:
        query = "SELECT * FROM failures WHERE 1=1"
        params: list[object] = []
        if category:
            query += " AND category = ?"
            params.append(category)
        if severity:
            query += " AND severity = ?"
            params.append(severity)
        if call_id:
            query += " AND call_id = ?"
            params.append(call_id)
        query += " ORDER BY id DESC"

        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                FailureRecord(
                    call_id=r["call_id"],
                    category=r["category"],
                    severity=r["severity"],
                    confidence=r["confidence"],
                    evidence=r["evidence"],
                    affected_event_id=r["affected_event_id"],
                    affected_event_type=r["affected_event_type"],
                    suggested_investigation=r["suggested_investigation"],
                )
                for r in rows
            ]

    def save_audio_session(self, record: AudioSessionRecord) -> None:
        """Persist an audio analysis session report (without raw audio bytes)."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audio_sessions (
                    audio_session_id, filename, format, conversation_language,
                    agent_version, duration_ms, sample_rate_hz, channels,
                    acoustic_health_score, wer, cer, hypothesis_transcript,
                    reference_transcript, asr_model, session_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audio_session_id,
                    record.filename,
                    record.format,
                    record.conversation_language,
                    record.agent_version,
                    record.duration_ms,
                    record.sample_rate_hz,
                    record.channels,
                    record.acoustic_health_score,
                    record.wer,
                    record.cer,
                    record.hypothesis_transcript,
                    record.reference_transcript,
                    record.asr_model,
                    record.model_dump_json(),
                    record.created_at.isoformat(),
                ),
            )

    def get_audio_session(self, audio_session_id: str) -> AudioSessionRecord | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT session_json FROM audio_sessions WHERE audio_session_id = ?",
                (audio_session_id,),
            ).fetchone()
            if not row:
                return None
            return AudioSessionRecord.model_validate_json(row["session_json"])

    def list_audio_sessions(self, limit: int = 100) -> list[AudioSessionRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT session_json FROM audio_sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [AudioSessionRecord.model_validate_json(r["session_json"]) for r in rows]

    def clear_audio_sessions(self) -> int:
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM audio_sessions")
            return cursor.rowcount

    def delete_trace(self, call_id: str) -> bool:
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM traces WHERE call_id = ?", (call_id,))
            return cursor.rowcount > 0

    def clear_all_traces(self) -> int:
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM traces")
            return cursor.rowcount

    def get_table_counts(self) -> dict[str, int]:
        with self.connection() as conn:
            counts: dict[str, int] = {}
            for table in ("traces", "evaluations", "failures", "audio_sessions"):
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
                counts[table] = int(row["cnt"]) if row else 0
            return counts


default_db = DatabaseManager()
