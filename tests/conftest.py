"""Deterministic pytest fixtures for VoiceBench."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database.db import DatabaseManager
from backend.main import create_app
from backend.models.schemas import ConversationTrace, EventType, TraceEvent


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(db_path=tmp_path / "test_voicebench.db")
    db.init_db()
    return db


@pytest.fixture()
def client(temp_db: DatabaseManager) -> TestClient:
    app = create_app(db=temp_db, auto_seed=False)
    with TestClient(app) as tc:
        yield tc


def make_trace(
    call_id: str = "test_call_1",
    version: str = "v1.0.0",
    lang: str = "en",
    events: list[TraceEvent] | None = None,
    **kwargs: Any,
) -> ConversationTrace:
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    default_events = [
        TraceEvent(
            event_id=f"{call_id}_1",
            event_type=EventType.CALL_STARTED,
            timestamp=t0,
            duration_ms=0.0,
            provider="twilio",
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_2",
            event_type=EventType.SPEECH_DETECTED,
            timestamp=t0 + timedelta(milliseconds=300),
            duration_ms=1000.0,
            provider="vad",
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_3",
            event_type=EventType.STT_COMPLETED,
            timestamp=t0 + timedelta(milliseconds=600),
            duration_ms=300.0,
            provider="stt",
            output_text="Book an appointment for tomorrow",
            metadata={"extracted_fields": {"intent": "book_appointment"}},
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_4",
            event_type=EventType.LLM_STARTED,
            timestamp=t0 + timedelta(milliseconds=620),
            provider="llm",
            metadata={"ttft_ms": 150.0},
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_5",
            event_type=EventType.LLM_COMPLETED,
            timestamp=t0 + timedelta(milliseconds=1220),
            duration_ms=600.0,
            provider="llm",
            output_text="Your appointment is booked for tomorrow.",
            metadata={"ttft_ms": 150.0, "task_outcome": "booked", "conversation_state": "closed"},
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_6",
            event_type=EventType.TTS_STARTED,
            timestamp=t0 + timedelta(milliseconds=1240),
            provider="tts",
            metadata={"ttfa_ms": 110.0},
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_7",
            event_type=EventType.TTS_COMPLETED,
            timestamp=t0 + timedelta(milliseconds=1590),
            duration_ms=350.0,
            provider="tts",
            metadata={"ttfa_ms": 110.0},
            status="ok",
        ),
        TraceEvent(
            event_id=f"{call_id}_8",
            event_type=EventType.CALL_ENDED,
            timestamp=t0 + timedelta(milliseconds=2000),
            provider="twilio",
            status="ok",
        ),
    ]
    return ConversationTrace(
        call_id=call_id,
        session_id=f"sess_{call_id}",
        timestamp=t0,
        conversation_language=lang,
        agent_version=version,
        events=events if events is not None else default_events,
        **kwargs,
    )
