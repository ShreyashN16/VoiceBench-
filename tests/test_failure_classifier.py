"""Unit tests for rule-based failure classifier."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.evaluator.failure_classifier import classify_failures
from backend.evaluator.latency import analyze_call_latency
from backend.models.schemas import EventType, TraceEvent
from backend.services.trace_reconstructor import reconstruct_timeline
from tests.conftest import make_trace


def test_detect_stt_mismatch_and_incomplete_task() -> None:
    trace = make_trace("f_wer", expected_outcome="booked")
    tl = reconstruct_timeline(trace)
    lat = analyze_call_latency(tl)
    failures = classify_failures(trace, tl, lat, wer=0.5, task_completed=False)
    cats = {f.category for f in failures}
    assert "STT transcription mismatch" in cats
    assert "Incomplete task" in cats


def test_detect_llm_timeout_and_tts_failure() -> None:
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    events = [
        TraceEvent(event_id="1", event_type=EventType.CALL_STARTED, timestamp=t0, status="ok"),
        TraceEvent(
            event_id="2",
            event_type=EventType.LLM_COMPLETED,
            timestamp=t0 + timedelta(seconds=5),
            duration_ms=5000.0,
            provider="openai",
            status="timeout",
        ),
        TraceEvent(
            event_id="3",
            event_type=EventType.TTS_COMPLETED,
            timestamp=t0 + timedelta(seconds=6),
            duration_ms=2000.0,
            provider="cartesia",
            status="error",
        ),
        TraceEvent(
            event_id="4",
            event_type=EventType.CALL_ENDED,
            timestamp=t0 + timedelta(seconds=7),
            metadata={"end_reason": "unexpected_disconnect"},
            status="error",
        ),
    ]
    trace = make_trace("f_timeouts", events=events)
    tl = reconstruct_timeline(trace)
    lat = analyze_call_latency(tl)
    failures = classify_failures(trace, tl, lat)
    cats = {f.category for f in failures}
    assert "LLM timeout" in cats
    assert "TTS failure" in cats
    assert "Excessive latency" in cats
    assert "Conversation ended unexpectedly" in cats


def test_detect_missing_audio_completion_and_missing_llm() -> None:
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    events = [
        TraceEvent(event_id="1", event_type=EventType.CALL_STARTED, timestamp=t0, status="ok"),
        TraceEvent(event_id="2", event_type=EventType.LLM_STARTED, timestamp=t0 + timedelta(ms=100) if False else t0 + timedelta(milliseconds=100), status="ok"),
        TraceEvent(event_id="3", event_type=EventType.TTS_STARTED, timestamp=t0 + timedelta(milliseconds=200), status="ok"),
    ]
    trace = make_trace("f_missing", events=events)
    tl = reconstruct_timeline(trace)
    lat = analyze_call_latency(tl)
    failures = classify_failures(trace, tl, lat)
    cats = {f.category for f in failures}
    assert "Missing LLM response" in cats
    assert "Missing audio completion" in cats
    assert "Conversation ended unexpectedly" in cats
    unexpected = [f for f in failures if f.category == "Conversation ended unexpectedly"][0]
    assert unexpected.confidence == "possible"
