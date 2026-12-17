"""Unit tests for JSON/JSONL trace ingestion, validation, deduplication, and reconstruction."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from backend.database.db import DatabaseManager
from backend.models.schemas import EventType, TraceEvent
from backend.services.ingestion import ingest_traces_from_text, parse_trace_payload
from backend.services.trace_reconstructor import reconstruct_timeline
from tests.conftest import make_trace


def test_parse_json_and_jsonl(temp_db: DatabaseManager) -> None:
    t1 = make_trace("c_json_1").model_dump(mode="json")
    t2 = make_trace("c_json_2").model_dump(mode="json")

    jsonl = json.dumps(t1) + "\n" + json.dumps(t2)
    res = ingest_traces_from_text(jsonl, temp_db)
    assert res.ingested_count == 2
    assert res.rejected_count == 0
    assert res.skipped_duplicate_count == 0

    # Re-ingesting same traces must skip duplicates cleanly
    res_dup = ingest_traces_from_text(jsonl, temp_db)
    assert res_dup.ingested_count == 0
    assert res_dup.skipped_duplicate_count == 2


def test_reject_malformed_and_empty_payloads() -> None:
    valid, errors = parse_trace_payload("")
    assert len(valid) == 0
    assert len(errors) == 1

    bad_jsonl = '{"call_id": "bad_1"}\n{not valid json'
    valid2, errors2 = parse_trace_payload(bad_jsonl)
    assert len(valid2) == 0
    assert len(errors2) == 2


def test_reconstruct_out_of_order_and_duplicates() -> None:
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    ev1 = TraceEvent(event_id="e1", event_type=EventType.CALL_STARTED, timestamp=t0, status="ok")
    ev2 = TraceEvent(
        event_id="e2",
        event_type=EventType.STT_COMPLETED,
        timestamp=t0 + timedelta(milliseconds=500),
        duration_ms=None,  # Missing duration must remain None
        output_text="hello",
        status="ok",
    )
    ev3 = TraceEvent(
        event_id="e3",
        event_type=EventType.SPEECH_DETECTED,
        timestamp=t0 + timedelta(milliseconds=200),  # Out of order
        status="ok",
    )
    ev2_dup = TraceEvent(
        event_id="e2",  # Duplicate event_id
        event_type=EventType.STT_COMPLETED,
        timestamp=t0 + timedelta(milliseconds=500),
        output_text="hello",
        status="ok",
    )

    trace = make_trace("c_anom", events=[ev1, ev2, ev3, ev2_dup])
    tl = reconstruct_timeline(trace)

    anom_types = {a.anomaly_type for a in tl.anomalies}
    assert "duplicate_event" in anom_types
    assert "out_of_order_event" in anom_types
    assert "missing_event" in anom_types  # missing call_ended
    assert tl.ordered_events[1].event_id == "e3"
    assert tl.turns[0].stt_duration_ms is None  # Never invented!
