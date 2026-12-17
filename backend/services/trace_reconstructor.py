"""Conversation trace reconstruction service.

Handles missing, duplicated, and out-of-order events gracefully without
silently inventing missing timestamps or event durations.
"""

from __future__ import annotations

from datetime import datetime

from backend.models.schemas import (
    ConversationTrace,
    EventType,
    ReconstructedTimeline,
    ReconstructedTurn,
    TimelineAnomaly,
    TraceEvent,
)


def _ts_key(ev: TraceEvent) -> datetime:
    return ev.timestamp


def reconstruct_timeline(trace: ConversationTrace) -> ReconstructedTimeline:
    """Reconstruct ordered events and conversational turns from raw trace events."""
    anomalies: list[TimelineAnomaly] = []
    seen_ids: set[str] = set()
    deduped_events: list[TraceEvent] = []

    # 1. Detect duplicates while preserving first occurrence
    for ev in trace.events:
        if ev.event_id in seen_ids:
            anomalies.append(
                TimelineAnomaly(
                    anomaly_type="duplicate_event",
                    description=f"Duplicate event_id '{ev.event_id}' ({ev.event_type.value}) ignored during reconstruction.",
                    event_id=ev.event_id,
                    event_type=ev.event_type.value,
                )
            )
            continue
        seen_ids.add(ev.event_id)
        deduped_events.append(ev)

    # 2. Detect out-of-order events before sorting by timestamp
    for idx in range(1, len(deduped_events)):
        prev_ev = deduped_events[idx - 1]
        curr_ev = deduped_events[idx]
        if curr_ev.timestamp < prev_ev.timestamp:
            anomalies.append(
                TimelineAnomaly(
                    anomaly_type="out_of_order_event",
                    description=(
                        f"Event '{curr_ev.event_id}' ({curr_ev.event_type.value}) timestamp "
                        f"{curr_ev.timestamp.isoformat()} precedes previous event '{prev_ev.event_id}' "
                        f"({prev_ev.timestamp.isoformat()})."
                    ),
                    event_id=curr_ev.event_id,
                    event_type=curr_ev.event_type.value,
                )
            )

    ordered_events = sorted(deduped_events, key=_ts_key)

    # 3. Check for missing call_started / call_ended
    event_types = [e.event_type for e in ordered_events]
    if EventType.CALL_STARTED not in event_types:
        anomalies.append(
            TimelineAnomaly(
                anomaly_type="missing_event",
                description="Trace is missing a 'call_started' event.",
                event_type=EventType.CALL_STARTED.value,
            )
        )
    if EventType.CALL_ENDED not in event_types:
        anomalies.append(
            TimelineAnomaly(
                anomaly_type="missing_event",
                description="Trace is missing a 'call_ended' event.",
                event_type=EventType.CALL_ENDED.value,
            )
        )

    # 4. Reconstruct turns without inventing missing timestamps or durations
    turns: list[ReconstructedTurn] = []
    current_turn: ReconstructedTurn | None = None
    interruption_count = 0
    error_count = 0
    user_transcripts: list[str] = []
    ai_responses: list[str] = []

    def _start_new_turn(ev: TraceEvent) -> ReconstructedTurn:
        return ReconstructedTurn(
            turn_index=len(turns) + 1,
            start_timestamp=ev.timestamp,
        )

    def _finalize_turn(turn: ReconstructedTurn) -> None:
        # Compute E2E only from actually measured stage durations
        stages = [turn.stt_duration_ms, turn.llm_duration_ms, turn.tts_duration_ms]
        if all(s is not None for s in stages):
            turn.end_to_end_ms = round(sum(float(s) for s in stages if s is not None), 2)
        turns.append(turn)

    for ev in ordered_events:
        if ev.event_type == EventType.USER_INTERRUPTED:
            interruption_count += 1
            if current_turn is not None:
                current_turn.interrupted = True
                current_turn.end_timestamp = ev.timestamp
            continue

        if ev.event_type == EventType.ERROR:
            error_count += 1
            err_msg = ev.output_text or str(ev.metadata.get("error_message", "Pipeline error"))
            if current_turn is not None:
                current_turn.errors.append(err_msg)
                current_turn.end_timestamp = ev.timestamp
            continue

        if ev.event_type in {EventType.SPEECH_DETECTED, EventType.STT_COMPLETED}:
            if ev.event_type == EventType.SPEECH_DETECTED:
                if current_turn is not None and (
                    current_turn.ai_response is not None or current_turn.user_transcript is not None
                ):
                    _finalize_turn(current_turn)
                    current_turn = None
                if current_turn is None:
                    current_turn = _start_new_turn(ev)
            else:
                # STT_COMPLETED
                if current_turn is None or current_turn.user_transcript is not None:
                    if current_turn is not None:
                        _finalize_turn(current_turn)
                    current_turn = _start_new_turn(ev)
                transcript = (ev.output_text or "").strip()
                if transcript:
                    current_turn.user_transcript = transcript
                    user_transcripts.append(transcript)
                if ev.duration_ms is not None:
                    current_turn.stt_duration_ms = float(ev.duration_ms)
                current_turn.end_timestamp = ev.timestamp
                if ev.status.lower() in {"error", "timeout"}:
                    error_count += 1
                    current_turn.errors.append(f"STT {ev.status}")

        elif ev.event_type in {EventType.LLM_STARTED, EventType.LLM_COMPLETED}:
            if current_turn is None:
                current_turn = _start_new_turn(ev)
            ttft = ev.metadata.get("ttft_ms") or ev.metadata.get("time_to_first_token_ms")
            if isinstance(ttft, (int, float)) and not isinstance(ttft, bool):
                current_turn.llm_ttft_ms = float(ttft)
            if ev.event_type == EventType.LLM_COMPLETED:
                resp = (ev.output_text or "").strip()
                if resp:
                    current_turn.ai_response = resp
                    ai_responses.append(resp)
                if ev.duration_ms is not None:
                    current_turn.llm_duration_ms = float(ev.duration_ms)
                current_turn.end_timestamp = ev.timestamp
                if ev.status.lower() in {"error", "timeout"}:
                    error_count += 1
                    current_turn.errors.append(f"LLM {ev.status}")

        elif ev.event_type in {EventType.TTS_STARTED, EventType.TTS_COMPLETED}:
            if current_turn is None:
                current_turn = _start_new_turn(ev)
            ttfa = ev.metadata.get("ttfa_ms") or ev.metadata.get("time_to_first_audio_ms")
            if isinstance(ttfa, (int, float)) and not isinstance(ttfa, bool):
                current_turn.tts_ttfa_ms = float(ttfa)
            if ev.event_type == EventType.TTS_COMPLETED:
                if ev.duration_ms is not None:
                    current_turn.tts_duration_ms = float(ev.duration_ms)
                current_turn.end_timestamp = ev.timestamp
                if ev.status.lower() in {"error", "timeout"}:
                    error_count += 1
                    current_turn.errors.append(f"TTS {ev.status}")

    if current_turn is not None:
        _finalize_turn(current_turn)

    # Check for missing stage pairs (e.g. llm_started without llm_completed)
    has_llm_start = any(e.event_type == EventType.LLM_STARTED for e in ordered_events)
    has_llm_done = any(e.event_type == EventType.LLM_COMPLETED for e in ordered_events)
    if has_llm_start and not has_llm_done:
        anomalies.append(
            TimelineAnomaly(
                anomaly_type="missing_event",
                description="Found 'llm_started' without a corresponding 'llm_completed' event.",
                event_type=EventType.LLM_COMPLETED.value,
            )
        )

    has_tts_start = any(e.event_type == EventType.TTS_STARTED for e in ordered_events)
    has_tts_done = any(e.event_type == EventType.TTS_COMPLETED for e in ordered_events)
    if has_tts_start and not has_tts_done:
        anomalies.append(
            TimelineAnomaly(
                anomaly_type="missing_event",
                description="Found 'tts_started' without a corresponding 'tts_completed' event.",
                event_type=EventType.TTS_COMPLETED.value,
            )
        )

    # Total call duration only from actual call_started -> call_ended timestamps or call_ended.duration_ms
    total_call_duration_ms: float | None = None
    call_starts = [e for e in ordered_events if e.event_type == EventType.CALL_STARTED]
    call_ends = [e for e in ordered_events if e.event_type == EventType.CALL_ENDED]
    if call_starts and call_ends:
        delta_ms = (call_ends[-1].timestamp - call_starts[0].timestamp).total_seconds() * 1000.0
        if delta_ms >= 0:
            total_call_duration_ms = round(delta_ms, 2)
    elif call_ends and call_ends[-1].duration_ms is not None:
        total_call_duration_ms = float(call_ends[-1].duration_ms)

    return ReconstructedTimeline(
        call_id=trace.call_id,
        session_id=trace.session_id,
        agent_version=trace.agent_version,
        conversation_language=trace.conversation_language,
        ordered_events=ordered_events,
        turns=turns,
        anomalies=anomalies,
        total_call_duration_ms=total_call_duration_ms,
        interruption_count=interruption_count,
        error_count=error_count,
        user_transcripts=user_transcripts,
        ai_responses=ai_responses,
    )
