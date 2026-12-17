"""Rule-based failure classifier with strict evidence grounding.

Detects:
- STT transcription mismatch
- Missing LLM response
- LLM timeout
- TTS failure
- Missing audio completion
- Missing event
- Excessive latency
- Incomplete task
- Invalid event ordering
- Conversation ended unexpectedly

Never claims a root cause unless the event evidence supports it; distinguishes
confirmed failures from possible causes.
"""

from __future__ import annotations

from backend.models.schemas import (
    ConversationTrace,
    EventType,
    FailureRecord,
    LatencyBreakdown,
    ReconstructedTimeline,
)

# Configurable latency thresholds (ms)
STT_EXCESSIVE_MS = 1200.0
LLM_EXCESSIVE_MS = 2500.0
TTS_EXCESSIVE_MS = 1500.0
E2E_EXCESSIVE_MS = 4000.0
WER_MISMATCH_THRESHOLD = 0.25


def classify_failures(
    trace: ConversationTrace,
    timeline: ReconstructedTimeline,
    latency: LatencyBreakdown,
    wer: float | None = None,
    task_completed: bool | None = None,
) -> list[FailureRecord]:
    """Run deterministic, evidence-backed failure classification on a call trace."""
    failures: list[FailureRecord] = []
    events = timeline.ordered_events

    # 1. STT transcription mismatch
    if wer is not None and wer >= WER_MISMATCH_THRESHOLD:
        stt_events = [e for e in events if e.event_type == EventType.STT_COMPLETED]
        ev = stt_events[0] if stt_events else None
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="STT transcription mismatch",
                severity="high" if wer >= 0.4 else "medium",
                confidence="confirmed",
                evidence=(
                    f"Measured WER={wer:.2%} against reference transcript "
                    f"(threshold {WER_MISMATCH_THRESHOLD:.0%})."
                ),
                affected_event_id=ev.event_id if ev else None,
                affected_event_type=ev.event_type.value if ev else EventType.STT_COMPLETED.value,
                suggested_investigation=(
                    "Inspect STT provider acoustic model for conversation_language="
                    f"'{trace.conversation_language}', background noise/SNR, and domain vocabulary."
                ),
            )
        )

    # 2. LLM timeout & 3. Missing LLM response
    llm_starts = [e for e in events if e.event_type == EventType.LLM_STARTED]
    llm_completes = [e for e in events if e.event_type == EventType.LLM_COMPLETED]

    for ev in llm_completes:
        if ev.status.lower() == "timeout":
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="LLM timeout",
                    severity="critical",
                    confidence="confirmed",
                    evidence=(
                        f"Event '{ev.event_id}' (llm_completed) reported status='timeout'"
                        + (f" after {ev.duration_ms:.0f} ms." if ev.duration_ms is not None else ".")
                    ),
                    affected_event_id=ev.event_id,
                    affected_event_type=ev.event_type.value,
                    suggested_investigation=(
                        f"Check LLM provider '{ev.provider or 'unknown'}' request timeout budget, "
                        "prompt token size, and upstream rate limits."
                    ),
                )
            )
        elif not (ev.output_text or "").strip() and ev.status.lower() != "cancelled":
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="Missing LLM response",
                    severity="high",
                    confidence="confirmed",
                    evidence=f"Event '{ev.event_id}' (llm_completed) has empty output_text (status='{ev.status}').",
                    affected_event_id=ev.event_id,
                    affected_event_type=ev.event_type.value,
                    suggested_investigation="Verify LLM response parsing, stop sequences, and content-filter flags.",
                )
            )

    if llm_starts and not llm_completes:
        ev = llm_starts[-1]
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="Missing LLM response",
                severity="critical",
                confidence="confirmed",
                evidence=f"Found 'llm_started' ('{ev.event_id}') with no subsequent 'llm_completed' event.",
                affected_event_id=ev.event_id,
                affected_event_type=ev.event_type.value,
                suggested_investigation="Possible dropped stream or unhandled exception before LLM completion; check worker logs.",
            )
        )

    # Check explicit ERROR events for LLM/TTS clues without overclaiming
    for ev in events:
        if ev.event_type == EventType.ERROR:
            stage = str(ev.metadata.get("stage", "")).lower()
            msg = ev.output_text or str(ev.metadata.get("error_message", "Unspecified error"))
            if "timeout" in msg.lower() and stage == "llm":
                failures.append(
                    FailureRecord(
                        call_id=trace.call_id,
                        category="LLM timeout",
                        severity="critical",
                        confidence="confirmed",
                        evidence=f"Error event '{ev.event_id}' on stage='llm': {msg}",
                        affected_event_id=ev.event_id,
                        affected_event_type=ev.event_type.value,
                        suggested_investigation="Inspect LLM client timeout configuration and provider latency spikes.",
                    )
                )
            elif stage == "tts" or "tts" in msg.lower():
                failures.append(
                    FailureRecord(
                        call_id=trace.call_id,
                        category="TTS failure",
                        severity="critical",
                        confidence="confirmed",
                        evidence=f"Error event '{ev.event_id}' indicates TTS failure: {msg}",
                        affected_event_id=ev.event_id,
                        affected_event_type=ev.event_type.value,
                        suggested_investigation=f"Check TTS provider '{ev.provider or 'unknown'}' synthesis status and voice ID.",
                    )
                )

    # 4. TTS failure & 5. Missing audio completion
    tts_starts = [e for e in events if e.event_type == EventType.TTS_STARTED]
    tts_completes = [e for e in events if e.event_type == EventType.TTS_COMPLETED]

    for ev in tts_completes:
        if ev.status.lower() in {"error", "timeout"}:
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="TTS failure",
                    severity="critical",
                    confidence="confirmed",
                    evidence=(
                        f"Event '{ev.event_id}' (tts_completed) ended with status='{ev.status}'"
                        + (f" ({ev.output_text})." if ev.output_text else ".")
                    ),
                    affected_event_id=ev.event_id,
                    affected_event_type=ev.event_type.value,
                    suggested_investigation="Inspect TTS synthesis latency, SSML validity, and audio chunk streaming.",
                )
            )

    if tts_starts and not tts_completes:
        ev = tts_starts[-1]
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="Missing audio completion",
                severity="high",
                confidence="confirmed",
                evidence=f"Found 'tts_started' ('{ev.event_id}') without a matching 'tts_completed' event.",
                affected_event_id=ev.event_id,
                affected_event_type=ev.event_type.value,
                suggested_investigation="Check whether user barge-in cancelled playback or TTS stream dropped mid-utterance.",
            )
        )

    # 6. Missing event & 9. Invalid event ordering (from timeline anomalies)
    for anom in timeline.anomalies:
        if anom.anomaly_type == "missing_event":
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="Missing event",
                    severity="medium",
                    confidence="confirmed",
                    evidence=anom.description,
                    affected_event_id=anom.event_id,
                    affected_event_type=anom.event_type,
                    suggested_investigation="Verify trace instrumentation emits all lifecycle hooks even on early exit.",
                )
            )
        elif anom.anomaly_type == "out_of_order_event":
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="Invalid event ordering",
                    severity="medium",
                    confidence="confirmed",
                    evidence=anom.description,
                    affected_event_id=anom.event_id,
                    affected_event_type=anom.event_type,
                    suggested_investigation="Check clock skew across distributed STT/LLM/TTS workers or async event flush order.",
                )
            )

    # 7. Excessive latency
    latency_breaches: list[str] = []
    if latency.stt_latency_ms is not None and latency.stt_latency_ms > STT_EXCESSIVE_MS:
        latency_breaches.append(f"STT={latency.stt_latency_ms:.0f}ms > {STT_EXCESSIVE_MS:.0f}ms")
    if latency.llm_completion_ms is not None and latency.llm_completion_ms > LLM_EXCESSIVE_MS:
        latency_breaches.append(f"LLM={latency.llm_completion_ms:.0f}ms > {LLM_EXCESSIVE_MS:.0f}ms")
    if latency.tts_completion_ms is not None and latency.tts_completion_ms > TTS_EXCESSIVE_MS:
        latency_breaches.append(f"TTS={latency.tts_completion_ms:.0f}ms > {TTS_EXCESSIVE_MS:.0f}ms")
    if latency.end_to_end_ms is not None and latency.end_to_end_ms > E2E_EXCESSIVE_MS:
        latency_breaches.append(f"E2E={latency.end_to_end_ms:.0f}ms > {E2E_EXCESSIVE_MS:.0f}ms")

    if latency_breaches:
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="Excessive latency",
                severity="high" if (latency.end_to_end_ms or 0) > E2E_EXCESSIVE_MS else "medium",
                confidence="confirmed",
                evidence="Latency threshold exceeded: " + ", ".join(latency_breaches) + ".",
                affected_event_id=None,
                affected_event_type=None,
                suggested_investigation="Profile the flagged pipeline stage(s) for cold starts, network RTT, or oversized payloads.",
            )
        )

    # 8. Incomplete task
    if task_completed is False:
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="Incomplete task",
                severity="high",
                confidence="confirmed",
                evidence=(
                    f"Expected outcome '{trace.expected_outcome}' / state '{trace.expected_state}' "
                    "was not achieved according to trace event metadata."
                ),
                affected_event_id=events[-1].event_id if events else None,
                affected_event_type=events[-1].event_type.value if events else None,
                suggested_investigation="Review turn transcripts and slot extraction to see where the dialog stalled.",
            )
        )

    # 10. Conversation ended unexpectedly
    call_ended_events = [e for e in events if e.event_type == EventType.CALL_ENDED]
    if not call_ended_events:
        failures.append(
            FailureRecord(
                call_id=trace.call_id,
                category="Conversation ended unexpectedly",
                severity="high",
                confidence="possible",
                evidence="No 'call_ended' event recorded; last observed event was "
                f"'{events[-1].event_type.value}' ({events[-1].event_id}).",
                affected_event_id=events[-1].event_id,
                affected_event_type=events[-1].event_type.value,
                suggested_investigation="Possible WebRTC/SIP disconnect or process crash before teardown; check telephony logs.",
            )
        )
    else:
        end_ev = call_ended_events[-1]
        reason = str(end_ev.metadata.get("end_reason", "")).lower()
        if end_ev.status.lower() in {"error", "timeout"} or reason in {
            "unexpected_disconnect",
            "dropped",
            "error",
            "abrupt",
            "timeout",
        }:
            failures.append(
                FailureRecord(
                    call_id=trace.call_id,
                    category="Conversation ended unexpectedly",
                    severity="high",
                    confidence="confirmed",
                    evidence=(
                        f"Event '{end_ev.event_id}' (call_ended) recorded status='{end_ev.status}'"
                        + (f", end_reason='{reason}'." if reason else ".")
                    ),
                    affected_event_id=end_ev.event_id,
                    affected_event_type=end_ev.event_type.value,
                    suggested_investigation="Inspect SIP/WebRTC disconnect reason codes and preceding pipeline errors.",
                )
            )

    return failures
