"""Stage-level and percentile latency analyzer (distinguishes None from 0.0)."""

from __future__ import annotations

from statistics import mean
import numpy as np

from backend.models.schemas import (
    EventType,
    LatencyBreakdown,
    PercentileStats,
    ReconstructedTimeline,
    TraceEvent,
)


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(mean(values)), 2)


def _extract_meta_float(event: TraceEvent, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        val = event.metadata.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
    return None


def analyze_call_latency(timeline: ReconstructedTimeline) -> LatencyBreakdown:
    """Calculate stage-level and end-to-end latencies for a reconstructed call timeline."""
    stt_vals: list[float] = []
    llm_ttft_vals: list[float] = []
    llm_vals: list[float] = []
    tts_ttfa_vals: list[float] = []
    tts_vals: list[float] = []
    e2e_vals: list[float] = []

    for event in timeline.ordered_events:
        if event.event_type == EventType.STT_COMPLETED and event.duration_ms is not None:
            stt_vals.append(float(event.duration_ms))
        elif event.event_type == EventType.LLM_COMPLETED:
            if event.duration_ms is not None:
                llm_vals.append(float(event.duration_ms))
            ttft = _extract_meta_float(event, ("ttft_ms", "time_to_first_token_ms"))
            if ttft is not None:
                llm_ttft_vals.append(ttft)
        elif event.event_type == EventType.LLM_STARTED:
            ttft = _extract_meta_float(event, ("ttft_ms", "time_to_first_token_ms"))
            if ttft is not None:
                llm_ttft_vals.append(ttft)
        elif event.event_type == EventType.TTS_COMPLETED:
            if event.duration_ms is not None:
                tts_vals.append(float(event.duration_ms))
            ttfa = _extract_meta_float(event, ("ttfa_ms", "time_to_first_audio_ms"))
            if ttfa is not None:
                tts_ttfa_vals.append(ttfa)
        elif event.event_type == EventType.TTS_STARTED:
            ttfa = _extract_meta_float(event, ("ttfa_ms", "time_to_first_audio_ms"))
            if ttfa is not None:
                tts_ttfa_vals.append(ttfa)

    for turn in timeline.turns:
        if turn.end_to_end_ms is not None:
            e2e_vals.append(float(turn.end_to_end_ms))

    stt_latency = _mean_or_none(stt_vals)
    llm_ttft = _mean_or_none(llm_ttft_vals)
    llm_completion = _mean_or_none(llm_vals)
    tts_ttfa = _mean_or_none(tts_ttfa_vals)
    tts_completion = _mean_or_none(tts_vals)
    e2e_latency = _mean_or_none(e2e_vals)

    # Fallback E2E only if all three core stages exist for the call and turn E2E wasn't computed
    if (
        e2e_latency is None
        and stt_latency is not None
        and llm_completion is not None
        and tts_completion is not None
    ):
        e2e_latency = round(stt_latency + llm_completion + tts_completion, 2)

    missing_stages: list[str] = []
    if stt_latency is None:
        missing_stages.append("stt_latency_ms")
    if llm_ttft is None:
        missing_stages.append("llm_ttft_ms")
    if llm_completion is None:
        missing_stages.append("llm_completion_ms")
    if tts_ttfa is None:
        missing_stages.append("tts_ttfa_ms")
    if tts_completion is None:
        missing_stages.append("tts_completion_ms")
    if e2e_latency is None:
        missing_stages.append("end_to_end_ms")
    if timeline.total_call_duration_ms is None:
        missing_stages.append("total_call_duration_ms")

    return LatencyBreakdown(
        call_id=timeline.call_id,
        stt_latency_ms=stt_latency,
        llm_ttft_ms=llm_ttft,
        llm_completion_ms=llm_completion,
        tts_ttfa_ms=tts_ttfa,
        tts_completion_ms=tts_completion,
        end_to_end_ms=e2e_latency,
        total_call_duration_ms=timeline.total_call_duration_ms,
        missing_stages=missing_stages,
    )


def compute_percentile_stats(values: list[float | None]) -> PercentileStats:
    """Compute P50, P90, P95 while tracking missing (None) vs actual zero (0.0) values."""
    missing_count = sum(1 for v in values if v is None)
    valid = [float(v) for v in values if v is not None]
    zero_count = sum(1 for v in valid if v == 0.0)

    if not valid:
        return PercentileStats(
            count=0,
            missing_count=missing_count,
            zero_count=0,
        )

    arr = np.array(valid, dtype=float)
    return PercentileStats(
        count=len(valid),
        missing_count=missing_count,
        zero_count=zero_count,
        min_ms=round(float(np.min(arr)), 2),
        mean_ms=round(float(np.mean(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p90_ms=round(float(np.percentile(arr, 90)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        max_ms=round(float(np.max(arr)), 2),
    )
