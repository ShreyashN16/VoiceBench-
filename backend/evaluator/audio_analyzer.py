"""Deterministic Voice Recording Analyzer (WAV/MP3/M4A/OGG/FLAC/WEBM).

Performs real local signal processing, energy-based VAD, turn segmentation,
dead-air & interruption detection, acoustic health scoring, and synthesizes
a VoiceBench ConversationTrace without paid APIs.
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from pydub import AudioSegment as PydubAudioSegment

from backend.evaluator.cer import compute_cer
from backend.evaluator.extraction import evaluate_structured_extraction
from backend.evaluator.failure_classifier import classify_failures
from backend.evaluator.latency import analyze_call_latency
from backend.evaluator.task_completion import evaluate_task_completion
from backend.evaluator.wer import compute_wer
from backend.models.schemas import (
    AudioAnalysisResult,
    AudioSegment,
    ConversationTrace,
    EvaluationResult,
    EventType,
    TraceEvent,
)
from backend.services.trace_reconstructor import reconstruct_timeline


def _amp_to_dbfs(rms: float) -> float:
    if rms <= 1e-9:
        return -90.0
    return round(float(20.0 * np.log10(rms)), 2)


def analyze_voice_recording(
    file_bytes: bytes,
    filename: str,
    conversation_language: str = "en",
    agent_version: str = "audio-upload-v1",
    reference_transcript: str | None = None,
    hypothesis_transcript: str | None = None,
    expected_fields: dict[str, Any] | None = None,
    actual_fields: dict[str, Any] | None = None,
    required_fields: list[str] | None = None,
) -> AudioAnalysisResult:
    """Decode an uploaded audio recording and run full acoustic + trace evaluation."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
    audio = PydubAudioSegment.from_file(io.BytesIO(file_bytes), format=ext)

    orig_sample_rate = int(audio.frame_rate)
    orig_channels = int(audio.channels)
    duration_ms = float(len(audio))

    # Normalize to mono 16kHz for deterministic frame-level analysis
    mono = audio.set_channels(1).set_frame_rate(16000)
    raw_samples = np.array(mono.get_array_of_samples(), dtype=np.float32)
    max_possible = float(1 << (8 * mono.sample_width - 1))
    samples = raw_samples / max_possible if max_possible > 0 else raw_samples

    if len(samples) == 0:
        raise ValueError("Uploaded audio file contains zero audio samples.")

    overall_rms = float(np.sqrt(np.mean(samples ** 2)))
    overall_peak = float(np.max(np.abs(samples)))
    rms_dbfs = _amp_to_dbfs(overall_rms)
    peak_dbfs = _amp_to_dbfs(overall_peak)
    clipping_ratio = round(float(np.mean(np.abs(samples) >= 0.99)), 5)

    # 20ms frame analysis @ 16kHz -> 320 samples per frame
    frame_len = 320
    num_frames = max(1, len(samples) // frame_len)
    trimmed = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    frame_dbfs = np.array([_amp_to_dbfs(float(r)) for r in frame_rms], dtype=float)

    noise_floor_dbfs = round(float(np.percentile(frame_dbfs, 15)), 2)
    speech_level_dbfs = round(float(np.percentile(frame_dbfs, 85)), 2)
    estimated_snr_db = round(max(0.0, speech_level_dbfs - noise_floor_dbfs), 2)

    # Adaptive VAD threshold
    vad_threshold_db = max(noise_floor_dbfs + 10.0, -45.0)
    is_speech = frame_dbfs > vad_threshold_db

    # Hangover smoothing (9 frames = 180ms) to bridge micro-pauses inside words
    smoothed = is_speech.copy()
    hangover = 0
    for idx in range(len(is_speech)):
        if is_speech[idx]:
            hangover = 9
            smoothed[idx] = True
        elif hangover > 0:
            smoothed[idx] = True
            hangover -= 1

    # Segment contiguous speech and silence regions
    segments: list[AudioSegment] = []
    if len(smoothed) > 0:
        cur_state = bool(smoothed[0])
        seg_start_idx = 0
        seg_idx = 0
        speaker_toggle = 0

        for idx in range(1, len(smoothed) + 1):
            ended = idx == len(smoothed) or bool(smoothed[idx]) != cur_state
            if ended:
                start_ms = round(seg_start_idx * 20.0, 1)
                end_ms = round(min(duration_ms, idx * 20.0), 1)
                seg_dur = round(max(0.0, end_ms - start_ms), 1)
                seg_frames = frame_rms[seg_start_idx:idx]
                seg_rms = float(np.sqrt(np.mean(seg_frames ** 2))) if len(seg_frames) else 0.0
                seg_peak = float(np.max(np.abs(trimmed[seg_start_idx:idx]))) if len(seg_frames) else 0.0

                # Ignore tiny < 80ms speech blips as silence or classify short barge-ins
                kind: str
                speaker_slot: str | None = None
                if cur_state:
                    if seg_dur < 650.0 and seg_idx > 0 and segments and segments[-1].duration_ms < 260.0:
                        kind = "crosstalk_or_barge_in"
                        speaker_slot = "user_barge_in"
                    else:
                        kind = "speech"
                        speaker_slot = "user" if speaker_toggle % 2 == 0 else "ai_agent"
                        speaker_toggle += 1
                else:
                    kind = "silence"

                segments.append(
                    AudioSegment(
                        segment_index=seg_idx,
                        kind=kind,  # type: ignore[arg-type]
                        start_ms=start_ms,
                        end_ms=end_ms,
                        duration_ms=seg_dur,
                        rms_dbfs=_amp_to_dbfs(seg_rms),
                        peak_dbfs=_amp_to_dbfs(seg_peak),
                        speaker_slot=speaker_slot,
                    )
                )
                seg_idx += 1
                if idx < len(smoothed):
                    cur_state = bool(smoothed[idx])
                    seg_start_idx = idx

    speech_segments = [s for s in segments if s.kind in {"speech", "crosstalk_or_barge_in"}]
    silence_segments = [s for s in segments if s.kind == "silence"]
    total_speech_ms = sum(s.duration_ms for s in speech_segments)
    speech_ratio = round(min(1.0, total_speech_ms / max(duration_ms, 1.0)), 4)

    dead_air_segs = [s for s in silence_segments if s.duration_ms >= 2000.0]
    dead_air_ms = round(sum(s.duration_ms for s in dead_air_segs), 1)
    dead_air_count = len(dead_air_segs)

    # Response gaps: silence segments strictly between two speech segments
    response_gaps: list[float] = []
    for i in range(1, len(segments) - 1):
        if (
            segments[i].kind == "silence"
            and segments[i - 1].kind != "silence"
            and segments[i + 1].kind != "silence"
        ):
            response_gaps.append(segments[i].duration_ms)

    p50_gap = round(float(np.percentile(response_gaps, 50)), 2) if response_gaps else None
    p95_gap = round(float(np.percentile(response_gaps, 95)), 2) if response_gaps else None

    estimated_interruptions = sum(1 for s in segments if s.kind == "crosstalk_or_barge_in")
    # Abrupt ending if last 250ms (~12 frames) are still active speech
    tail_frames = smoothed[-min(12, len(smoothed)) :]
    abrupt_ending = bool(np.mean(tail_frames) > 0.75)

    # Deterministic acoustic health score (0-100)
    score = 100.0
    if estimated_snr_db < 15.0:
        score -= min(30.0, (15.0 - estimated_snr_db) * 2.0)
    if clipping_ratio > 0.005:
        score -= min(25.0, clipping_ratio * 1000.0)
    dead_air_ratio = dead_air_ms / max(duration_ms, 1.0)
    if dead_air_ratio > 0.25:
        score -= min(25.0, (dead_air_ratio - 0.25) * 60.0)
    if abrupt_ending:
        score -= 10.0
    acoustic_health_score = round(max(0.0, min(100.0, score)), 1)

    # Downsample waveform to <= 220 points for fast Plotly rendering
    step = max(1, num_frames // 220)
    waveform_preview = [
        {
            "time_ms": round(i * 20.0, 1),
            "rms": round(float(frame_rms[i]), 4),
            "dbfs": float(frame_dbfs[i]),
        }
        for i in range(0, num_frames, step)
    ]

    # Synthesize a VoiceBench ConversationTrace from the detected acoustic timeline
    call_id = f"audio_{uuid.uuid4().hex[:10]}"
    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    base_ts = datetime.now(timezone.utc)
    events: list[TraceEvent] = [
        TraceEvent(
            event_id=f"{call_id}_ev_start",
            event_type=EventType.CALL_STARTED,
            timestamp=base_ts,
            duration_ms=0.0,
            provider="audio-upload",
            metadata={"filename": filename, "sample_rate_hz": orig_sample_rate, "channels": orig_channels},
            status="ok",
        )
    ]

    ev_counter = 1
    user_turn_idx = 0
    for seg in speech_segments:
        ev_ts = base_ts + timedelta(milliseconds=seg.start_ms)
        if seg.kind == "crosstalk_or_barge_in":
            events.append(
                TraceEvent(
                    event_id=f"{call_id}_ev_{ev_counter}",
                    event_type=EventType.USER_INTERRUPTED,
                    timestamp=ev_ts,
                    duration_ms=seg.duration_ms,
                    provider="vad-energy",
                    metadata={"rms_dbfs": seg.rms_dbfs},
                    status="ok",
                )
            )
            ev_counter += 1
            continue

        if seg.speaker_slot == "user":
            events.append(
                TraceEvent(
                    event_id=f"{call_id}_ev_{ev_counter}",
                    event_type=EventType.SPEECH_DETECTED,
                    timestamp=ev_ts,
                    duration_ms=seg.duration_ms,
                    provider="vad-energy",
                    metadata={"rms_dbfs": seg.rms_dbfs},
                    status="ok",
                )
            )
            ev_counter += 1
            # Attach user-supplied hypothesis transcript on first user turn if provided
            hyp_text = hypothesis_transcript if (user_turn_idx == 0 and hypothesis_transcript) else None
            events.append(
                TraceEvent(
                    event_id=f"{call_id}_ev_{ev_counter}",
                    event_type=EventType.STT_COMPLETED,
                    timestamp=ev_ts + timedelta(milliseconds=seg.duration_ms),
                    duration_ms=None,  # Not measured from raw audio alone
                    provider="user-supplied-transcript" if hyp_text else "acoustic-vad-only",
                    output_text=hyp_text,
                    metadata={"extracted_fields": actual_fields or {}},
                    status="ok",
                )
            )
            ev_counter += 1
            user_turn_idx += 1
        else:
            events.append(
                TraceEvent(
                    event_id=f"{call_id}_ev_{ev_counter}",
                    event_type=EventType.TTS_COMPLETED,
                    timestamp=ev_ts + timedelta(milliseconds=seg.duration_ms),
                    duration_ms=seg.duration_ms,
                    provider="audio-segment",
                    metadata={"rms_dbfs": seg.rms_dbfs},
                    status="ok",
                )
            )
            ev_counter += 1

    events.append(
        TraceEvent(
            event_id=f"{call_id}_ev_end",
            event_type=EventType.CALL_ENDED,
            timestamp=base_ts + timedelta(milliseconds=duration_ms),
            duration_ms=duration_ms,
            provider="audio-upload",
            metadata={"end_reason": "abrupt" if abrupt_ending else "normal"},
            status="error" if abrupt_ending else "ok",
        )
    )

    trace = ConversationTrace(
        call_id=call_id,
        session_id=session_id,
        timestamp=base_ts,
        conversation_language=conversation_language,
        agent_version=agent_version,
        events=events,
        reference_transcript=reference_transcript,
        expected_fields=expected_fields,
        required_fields=required_fields,
        scenario="voice_recording_upload",
        is_synthetic=False,
    )

    timeline = reconstruct_timeline(trace)
    latency = analyze_call_latency(timeline)
    wer_val = compute_wer(reference_transcript, hypothesis_transcript)
    cer_val = compute_cer(reference_transcript, hypothesis_transcript)
    ext_res = evaluate_structured_extraction(expected_fields, actual_fields, required_fields)
    task_res = evaluate_task_completion(trace, timeline)
    failures = classify_failures(trace, timeline, latency, wer=wer_val, task_completed=task_res.completed)

    notes: list[str] = [
        f"VAD threshold set adaptively at {vad_threshold_db:.1f} dBFS (noise floor {noise_floor_dbfs:.1f} dBFS).",
        "Stage latencies (STT/LLM) are marked unavailable (None) when analyzing raw audio without pipeline telemetry.",
    ]
    if dead_air_count > 0:
        notes.append(f"Detected {dead_air_count} dead-air silence interval(s) >= 2.0s totaling {dead_air_ms:.0f} ms.")
    if abrupt_ending:
        notes.append("Active speech detected at the final 250ms boundary; call may have been cut off.")

    evaluation = EvaluationResult(
        call_id=call_id,
        agent_version=agent_version,
        conversation_language=conversation_language,
        wer=wer_val,
        cer=cer_val,
        field_exact_match_accuracy=ext_res.exact_match_accuracy,
        required_field_completeness=ext_res.required_completeness,
        task_completed=task_res.completed,
        task_completion_score=task_res.score,
        turn_count=max(len(timeline.turns), len(speech_segments)),
        interruption_count=estimated_interruptions,
        error_count=timeline.error_count,
        error_rate=round(timeline.error_count / max(len(events), 1), 4),
        latency=latency,
        failures=failures,
        notes=notes,
        evaluated_at=datetime.now(timezone.utc),
    )

    return AudioAnalysisResult(
        filename=filename,
        format=ext,
        duration_ms=round(duration_ms, 1),
        sample_rate_hz=orig_sample_rate,
        channels=orig_channels,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        estimated_snr_db=estimated_snr_db,
        clipping_ratio=clipping_ratio,
        speech_ratio=speech_ratio,
        dead_air_ms=dead_air_ms,
        dead_air_count=dead_air_count,
        turn_count=len(speech_segments),
        estimated_interruptions=estimated_interruptions,
        abrupt_ending=abrupt_ending,
        response_gap_p50_ms=p50_gap,
        response_gap_p95_ms=p95_gap,
        acoustic_health_score=acoustic_health_score,
        segments=segments,
        waveform_preview=waveform_preview,
        generated_trace=trace,
        evaluation=evaluation,
        failures=failures,
        analysis_notes=notes,
    )
