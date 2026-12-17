"""Pydantic v2 schemas for VoiceBench traces, evaluations, failures, and audio analysis."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EventType(str, Enum):
    CALL_STARTED = "call_started"
    SPEECH_DETECTED = "speech_detected"
    STT_COMPLETED = "stt_completed"
    LLM_STARTED = "llm_started"
    LLM_COMPLETED = "llm_completed"
    TTS_STARTED = "tts_started"
    TTS_COMPLETED = "tts_completed"
    USER_INTERRUPTED = "user_interrupted"
    CALL_ENDED = "call_ended"
    ERROR = "error"


class EventStatus(str, Enum):
    OK = "ok"
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    PARTIAL = "partial"


class TraceEvent(BaseModel):
    """Single lifecycle event inside a conversational voice trace."""

    event_id: str = Field(..., min_length=1, description="Unique event identifier")
    event_type: EventType = Field(..., description="Normalized voice pipeline event type")
    timestamp: datetime = Field(..., description="ISO-8601 UTC/offset timestamp")
    duration_ms: float | None = Field(
        default=None, ge=0.0, description="Measured stage duration in ms; None if unavailable"
    )
    provider: str | None = Field(default=None, description="ASR/LLM/TTS/Telephony provider")
    input_text: str | None = Field(default=None, description="Input text/prompt to this stage")
    output_text: str | None = Field(default=None, description="Output transcript/response")
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: str = Field(default="ok", min_length=1)

    @field_validator("event_id", "status")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned


class ConversationTrace(BaseModel):
    """Full conversational voice AI call trace."""

    call_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    timestamp: datetime
    conversation_language: str = Field(..., min_length=2)
    agent_version: str = Field(..., min_length=1)
    events: list[TraceEvent] = Field(..., min_length=1)

    # Optional ground-truth / synthetic metadata
    reference_transcript: str | None = None
    expected_fields: dict[str, Any] | None = None
    required_fields: list[str] | None = None
    expected_outcome: str | None = None
    expected_state: str | None = None
    scenario: str | None = None
    is_synthetic: bool = True

    @field_validator("call_id", "session_id", "conversation_language", "agent_version")
    @classmethod
    def _validate_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned


class TraceUploadResponse(BaseModel):
    """Response returned after JSON/JSONL trace ingestion."""

    ingested_count: int
    skipped_duplicate_count: int
    rejected_count: int
    ingested_call_ids: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class TimelineAnomaly(BaseModel):
    """Detected structural anomaly during trace reconstruction."""

    anomaly_type: Literal["missing_event", "duplicate_event", "out_of_order_event"]
    description: str
    event_id: str | None = None
    event_type: str | None = None


class ReconstructedTurn(BaseModel):
    """Single conversational turn reconstructed from pipeline events."""

    turn_index: int
    user_transcript: str | None = None
    ai_response: str | None = None
    stt_duration_ms: float | None = None
    llm_ttft_ms: float | None = None
    llm_duration_ms: float | None = None
    tts_ttfa_ms: float | None = None
    tts_duration_ms: float | None = None
    end_to_end_ms: float | None = None
    interrupted: bool = False
    errors: list[str] = Field(default_factory=list)
    start_timestamp: datetime | None = None
    end_timestamp: datetime | None = None


class ReconstructedTimeline(BaseModel):
    """Full reconstructed timeline for a call trace."""

    call_id: str
    session_id: str
    agent_version: str
    conversation_language: str
    ordered_events: list[TraceEvent]
    turns: list[ReconstructedTurn]
    anomalies: list[TimelineAnomaly] = Field(default_factory=list)
    total_call_duration_ms: float | None = None
    interruption_count: int = 0
    error_count: int = 0
    user_transcripts: list[str] = Field(default_factory=list)
    ai_responses: list[str] = Field(default_factory=list)


class PercentileStats(BaseModel):
    """Percentile summary for a single latency metric."""

    count: int
    missing_count: int
    zero_count: int
    min_ms: float | None = None
    mean_ms: float | None = None
    p50_ms: float | None = None
    p90_ms: float | None = None
    p95_ms: float | None = None
    max_ms: float | None = None


class LatencyBreakdown(BaseModel):
    """Stage-level latency breakdown for a single call."""

    call_id: str
    stt_latency_ms: float | None = None
    llm_ttft_ms: float | None = None
    llm_completion_ms: float | None = None
    tts_ttfa_ms: float | None = None
    tts_completion_ms: float | None = None
    end_to_end_ms: float | None = None
    total_call_duration_ms: float | None = None
    missing_stages: list[str] = Field(default_factory=list)


class FailureRecord(BaseModel):
    """Evidence-backed failure classification record."""

    call_id: str
    category: str
    severity: Literal["critical", "high", "medium", "low"]
    confidence: Literal["confirmed", "possible"]
    evidence: str
    affected_event_id: str | None = None
    affected_event_type: str | None = None
    suggested_investigation: str


class EvaluationResult(BaseModel):
    """Deterministic evaluation metrics for a single call."""

    call_id: str
    agent_version: str
    conversation_language: str
    wer: float | None = None
    cer: float | None = None
    field_exact_match_accuracy: float | None = None
    required_field_completeness: float | None = None
    task_completed: bool | None = None
    task_completion_score: float | None = None
    turn_count: int
    interruption_count: int
    error_count: int
    error_rate: float
    latency: LatencyBreakdown
    failures: list[FailureRecord] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    evaluated_at: datetime | None = None


class EvaluationRunRequest(BaseModel):
    """Request to run deterministic evaluation on one or more traces."""

    call_ids: list[str] | None = None
    agent_version: str | None = None
    reference_transcript_override: str | None = None
    expected_fields_override: dict[str, Any] | None = None
    required_fields_override: list[str] | None = None
    expected_outcome_override: str | None = None
    expected_state_override: str | None = None


class TraceAnalysisResponse(BaseModel):
    """Combined timeline, latency, evaluation, and failure analysis for one call."""

    call_id: str
    timeline: ReconstructedTimeline
    latency: LatencyBreakdown
    evaluation: EvaluationResult
    failures: list[FailureRecord]


class MetricsSummaryResponse(BaseModel):
    """Aggregate summary across all ingested calls."""

    total_calls: int
    evaluated_calls: int
    synthetic_calls: int
    languages: list[str]
    agent_versions: list[str]
    mean_wer: float | None = None
    mean_cer: float | None = None
    mean_field_accuracy: float | None = None
    mean_required_completeness: float | None = None
    task_completion_rate: float | None = None
    mean_error_rate: float | None = None
    total_interruptions: int
    total_failures: int
    failure_counts_by_category: dict[str, int] = Field(default_factory=dict)
    latency_percentiles: dict[str, PercentileStats] = Field(default_factory=dict)


class GoldenTestCase(BaseModel):
    """Multilingual golden dataset test case."""

    test_id: str
    language: str
    scenario: str
    reference_transcript: str
    expected_extracted_fields: dict[str, Any]
    required_fields: list[str] = Field(default_factory=list)
    expected_task_outcome: str
    expected_conversation_state: str
    v1_trace: ConversationTrace | None = None
    v2_trace: ConversationTrace | None = None


class VersionComparisonRequest(BaseModel):
    """Request to benchmark two agent versions against the same test cases."""

    baseline_version: str = Field(..., min_length=1)
    candidate_version: str = Field(..., min_length=1)
    use_golden_dataset: bool = True

    @model_validator(mode="after")
    def _versions_differ(self) -> "VersionComparisonRequest":
        if self.baseline_version == self.candidate_version:
            raise ValueError("baseline_version and candidate_version must be different")
        return self


class VersionMetricsSnapshot(BaseModel):
    """Aggregate metrics for one agent version."""

    agent_version: str
    case_count: int
    mean_wer: float | None = None
    mean_cer: float | None = None
    mean_field_accuracy: float | None = None
    task_completion_rate: float | None = None
    p50_e2e_latency_ms: float | None = None
    p95_e2e_latency_ms: float | None = None
    mean_error_rate: float | None = None


class VersionComparisonCaseDelta(BaseModel):
    """Per-test-case comparison between baseline and candidate."""

    test_id: str
    language: str
    scenario: str
    baseline_wer: float | None = None
    candidate_wer: float | None = None
    wer_delta: float | None = None
    baseline_field_acc: float | None = None
    candidate_field_acc: float | None = None
    field_acc_delta: float | None = None
    baseline_completed: bool | None = None
    candidate_completed: bool | None = None
    baseline_e2e_ms: float | None = None
    candidate_e2e_ms: float | None = None
    latency_delta_ms: float | None = None
    verdict: Literal["improved", "regressed", "unchanged", "mixed"]


class VersionComparisonResult(BaseModel):
    """Full regression comparison between two agent versions."""

    baseline: VersionMetricsSnapshot
    candidate: VersionMetricsSnapshot
    deltas: dict[str, float | None]
    verdict_summary: dict[str, int]
    cases: list[VersionComparisonCaseDelta]


class AudioSegment(BaseModel):
    """Detected speech or silence segment from raw audio signal analysis."""

    segment_index: int
    kind: Literal["speech", "silence", "crosstalk_or_barge_in"]
    start_ms: float
    end_ms: float
    duration_ms: float
    rms_dbfs: float
    peak_dbfs: float
    speaker_slot: str | None = None


class AudioAnalysisResult(BaseModel):
    """Deterministic acoustic, VAD, turn-timing, and optional transcript evaluation for an uploaded voice recording."""

    filename: str
    format: str
    duration_ms: float
    sample_rate_hz: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    noise_floor_dbfs: float
    estimated_snr_db: float
    clipping_ratio: float
    speech_ratio: float
    dead_air_ms: float
    dead_air_count: int
    turn_count: int
    estimated_interruptions: int
    abrupt_ending: bool
    response_gap_p50_ms: float | None = None
    response_gap_p95_ms: float | None = None
    acoustic_health_score: float
    segments: list[AudioSegment]
    waveform_preview: list[dict[str, float]] = Field(default_factory=list)
    generated_trace: ConversationTrace
    evaluation: EvaluationResult
    failures: list[FailureRecord]
    analysis_notes: list[str] = Field(default_factory=list)


class ASRTranscriptSegment(BaseModel):
    """Timestamped local ASR hypothesis segment (if faster-whisper is installed)."""

    segment_index: int
    start_ms: float
    end_ms: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class LocalASRResult(BaseModel):
    """Result from optional local faster-whisper CPU INT8 transcription."""

    model_config = ConfigDict(protected_namespaces=())

    available: bool
    model_name: str
    language: str | None = None
    compute_type: str = "int8"
    device: str = "cpu"
    hypothesis_transcript: str | None = None
    segments: list[ASRTranscriptSegment] = Field(default_factory=list)
    error: str | None = None


class AudioSessionRecord(BaseModel):
    """Persisted audio session report (excludes raw audio bytes)."""

    audio_session_id: str
    filename: str
    format: str
    conversation_language: str
    agent_version: str
    duration_ms: float
    sample_rate_hz: int
    channels: int
    acoustic_health_score: float
    wer: float | None = None
    cer: float | None = None
    hypothesis_transcript: str | None = None
    reference_transcript: str | None = None
    asr_model: str | None = None
    created_at: datetime
    analysis: AudioAnalysisResult


class SystemHealthResponse(BaseModel):
    """Live system diagnostics without fabricated health flags."""

    app_version: str
    environment: str
    api_status: Literal["ok", "unreachable", "unknown"]
    api_url: str
    sqlite_ready: bool
    sqlite_path: str
    sqlite_size_bytes: int
    trace_count: int
    evaluation_count: int
    failure_count: int
    audio_session_count: int
    asr_available: bool
    asr_backend: str
    ffmpeg_available: bool
    ffmpeg_path: str | None = None
    data_dir_exists: bool
    golden_dataset_available: bool
    golden_case_count: int
    sample_traces_available: bool
