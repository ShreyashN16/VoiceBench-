"""REST API endpoints for VoiceBench."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from typing import Any
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status

from backend.database.db import DatabaseManager, default_db
from backend.evaluator.audio_analyzer import analyze_voice_recording
from backend.models.schemas import (
    AudioAnalysisResult,
    AudioSessionRecord,
    ConversationTrace,
    EvaluationResult,
    EvaluationRunRequest,
    FailureRecord,
    GoldenTestCase,
    MetricsSummaryResponse,
    SystemHealthResponse,
    TraceAnalysisResponse,
    TraceUploadResponse,
    VersionComparisonRequest,
    VersionComparisonResult,
)
from backend.services.evaluation_service import (
    compare_versions,
    evaluate_trace,
    get_metrics_summary,
    load_golden_dataset,
    run_evaluations,
)
from backend.services.ingestion import ingest_traces_from_text
from backend.services.system_health import collect_system_health

logger = logging.getLogger(__name__)
router = APIRouter()


def get_db(request: Request) -> DatabaseManager:
    return getattr(request.app.state, "db", default_db)


@router.get("/health", tags=["System"])
def health_check(db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    """Liveness and database readiness probe."""
    traces = db.list_traces(limit=1)
    return {
        "status": "ok",
        "service": "VoiceBench API",
        "database_ready": True,
        "has_traces": len(traces) > 0,
    }


@router.post(
    "/api/traces/upload",
    response_model=TraceUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Traces"],
)
async def upload_traces(
    request: Request,
    file: UploadFile | None = File(default=None),
    db: DatabaseManager = Depends(get_db),
) -> TraceUploadResponse:
    """Ingest conversation traces in JSON or JSONL format (raw body or file upload)."""
    if file is not None:
        raw_bytes = await file.read()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file must be UTF-8 encoded: {exc}",
            ) from exc
    else:
        raw_bytes = await request.body()
        raw_text = raw_bytes.decode("utf-8", errors="replace")

    if not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty request body. Provide JSON or JSONL trace data.",
        )

    result = ingest_traces_from_text(raw_text, db)
    if result.ingested_count == 0 and result.skipped_duplicate_count == 0 and result.rejected_count > 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "All submitted traces failed validation.", "errors": result.errors},
        )

    # Automatically evaluate newly ingested traces so dashboard stays up to date
    if result.ingested_call_ids:
        run_evaluations(db, EvaluationRunRequest(call_ids=result.ingested_call_ids))

    return result


@router.get("/api/traces", response_model=list[ConversationTrace], tags=["Traces"])
def list_traces(
    agent_version: str | None = Query(default=None),
    language: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
    db: DatabaseManager = Depends(get_db),
) -> list[ConversationTrace]:
    """List ingested conversation traces with optional filtering."""
    return db.list_traces(agent_version=agent_version, language=language, limit=limit)


@router.get("/api/traces/{call_id}", response_model=ConversationTrace, tags=["Traces"])
def get_trace(call_id: str, db: DatabaseManager = Depends(get_db)) -> ConversationTrace:
    """Retrieve a single conversation trace by call_id."""
    trace = db.get_trace(call_id)
    if trace is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace '{call_id}' not found.")
    return trace


@router.get("/api/traces/{call_id}/analysis", response_model=TraceAnalysisResponse, tags=["Traces"])
def analyze_single_trace(call_id: str, db: DatabaseManager = Depends(get_db)) -> TraceAnalysisResponse:
    """Reconstruct timeline, compute latency breakdown, evaluate metrics, and classify failures."""
    trace = db.get_trace(call_id)
    if trace is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace '{call_id}' not found.")
    analysis = evaluate_trace(trace)
    db.save_evaluation(analysis.evaluation)
    return analysis


@router.get("/api/metrics/summary", response_model=MetricsSummaryResponse, tags=["Metrics"])
def metrics_summary(db: DatabaseManager = Depends(get_db)) -> MetricsSummaryResponse:
    """Return aggregate metrics and P50/P90/P95 latency percentiles across all calls."""
    return get_metrics_summary(db)


@router.post("/api/evaluations/run", response_model=list[EvaluationResult], tags=["Evaluations"])
def trigger_evaluations(
    req: EvaluationRunRequest | None = None,
    db: DatabaseManager = Depends(get_db),
) -> list[EvaluationResult]:
    """Run deterministic evaluation on selected or all traces."""
    return run_evaluations(db, req)


@router.get("/api/evaluations", response_model=list[EvaluationResult], tags=["Evaluations"])
def list_evaluations(
    agent_version: str | None = Query(default=None),
    language: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[EvaluationResult]:
    """List persisted evaluation results."""
    return db.list_evaluations(agent_version=agent_version, language=language)


@router.post("/api/benchmarks/compare", response_model=VersionComparisonResult, tags=["Benchmarks"])
def benchmark_compare(
    req: VersionComparisonRequest,
    db: DatabaseManager = Depends(get_db),
) -> VersionComparisonResult:
    """Compare two agent versions against the golden dataset or matched trace scenarios."""
    result = compare_versions(
        db=db,
        baseline_version=req.baseline_version,
        candidate_version=req.candidate_version,
        use_golden_dataset=req.use_golden_dataset,
    )
    if result.baseline.case_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No paired test cases found for baseline='{req.baseline_version}' "
                f"and candidate='{req.candidate_version}'."
            ),
        )
    return result


@router.get("/api/failures", response_model=list[FailureRecord], tags=["Failures"])
def list_failures(
    category: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    call_id: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[FailureRecord]:
    """List classified failures with optional category, severity, or call_id filters."""
    return db.list_failures(category=category, severity=severity, call_id=call_id)


@router.get("/api/golden-dataset", response_model=list[GoldenTestCase], tags=["Datasets"])
@router.get("/api/dataset/golden", response_model=list[GoldenTestCase], tags=["Datasets"])
def get_golden_dataset() -> list[GoldenTestCase]:
    """Return the multilingual golden dataset test cases."""
    return load_golden_dataset()


@router.get("/api/system/health", response_model=SystemHealthResponse, tags=["System"])
def system_health(db: DatabaseManager = Depends(get_db)) -> SystemHealthResponse:
    """Return live diagnostics for SQLite, ASR, FFmpeg, and data directories."""
    return collect_system_health(db, probe_http_api=False, api_status_override="ok")


@router.get("/api/audio/sessions", response_model=list[AudioSessionRecord], tags=["Audio Studio"])
def list_audio_sessions(
    limit: int = Query(default=100, ge=1, le=500),
    db: DatabaseManager = Depends(get_db),
) -> list[AudioSessionRecord]:
    """List saved audio analysis session reports (without raw audio bytes)."""
    return db.list_audio_sessions(limit=limit)


@router.get(
    "/api/audio/sessions/{audio_session_id}",
    response_model=AudioSessionRecord,
    tags=["Audio Studio"],
)
def get_audio_session(
    audio_session_id: str,
    db: DatabaseManager = Depends(get_db),
) -> AudioSessionRecord:
    """Fetch a single saved audio analysis session report by ID."""
    session = db.get_audio_session(audio_session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audio session '{audio_session_id}' not found.",
        )
    return session


@router.post(
    "/api/audio/sessions",
    response_model=AudioSessionRecord,
    status_code=status.HTTP_201_CREATED,
    tags=["Audio Studio"],
)
def save_audio_session_report(
    analysis: AudioAnalysisResult,
    asr_model: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> AudioSessionRecord:
    """Persist an audio analysis report to SQLite (never stores raw audio)."""
    hyp_parts = [
        ev.output_text
        for ev in analysis.generated_trace.events
        if ev.output_text and ev.event_type.value == "stt_completed"
    ]
    record = AudioSessionRecord(
        audio_session_id=f"audsess_{uuid.uuid4().hex[:10]}",
        filename=analysis.filename,
        format=analysis.format,
        conversation_language=analysis.generated_trace.conversation_language,
        agent_version=analysis.generated_trace.agent_version,
        duration_ms=analysis.duration_ms,
        sample_rate_hz=analysis.sample_rate_hz,
        channels=analysis.channels,
        acoustic_health_score=analysis.acoustic_health_score,
        wer=analysis.evaluation.wer,
        cer=analysis.evaluation.cer,
        hypothesis_transcript=" ".join(hyp_parts) if hyp_parts else None,
        reference_transcript=analysis.generated_trace.reference_transcript,
        asr_model=asr_model,
        created_at=datetime.now(timezone.utc),
        analysis=analysis,
    )
    db.save_audio_session(record)
    return record


@router.post("/api/audio/analyze", response_model=AudioAnalysisResult, tags=["Audio Studio"])
async def analyze_audio_upload(
    file: UploadFile = File(...),
    conversation_language: str = Form(default="en"),
    agent_version: str = Form(default="audio-upload-v1"),
    reference_transcript: str | None = Form(default=None),
    hypothesis_transcript: str | None = Form(default=None),
    expected_fields_json: str | None = Form(default=None),
    actual_fields_json: str | None = Form(default=None),
    ingest_trace: bool = Form(default=False),
    db: DatabaseManager = Depends(get_db),
) -> AudioAnalysisResult:
    """Analyze an uploaded voice recording (WAV/MP3/M4A/OGG/FLAC/WEBM) locally and synthesize a trace."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file is empty.")

    def _parse_json_dict(raw: str | None, field_name: str) -> dict[str, Any] | None:
        if not raw or not raw.strip():
            return None
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON in '{field_name}': {exc.msg}",
            ) from exc
        if not isinstance(obj, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'{field_name}' must be a JSON object.",
            )
        return obj

    exp_fields = _parse_json_dict(expected_fields_json, "expected_fields_json")
    act_fields = _parse_json_dict(actual_fields_json, "actual_fields_json")

    try:
        result = analyze_voice_recording(
            file_bytes=raw_bytes,
            filename=file.filename or "recording.wav",
            conversation_language=conversation_language,
            agent_version=agent_version,
            reference_transcript=reference_transcript or None,
            hypothesis_transcript=hypothesis_transcript or None,
            expected_fields=exp_fields,
            actual_fields=act_fields,
        )
    except Exception as exc:
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not decode or analyze audio file '{file.filename}': {exc}",
        ) from exc

    if ingest_trace:
        db.insert_trace_if_new(result.generated_trace)
        db.save_evaluation(result.evaluation)

    return result
