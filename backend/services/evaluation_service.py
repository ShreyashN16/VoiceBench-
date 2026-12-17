"""Evaluation, summary, and golden-dataset orchestration service."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.evaluator.cer import compute_cer
from backend.evaluator.extraction import evaluate_structured_extraction
from backend.evaluator.failure_classifier import classify_failures
from backend.evaluator.latency import analyze_call_latency, compute_percentile_stats
from backend.evaluator.regression import run_version_comparison
from backend.evaluator.task_completion import evaluate_task_completion
from backend.evaluator.wer import compute_wer
from backend.models.schemas import (
    ConversationTrace,
    EvaluationResult,
    EvaluationRunRequest,
    GoldenTestCase,
    MetricsSummaryResponse,
    TraceAnalysisResponse,
    VersionComparisonResult,
)
from backend.services.ingestion import ingest_traces_from_text
from backend.services.trace_reconstructor import reconstruct_timeline

logger = logging.getLogger(__name__)


def _collect_actual_fields(trace: ConversationTrace) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for ev in trace.events:
        ef = (ev.metadata or {}).get("extracted_fields")
        if isinstance(ef, dict):
            merged.update(ef)
    return merged


def evaluate_trace(
    trace: ConversationTrace,
    reference_transcript_override: str | None = None,
    expected_fields_override: dict[str, Any] | None = None,
    required_fields_override: list[str] | None = None,
    expected_outcome_override: str | None = None,
    expected_state_override: str | None = None,
) -> TraceAnalysisResponse:
    """Reconstruct timeline, compute deterministic metrics, and classify failures."""
    timeline = reconstruct_timeline(trace)
    latency = analyze_call_latency(timeline)

    reference_transcript = reference_transcript_override or trace.reference_transcript
    hypothesis_transcript = " ".join(timeline.user_transcripts) if timeline.user_transcripts else None

    wer_val = compute_wer(reference_transcript, hypothesis_transcript)
    cer_val = compute_cer(reference_transcript, hypothesis_transcript)

    expected_fields = expected_fields_override or trace.expected_fields
    required_fields = required_fields_override or trace.required_fields
    actual_fields = _collect_actual_fields(trace)
    ext_res = evaluate_structured_extraction(expected_fields, actual_fields, required_fields)

    task_res = evaluate_task_completion(
        trace,
        timeline,
        expected_outcome_override=expected_outcome_override,
        expected_state_override=expected_state_override,
    )

    failures = classify_failures(
        trace=trace,
        timeline=timeline,
        latency=latency,
        wer=wer_val,
        task_completed=task_res.completed,
    )

    total_events = max(len(timeline.ordered_events), 1)
    error_rate = round(timeline.error_count / total_events, 4)

    notes: list[str] = []
    if reference_transcript is None:
        notes.append("No reference_transcript provided; WER/CER left as None.")
    if expected_fields is None and required_fields is None:
        notes.append("No expected_fields provided; field accuracy left as None.")
    if task_res.completed is None:
        notes.append(task_res.reason)

    evaluation = EvaluationResult(
        call_id=trace.call_id,
        agent_version=trace.agent_version,
        conversation_language=trace.conversation_language,
        wer=wer_val,
        cer=cer_val,
        field_exact_match_accuracy=ext_res.exact_match_accuracy,
        required_field_completeness=ext_res.required_completeness,
        task_completed=task_res.completed,
        task_completion_score=task_res.score,
        turn_count=len(timeline.turns),
        interruption_count=timeline.interruption_count,
        error_count=timeline.error_count,
        error_rate=error_rate,
        latency=latency,
        failures=failures,
        notes=notes,
        evaluated_at=datetime.now(timezone.utc),
    )

    return TraceAnalysisResponse(
        call_id=trace.call_id,
        timeline=timeline,
        latency=latency,
        evaluation=evaluation,
        failures=failures,
    )


def run_evaluations(db: DatabaseManager, req: EvaluationRunRequest | None = None) -> list[EvaluationResult]:
    """Run deterministic evaluation on selected or all traces and persist results."""
    req = req or EvaluationRunRequest()
    if req.call_ids:
        traces = [t for cid in req.call_ids if (t := db.get_trace(cid)) is not None]
    else:
        traces = db.list_traces(agent_version=req.agent_version)

    results: list[EvaluationResult] = []
    for trace in traces:
        analysis = evaluate_trace(
            trace,
            reference_transcript_override=req.reference_transcript_override,
            expected_fields_override=req.expected_fields_override,
            required_fields_override=req.required_fields_override,
            expected_outcome_override=req.expected_outcome_override,
            expected_state_override=req.expected_state_override,
        )
        db.save_evaluation(analysis.evaluation)
        results.append(analysis.evaluation)
    return results


def get_metrics_summary(db: DatabaseManager) -> MetricsSummaryResponse:
    """Compute aggregate metrics and latency percentiles without fabricating missing values."""
    traces = db.list_traces()
    evaluations = db.list_evaluations()
    failures = db.list_failures()

    languages = sorted({t.conversation_language for t in traces})
    versions = sorted({t.agent_version for t in traces})
    synthetic_calls = sum(1 for t in traces if t.is_synthetic)

    def _safe_mean(vals: list[float | None]) -> float | None:
        valid = [float(v) for v in vals if v is not None]
        return round(float(mean(valid)), 4) if valid else None

    task_vals = [1.0 if e.task_completed else 0.0 for e in evaluations if e.task_completed is not None]
    task_rate = round(float(mean(task_vals)), 4) if task_vals else None

    failure_counts: dict[str, int] = {}
    for f in failures:
        failure_counts[f.category] = failure_counts.get(f.category, 0) + 1

    latency_percentiles = {
        "stt_latency_ms": compute_percentile_stats([e.latency.stt_latency_ms for e in evaluations]),
        "llm_ttft_ms": compute_percentile_stats([e.latency.llm_ttft_ms for e in evaluations]),
        "llm_completion_ms": compute_percentile_stats([e.latency.llm_completion_ms for e in evaluations]),
        "tts_ttfa_ms": compute_percentile_stats([e.latency.tts_ttfa_ms for e in evaluations]),
        "tts_completion_ms": compute_percentile_stats([e.latency.tts_completion_ms for e in evaluations]),
        "end_to_end_ms": compute_percentile_stats([e.latency.end_to_end_ms for e in evaluations]),
        "total_call_duration_ms": compute_percentile_stats(
            [e.latency.total_call_duration_ms for e in evaluations]
        ),
    }

    return MetricsSummaryResponse(
        total_calls=len(traces),
        evaluated_calls=len(evaluations),
        synthetic_calls=synthetic_calls,
        languages=languages,
        agent_versions=versions,
        mean_wer=_safe_mean([e.wer for e in evaluations]),
        mean_cer=_safe_mean([e.cer for e in evaluations]),
        mean_field_accuracy=_safe_mean([e.field_exact_match_accuracy for e in evaluations]),
        mean_required_completeness=_safe_mean([e.required_field_completeness for e in evaluations]),
        task_completion_rate=task_rate,
        mean_error_rate=_safe_mean([e.error_rate for e in evaluations]),
        total_interruptions=sum(e.interruption_count for e in evaluations),
        total_failures=len(failures),
        failure_counts_by_category=failure_counts,
        latency_percentiles=latency_percentiles,
    )


def load_golden_dataset(path: Path | None = None) -> list[GoldenTestCase]:
    """Load golden dataset test cases from JSON."""
    target = path or settings.golden_dataset_path
    if not target.exists():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [GoldenTestCase.model_validate(item) for item in raw]


def compare_versions(
    db: DatabaseManager,
    baseline_version: str,
    candidate_version: str,
    use_golden_dataset: bool = True,
) -> VersionComparisonResult:
    """Run regression comparison between two agent versions."""
    golden = load_golden_dataset() if use_golden_dataset else []
    traces = db.list_traces()
    return run_version_comparison(
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        golden_cases=golden,
        traces=traces,
    )


def seed_sample_data_if_empty(db: DatabaseManager) -> int:
    """Seed sample traces into SQLite on first run if database is empty."""
    if db.list_traces(limit=1):
        return 0
    sample_path = settings.sample_traces_path
    if not sample_path.exists():
        logger.warning("Sample traces file not found at %s", sample_path)
        return 0
    raw = sample_path.read_text(encoding="utf-8")
    res = ingest_traces_from_text(raw, db)
    run_evaluations(db)
    logger.info("Seeded %d sample traces into database", res.ingested_count)
    return res.ingested_count
