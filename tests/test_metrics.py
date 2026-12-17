"""Unit tests for deterministic metrics: WER, CER, extraction, task completion, and latency."""

from __future__ import annotations

from backend.evaluator.cer import compute_cer
from backend.evaluator.extraction import evaluate_structured_extraction
from backend.evaluator.latency import analyze_call_latency, compute_percentile_stats
from backend.evaluator.task_completion import evaluate_task_completion
from backend.evaluator.wer import compute_wer, compute_wer_details
from backend.services.trace_reconstructor import reconstruct_timeline
from tests.conftest import make_trace


def test_wer_exact_and_edits() -> None:
    assert compute_wer("Book a flight to Pune", "book a flight to pune!") == 0.0
    details = compute_wer_details("Book a flight to Pune", "Book the flight Pune")
    assert details is not None
    assert details.substitutions == 1
    assert details.deletions == 1
    assert details.wer == 0.4


def test_wer_multilingual_devanagari_and_missing() -> None:
    assert compute_wer("कोथरूड भागात पाणी नाही", "कोथरूड भागात पाणी नाही") == 0.0
    assert compute_wer(None, "hello") is None
    assert compute_wer("", "hello") is None


def test_cer_computation() -> None:
    assert compute_cer("hello", "hello") == 0.0
    cer = compute_cer("cat", "cut")
    assert cer is not None and abs(cer - 0.3333) < 0.001
    assert compute_cer(None, "abc") is None


def test_structured_extraction_accuracy_and_completeness() -> None:
    res = evaluate_structured_extraction(
        expected_fields={"intent": "book_appointment", "city": "Pune"},
        actual_fields={"Intent": "book_appointment", "city": "Mumbai"},
        required_fields=["intent", "city", "date"],
    )
    assert res.exact_match_accuracy == 0.5
    assert res.required_completeness == round(2 / 3, 4)


def test_task_completion_deterministic() -> None:
    trace = make_trace(expected_outcome="booked", expected_state="closed")
    tl = reconstruct_timeline(trace)
    res = evaluate_task_completion(trace, tl)
    assert res.completed is True
    assert res.score == 1.0

    trace_no_gt = make_trace()
    res_no_gt = evaluate_task_completion(trace_no_gt, reconstruct_timeline(trace_no_gt))
    assert res_no_gt.completed is None


def test_latency_missing_vs_zero() -> None:
    stats = compute_percentile_stats([None, 0.0, 100.0, 200.0, 300.0])
    assert stats.count == 4
    assert stats.missing_count == 1
    assert stats.zero_count == 1
    assert stats.min_ms == 0.0
    assert stats.p50_ms == 150.0
    assert stats.p95_ms is not None

    trace = make_trace()
    lat = analyze_call_latency(reconstruct_timeline(trace))
    assert lat.stt_latency_ms == 300.0
    assert lat.llm_ttft_ms == 150.0
    assert lat.llm_completion_ms == 600.0
    assert lat.tts_ttfa_ms == 110.0
    assert lat.tts_completion_ms == 350.0
    assert lat.end_to_end_ms == 1250.0
