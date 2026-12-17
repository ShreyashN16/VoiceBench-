"""Tests for golden dataset and version regression comparison."""

from __future__ import annotations

from backend.services.evaluation_service import load_golden_dataset
from backend.evaluator.regression import run_version_comparison


def test_golden_dataset_multilingual_coverage() -> None:
    cases = load_golden_dataset()
    assert len(cases) >= 15
    langs = {c.language for c in cases}
    assert {"en", "hi", "mr", "hinglish"}.issubset(langs)


def test_version_regression_comparison() -> None:
    cases = load_golden_dataset()
    res = run_version_comparison("v1.2.0", "v1.3.0", golden_cases=cases)
    assert res.baseline.case_count == len(cases)
    assert res.candidate.case_count == len(cases)
    assert res.deltas["p50_latency_delta_ms"] is not None
    assert res.deltas["p50_latency_delta_ms"] < 0  # v1.3.0 is faster at P50
    assert res.verdict_summary["improved"] > 0
    assert res.verdict_summary["regressed"] >= 1  # intentional regression case included
