"""Regression runner comparing two agent versions against the same test cases."""

from __future__ import annotations

from statistics import mean
from typing import Any

from backend.evaluator.cer import compute_cer
from backend.evaluator.extraction import evaluate_structured_extraction
from backend.evaluator.latency import analyze_call_latency, compute_percentile_stats
from backend.evaluator.task_completion import evaluate_task_completion
from backend.evaluator.wer import compute_wer
from backend.models.schemas import (
    ConversationTrace,
    GoldenTestCase,
    VersionComparisonCaseDelta,
    VersionComparisonResult,
    VersionMetricsSnapshot,
)
from backend.services.trace_reconstructor import reconstruct_timeline


def _extract_fields_from_trace(trace: ConversationTrace) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for ev in trace.events:
        ef = (ev.metadata or {}).get("extracted_fields")
        if isinstance(ef, dict):
            merged.update(ef)
    return merged


def _eval_single_trace(
    trace: ConversationTrace,
    reference_transcript: str | None,
    expected_fields: dict[str, Any] | None,
    required_fields: list[str] | None,
    expected_outcome: str | None,
) -> dict[str, Any]:
    timeline = reconstruct_timeline(trace)
    latency = analyze_call_latency(timeline)
    hyp = " ".join(timeline.user_transcripts) if timeline.user_transcripts else None
    wer_val = compute_wer(reference_transcript, hyp)
    cer_val = compute_cer(reference_transcript, hyp)
    actual_fields = _extract_fields_from_trace(trace)
    ext = evaluate_structured_extraction(expected_fields, actual_fields, required_fields)
    task = evaluate_task_completion(trace, timeline, expected_outcome_override=expected_outcome)
    err_rate = round(timeline.error_count / max(len(timeline.ordered_events), 1), 4)
    return {
        "wer": wer_val,
        "cer": cer_val,
        "field_acc": ext.exact_match_accuracy,
        "completed": task.completed,
        "e2e_ms": latency.end_to_end_ms,
        "error_rate": err_rate,
    }


def _avg(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(float(mean(clean)), 4) if clean else None


def run_version_comparison(
    baseline_version: str,
    candidate_version: str,
    golden_cases: list[GoldenTestCase] | None = None,
    traces: list[ConversationTrace] | None = None,
) -> VersionComparisonResult:
    """Compare baseline_version vs candidate_version on paired test cases."""
    paired: list[tuple[str, str, str, str | None, dict[str, Any] | None, list[str] | None, str | None, ConversationTrace, ConversationTrace]] = []

    if golden_cases:
        for gc in golden_cases:
            if gc.v1_trace and gc.v2_trace:
                t_map = {
                    gc.v1_trace.agent_version: gc.v1_trace,
                    gc.v2_trace.agent_version: gc.v2_trace,
                }
                if baseline_version in t_map and candidate_version in t_map:
                    paired.append(
                        (
                            gc.test_id,
                            gc.language,
                            gc.scenario,
                            gc.reference_transcript,
                            gc.expected_extracted_fields,
                            gc.required_fields,
                            gc.expected_task_outcome,
                            t_map[baseline_version],
                            t_map[candidate_version],
                        )
                    )

    if not paired and traces:
        by_scenario: dict[tuple[str, str], dict[str, ConversationTrace]] = {}
        for tr in traces:
            key = (tr.scenario or tr.call_id, tr.conversation_language)
            by_scenario.setdefault(key, {})[tr.agent_version] = tr
        for (scenario, lang), ver_map in by_scenario.items():
            if baseline_version in ver_map and candidate_version in ver_map:
                b_tr = ver_map[baseline_version]
                c_tr = ver_map[candidate_version]
                paired.append(
                    (
                        scenario,
                        lang,
                        scenario,
                        b_tr.reference_transcript or c_tr.reference_transcript,
                        b_tr.expected_fields or c_tr.expected_fields,
                        b_tr.required_fields or c_tr.required_fields,
                        b_tr.expected_outcome or c_tr.expected_outcome,
                        b_tr,
                        c_tr,
                    )
                )

    case_deltas: list[VersionComparisonCaseDelta] = []
    b_wers, c_wers = [], []
    b_cers, c_cers = [], []
    b_faccs, c_faccs = [], []
    b_comps, c_comps = [], []
    b_e2es, c_e2es = [], []
    b_errs, c_errs = [], []
    verdict_summary = {"improved": 0, "regressed": 0, "unchanged": 0, "mixed": 0}

    for test_id, lang, scenario, ref, exp_f, req_f, exp_out, b_tr, c_tr in paired:
        b_res = _eval_single_trace(b_tr, ref, exp_f, req_f, exp_out)
        c_res = _eval_single_trace(c_tr, ref, exp_f, req_f, exp_out)

        b_wers.append(b_res["wer"])
        c_wers.append(c_res["wer"])
        b_cers.append(b_res["cer"])
        c_cers.append(c_res["cer"])
        b_faccs.append(b_res["field_acc"])
        c_faccs.append(c_res["field_acc"])
        b_comps.append(b_res["completed"])
        c_comps.append(c_res["completed"])
        b_e2es.append(b_res["e2e_ms"])
        c_e2es.append(c_res["e2e_ms"])
        b_errs.append(b_res["error_rate"])
        c_errs.append(c_res["error_rate"])

        wer_delta = (
            round(c_res["wer"] - b_res["wer"], 4)
            if c_res["wer"] is not None and b_res["wer"] is not None
            else None
        )
        facc_delta = (
            round(c_res["field_acc"] - b_res["field_acc"], 4)
            if c_res["field_acc"] is not None and b_res["field_acc"] is not None
            else None
        )
        lat_delta = (
            round(c_res["e2e_ms"] - b_res["e2e_ms"], 2)
            if c_res["e2e_ms"] is not None and b_res["e2e_ms"] is not None
            else None
        )

        # Determine directional verdict
        improvements = 0
        regressions = 0
        if wer_delta is not None:
            if wer_delta < -0.02:
                improvements += 1
            elif wer_delta > 0.02:
                regressions += 1
        if facc_delta is not None:
            if facc_delta > 0.02:
                improvements += 1
            elif facc_delta < -0.02:
                regressions += 1
        if b_res["completed"] is not None and c_res["completed"] is not None:
            if c_res["completed"] and not b_res["completed"]:
                improvements += 1
            elif b_res["completed"] and not c_res["completed"]:
                regressions += 1
        if lat_delta is not None:
            if lat_delta < -150:
                improvements += 1
            elif lat_delta > 150:
                regressions += 1

        if improvements > 0 and regressions == 0:
            verdict = "improved"
        elif regressions > 0 and improvements == 0:
            verdict = "regressed"
        elif improvements > 0 and regressions > 0:
            verdict = "mixed"
        else:
            verdict = "unchanged"

        verdict_summary[verdict] += 1
        case_deltas.append(
            VersionComparisonCaseDelta(
                test_id=test_id,
                language=lang,
                scenario=scenario,
                baseline_wer=b_res["wer"],
                candidate_wer=c_res["wer"],
                wer_delta=wer_delta,
                baseline_field_acc=b_res["field_acc"],
                candidate_field_acc=c_res["field_acc"],
                field_acc_delta=facc_delta,
                baseline_completed=b_res["completed"],
                candidate_completed=c_res["completed"],
                baseline_e2e_ms=b_res["e2e_ms"],
                candidate_e2e_ms=c_res["e2e_ms"],
                latency_delta_ms=lat_delta,
                verdict=verdict,  # type: ignore[arg-type]
            )
        )

    b_lat_stats = compute_percentile_stats(b_e2es)
    c_lat_stats = compute_percentile_stats(c_e2es)

    def _comp_rate(vals: list[bool | None]) -> float | None:
        valid = [1.0 if v else 0.0 for v in vals if v is not None]
        return round(float(mean(valid)), 4) if valid else None

    baseline_snap = VersionMetricsSnapshot(
        agent_version=baseline_version,
        case_count=len(paired),
        mean_wer=_avg(b_wers),
        mean_cer=_avg(b_cers),
        mean_field_accuracy=_avg(b_faccs),
        task_completion_rate=_comp_rate(b_comps),
        p50_e2e_latency_ms=b_lat_stats.p50_ms,
        p95_e2e_latency_ms=b_lat_stats.p95_ms,
        mean_error_rate=_avg(b_errs),
    )
    candidate_snap = VersionMetricsSnapshot(
        agent_version=candidate_version,
        case_count=len(paired),
        mean_wer=_avg(c_wers),
        mean_cer=_avg(c_cers),
        mean_field_accuracy=_avg(c_faccs),
        task_completion_rate=_comp_rate(c_comps),
        p50_e2e_latency_ms=c_lat_stats.p50_ms,
        p95_e2e_latency_ms=c_lat_stats.p95_ms,
        mean_error_rate=_avg(c_errs),
    )

    def _delta(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round(b - a, 4)

    deltas = {
        "wer_delta": _delta(baseline_snap.mean_wer, candidate_snap.mean_wer),
        "field_accuracy_delta": _delta(baseline_snap.mean_field_accuracy, candidate_snap.mean_field_accuracy),
        "task_completion_delta": _delta(baseline_snap.task_completion_rate, candidate_snap.task_completion_rate),
        "p50_latency_delta_ms": _delta(baseline_snap.p50_e2e_latency_ms, candidate_snap.p50_e2e_latency_ms),
        "p95_latency_delta_ms": _delta(baseline_snap.p95_e2e_latency_ms, candidate_snap.p95_e2e_latency_ms),
        "error_rate_delta": _delta(baseline_snap.mean_error_rate, candidate_snap.mean_error_rate),
    }

    return VersionComparisonResult(
        baseline=baseline_snap,
        candidate=candidate_snap,
        deltas=deltas,
        verdict_summary=verdict_summary,
        cases=case_deltas,
    )
