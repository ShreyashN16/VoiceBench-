"""Regression Testing — Direction-Aware Agent Version Comparison Workspace."""

from __future__ import annotations

import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.database.db import DatabaseManager
from backend.models.schemas import ConversationTrace, GoldenTestCase
from backend.services.evaluation_service import compare_versions, load_golden_dataset
from backend.services.trace_reconstructor import reconstruct_timeline
from dashboard.components.kpi_cards import fmt_ms, fmt_pct, render_kpi_card
from dashboard.components.reports import build_regression_html_report
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_section_header,
    render_synthetic_banner,
    status_badge_html,
)
from dashboard.styles import PALETTE, apply_plotly_theme


def _extract_fields(trace: ConversationTrace | None) -> dict:
    if trace is None:
        return {}
    out: dict = {}
    for ev in trace.events:
        ef = (ev.metadata or {}).get("extracted_fields")
        if isinstance(ef, dict):
            out.update(ef)
    return out


def _extract_outcome_state(trace: ConversationTrace | None) -> tuple[str | None, str | None]:
    if trace is None:
        return None, None
    out, st_val = None, None
    for ev in trace.events:
        meta = ev.metadata or {}
        if meta.get("task_outcome") is not None:
            out = str(meta["task_outcome"])
        if meta.get("conversation_state") is not None:
            st_val = str(meta["conversation_state"])
    return out, st_val


def _direction_badge(delta: float | None, lower_is_better: bool) -> tuple[str, str]:
    if delta is None or abs(delta) < 1e-6:
        return "Neutral", "neutral"
    improved = delta < 0 if lower_is_better else delta > 0
    return ("Improved", "ok") if improved else ("Regressed", "err")


def render_version_comparison(db: DatabaseManager) -> None:
    render_page_header(
        "Regression Testing",
        "Compare baseline vs candidate agent versions deterministically across the multilingual Golden Dataset or paired database traces.",
    )

    golden_cases = load_golden_dataset()
    traces = db.list_traces(limit=2000)

    # Collect available versions from golden dataset & DB
    available_versions: set[str] = set()
    for gc in golden_cases:
        if gc.v1_trace:
            available_versions.add(gc.v1_trace.agent_version)
        if gc.v2_trace:
            available_versions.add(gc.v2_trace.agent_version)
    for t in traces:
        available_versions.add(t.agent_version)
    ver_list = sorted(available_versions) or ["v1.2.0", "v1.3.0"]

    c1, c2, c3, c4 = st.columns([1, 1, 1.5, 0.9])
    with c1:
        b_idx = ver_list.index("v1.2.0") if "v1.2.0" in ver_list else 0
        baseline = st.selectbox("Baseline Version", ver_list, index=b_idx, key="reg_baseline")
    with c2:
        c_idx = ver_list.index("v1.3.0") if "v1.3.0" in ver_list else min(1, len(ver_list) - 1)
        candidate = st.selectbox("Candidate Version", ver_list, index=c_idx, key="reg_candidate")
    with c3:
        dataset_choice = st.selectbox(
            "Benchmark Dataset",
            [
                f"Multilingual Golden Dataset ({len(golden_cases)} synthetic cases)",
                "Paired Database Traces (by scenario & language)",
            ],
            key="reg_dataset_choice",
        )
    with c4:
        st.markdown("<div style='padding-top:26px;'></div>", unsafe_allow_html=True)
        run_clicked = st.button("Run Comparison", type="primary", use_container_width=True, key="reg_run_btn")

    use_golden = dataset_choice.startswith("Multilingual Golden")
    if use_golden:
        render_synthetic_banner(
            len(golden_cases),
            len(golden_cases),
            context="golden dataset regression fixtures",
        )

    if baseline == candidate:
        st.warning("Baseline and Candidate versions must be different.")
        return

    res = compare_versions(
        db=db,
        baseline_version=baseline,
        candidate_version=candidate,
        use_golden_dataset=use_golden,
    )
    if run_clicked:
        st.toast(f"Compared {baseline} vs {candidate} across {res.baseline.case_count} paired cases.")

    if res.baseline.case_count == 0:
        render_empty_state(
            "No paired test cases found",
            f"No paired cases exist between '{baseline}' and '{candidate}' in the selected dataset.",
        )
        return

    # KPI Summary Cards (direction-aware)
    d = res.deltas
    wer_lbl, wer_kind = _direction_badge(d.get("wer_delta"), lower_is_better=True)
    cer_delta = (
        round(res.candidate.mean_cer - res.baseline.mean_cer, 4)
        if res.candidate.mean_cer is not None and res.baseline.mean_cer is not None
        else None
    )
    facc_lbl, facc_kind = _direction_badge(d.get("field_accuracy_delta"), lower_is_better=False)
    tc_lbl, tc_kind = _direction_badge(d.get("task_completion_delta"), lower_is_better=False)
    lat_lbl, lat_kind = _direction_badge(d.get("p50_latency_delta_ms"), lower_is_better=True)
    err_lbl, err_kind = _direction_badge(d.get("error_rate_delta"), lower_is_better=True)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        wd = d.get("wer_delta")
        render_kpi_card(
            "Mean WER (↓ better)",
            fmt_pct(res.candidate.mean_wer, "Not measured"),
            f"Base: {fmt_pct(res.baseline.mean_wer)} · Δ {wd:+.2%}" if wd is not None else "Not measured",
            wer_lbl,
            wer_kind,
        )
    with k2:
        render_kpi_card(
            "Field Exact Match (↑)",
            fmt_pct(res.candidate.mean_field_accuracy, "Not measured"),
            f"Base: {fmt_pct(res.baseline.mean_field_accuracy)} · Δ {d['field_accuracy_delta']:+.2%}" if d.get("field_accuracy_delta") is not None else "",
            facc_lbl,
            facc_kind,
        )
    with k3:
        render_kpi_card(
            "Task Completion (↑)",
            fmt_pct(res.candidate.task_completion_rate, "Not measured"),
            f"Base: {fmt_pct(res.baseline.task_completion_rate)} · Δ {d['task_completion_delta']:+.2%}" if d.get("task_completion_delta") is not None else "",
            tc_lbl,
            tc_kind,
        )
    with k4:
        render_kpi_card(
            "P50 E2E Latency (↓)",
            fmt_ms(res.candidate.p50_e2e_latency_ms),
            f"Base: {fmt_ms(res.baseline.p50_e2e_latency_ms)} · Δ {d['p50_latency_delta_ms']:+.0f} ms" if d.get("p50_latency_delta_ms") is not None else "",
            lat_lbl,
            lat_kind,
        )
    with k5:
        render_kpi_card(
            "Error Event Rate (↓)",
            fmt_pct(res.candidate.mean_error_rate),
            f"Base: {fmt_pct(res.baseline.mean_error_rate)} · Δ {d['error_rate_delta']:+.2%}" if d.get("error_rate_delta") is not None else "",
            err_lbl,
            err_kind,
        )
    with k6:
        vs = res.verdict_summary
        render_kpi_card(
            "Case Verdicts",
            f"{vs['improved']} Improved",
            f"Regressed: {vs['regressed']} · Unchanged: {vs['unchanged']} · Mixed: {vs['mixed']}",
            f"n={res.baseline.case_count}" + (" (Synthetic)" if use_golden else ""),
            "info",
        )

    # Metric-by-metric comparison table
    render_section_header("Metric-by-Metric Comparison")
    metric_rows = [
        ("Mean WER", "Lower is better", fmt_pct(res.baseline.mean_wer, "Not measured"), fmt_pct(res.candidate.mean_wer, "Not measured"), f"{d['wer_delta']:+.2%}" if d.get("wer_delta") is not None else "N/A", wer_lbl),
        ("Mean CER", "Lower is better", fmt_pct(res.baseline.mean_cer, "Not measured"), fmt_pct(res.candidate.mean_cer, "Not measured"), f"{cer_delta:+.2%}" if cer_delta is not None else "N/A", _direction_badge(cer_delta, True)[0]),
        ("Field Exact-Match Accuracy", "Higher is better", fmt_pct(res.baseline.mean_field_accuracy, "Not measured"), fmt_pct(res.candidate.mean_field_accuracy, "Not measured"), f"{d['field_accuracy_delta']:+.2%}" if d.get("field_accuracy_delta") is not None else "N/A", facc_lbl),
        ("Task Completion Rate", "Higher is better", fmt_pct(res.baseline.task_completion_rate, "Not measured"), fmt_pct(res.candidate.task_completion_rate, "Not measured"), f"{d['task_completion_delta']:+.2%}" if d.get("task_completion_delta") is not None else "N/A", tc_lbl),
        ("P50 E2E Latency", "Lower is better", fmt_ms(res.baseline.p50_e2e_latency_ms), fmt_ms(res.candidate.p50_e2e_latency_ms), f"{d['p50_latency_delta_ms']:+.0f} ms" if d.get("p50_latency_delta_ms") is not None else "N/A", lat_lbl),
        ("P95 E2E Latency", "Lower is better", fmt_ms(res.baseline.p95_e2e_latency_ms), fmt_ms(res.candidate.p95_e2e_latency_ms), f"{d['p95_latency_delta_ms']:+.0f} ms" if d.get("p95_latency_delta_ms") is not None else "N/A", _direction_badge(d.get("p95_latency_delta_ms"), True)[0]),
        ("Error Event Rate", "Lower is better", fmt_pct(res.baseline.mean_error_rate), fmt_pct(res.candidate.mean_error_rate), f"{d['error_rate_delta']:+.2%}" if d.get("error_rate_delta") is not None else "N/A", err_lbl),
    ]
    st.dataframe(
        pd.DataFrame(metric_rows, columns=["Metric", "Direction", baseline, candidate, "Delta", "Status"]),
        use_container_width=True,
        hide_index=True,
    )

    case_df = pd.DataFrame([c.model_dump() for c in res.cases])

    # Per-Language Breakdown + Chart
    col_lang, col_chart = st.columns([1, 1.35])
    with col_lang:
        render_section_header("Per-Language Breakdown")
        lang_rows = []
        for lang_code, grp in case_df.groupby("language"):
            b_w = grp["baseline_wer"].dropna().mean() if not grp["baseline_wer"].dropna().empty else None
            c_w = grp["candidate_wer"].dropna().mean() if not grp["candidate_wer"].dropna().empty else None
            b_f = grp["baseline_field_acc"].dropna().mean() if not grp["baseline_field_acc"].dropna().empty else None
            c_f = grp["candidate_field_acc"].dropna().mean() if not grp["candidate_field_acc"].dropna().empty else None
            lang_rows.append(
                {
                    "language": lang_code,
                    "cases": len(grp),
                    "base_wer": fmt_pct(b_w, "N/A"),
                    "cand_wer": fmt_pct(c_w, "N/A"),
                    "base_field": fmt_pct(b_f, "N/A"),
                    "cand_field": fmt_pct(c_f, "N/A"),
                    "improved": int((grp["verdict"] == "improved").sum()),
                    "regressed": int((grp["verdict"] == "regressed").sum()),
                }
            )
        st.dataframe(pd.DataFrame(lang_rows), use_container_width=True, hide_index=True)

    with col_chart:
        fig = go.Figure()
        fig.add_trace(go.Bar(name=baseline, x=case_df["test_id"], y=case_df["baseline_e2e_ms"], marker_color=PALETTE["text_muted"]))
        fig.add_trace(go.Bar(name=candidate, x=case_df["test_id"], y=case_df["candidate_e2e_ms"], marker_color=PALETTE["accent"]))
        fig.update_layout(barmode="group", xaxis_title="Test Case", yaxis_title="E2E Latency (ms)")
        st.plotly_chart(apply_plotly_theme(fig, height=300, title="Per-Case E2E Latency Comparison"), use_container_width=True)

    # Exportable Light Reports
    exp_c1, exp_c2, _ = st.columns([1.2, 1.2, 2.6])
    with exp_c1:
        st.download_button(
            "Export Light HTML Report",
            data=build_regression_html_report(res, is_synthetic=use_golden),
            file_name=f"voicebench_regression_{baseline}_vs_{candidate}.html",
            mime="text/html",
            use_container_width=True,
        )
    with exp_c2:
        st.download_button(
            "Export Comparison JSON",
            data=res.model_dump_json(indent=2),
            file_name=f"voicebench_regression_{baseline}_vs_{candidate}.json",
            mime="application/json",
            use_container_width=True,
        )

    # Individual Test-Case Matrix & Inspector
    render_section_header("Individual Test-Case Results", f"{len(case_df)} cases")
    st.dataframe(case_df, use_container_width=True, hide_index=True)

    render_section_header("Test Case Inspector")
    sel_tid = st.selectbox("Select Test Case to Inspect Side-by-Side", case_df["test_id"].tolist(), key="reg_case_inspect")
    case_row = next(c for c in res.cases if c.test_id == sel_tid)
    golden_map: dict[str, GoldenTestCase] = {g.test_id: g for g in golden_cases}
    gc_match = golden_map.get(sel_tid)

    b_trace: ConversationTrace | None = None
    c_trace: ConversationTrace | None = None
    if gc_match and gc_match.v1_trace and gc_match.v2_trace:
        tmap = {gc_match.v1_trace.agent_version: gc_match.v1_trace, gc_match.v2_trace.agent_version: gc_match.v2_trace}
        b_trace = tmap.get(baseline)
        c_trace = tmap.get(candidate)

    b_tl = reconstruct_timeline(b_trace) if b_trace else None
    c_tl = reconstruct_timeline(c_trace) if c_trace else None
    b_out, b_st = _extract_outcome_state(b_trace)
    c_out, c_st = _extract_outcome_state(c_trace)

    v_kind = {"improved": "ok", "regressed": "err", "mixed": "warn", "unchanged": "neutral"}[case_row.verdict]
    st.markdown(
        f"""
        <div class="vb-card" style="margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <div><strong class="vb-mono">{html.escape(case_row.test_id)}</strong> · <span style="color:#35D5D0;">{html.escape(case_row.language)}</span> · <span style="color:#9AAAC2;">{html.escape(case_row.scenario)}</span></div>
                {status_badge_html(case_row.verdict.upper(), v_kind)}
            </div>
            <div style="font-size:13px;color:#EDF2FC;"><strong>Reference Transcript:</strong> {html.escape(gc_match.reference_transcript if gc_match else "N/A")}</div>
            <div style="font-size:12px;color:#9AAAC2;margin-top:4px;"><strong>Expected Outcome:</strong> <code>{html.escape(gc_match.expected_task_outcome if gc_match else "N/A")}</code> &nbsp;|&nbsp; <strong>Expected State:</strong> <code>{html.escape(gc_match.expected_conversation_state if gc_match else "N/A")}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_b, col_c = st.columns(2)
    with col_b:
        st.markdown(f"**Baseline (`{baseline}`)**")
        st.write(f"WER: `{fmt_pct(case_row.baseline_wer)}` · Field Match: `{fmt_pct(case_row.baseline_field_acc)}` · E2E: `{fmt_ms(case_row.baseline_e2e_ms)}` · Completed: `{case_row.baseline_completed}`")
        st.text_area("Baseline STT Output", value=" ".join(b_tl.user_transcripts) if b_tl else "N/A", disabled=True, height=70, key=f"reg_b_stt_{sel_tid}")
        st.text_area("Baseline LLM Response", value=" ".join(b_tl.ai_responses) if b_tl else "N/A", disabled=True, height=70, key=f"reg_b_llm_{sel_tid}")
        st.caption(f"Observed Outcome: `{b_out}` | State: `{b_st}`")
        st.json({"expected_fields": gc_match.expected_extracted_fields if gc_match else {}, "baseline_extracted": _extract_fields(b_trace)})

    with col_c:
        st.markdown(f"**Candidate (`{candidate}`)**")
        st.write(f"WER: `{fmt_pct(case_row.candidate_wer)}` · Field Match: `{fmt_pct(case_row.candidate_field_acc)}` · E2E: `{fmt_ms(case_row.candidate_e2e_ms)}` · Completed: `{case_row.candidate_completed}`")
        st.text_area("Candidate STT Output", value=" ".join(c_tl.user_transcripts) if c_tl else "N/A", disabled=True, height=70, key=f"reg_c_stt_{sel_tid}")
        st.text_area("Candidate LLM Response", value=" ".join(c_tl.ai_responses) if c_tl else "N/A", disabled=True, height=70, key=f"reg_c_llm_{sel_tid}")
        st.caption(f"Observed Outcome: `{c_out}` | State: `{c_st}`")
        st.json({"expected_fields": gc_match.expected_extracted_fields if gc_match else {}, "candidate_extracted": _extract_fields(c_trace)})
