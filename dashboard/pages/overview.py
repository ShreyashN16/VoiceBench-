"""Overview — Engineering Command Center for VoiceBench."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from backend.database.db import DatabaseManager
from backend.services.evaluation_service import get_metrics_summary
from dashboard.components.charts import (
    call_volume_over_time_chart,
    failure_category_chart,
    language_distribution_chart,
    latency_distribution_chart,
    stage_latency_bar_chart,
    version_performance_chart,
)
from dashboard.components.kpi_cards import fmt_ms, fmt_pct, render_kpi_card
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_section_header,
    render_synthetic_banner,
    status_badge_html,
)


def _navigate(page_name: str, call_id: str | None = None) -> None:
    if call_id:
        st.session_state["selected_call_id"] = call_id
    st.session_state["active_page"] = page_name
    st.rerun()


def render_overview(db: DatabaseManager) -> None:
    render_page_header(
        "VoiceBench Overview",
        "Monitor, inspect, and improve your voice AI systems.",
    )

    # Primary quick actions
    a1, a2, a3, _ = st.columns([1.2, 1.3, 1.3, 3.2])
    with a1:
        if st.button("Upload Traces", type="primary", use_container_width=True, key="ov_btn_upload"):
            _navigate("Data Ingestion")
    with a2:
        if st.button("Analyze Recording", use_container_width=True, key="ov_btn_audio"):
            _navigate("Audio Lab")
    with a3:
        if st.button("Run Regression", use_container_width=True, key="ov_btn_reg"):
            _navigate("Regression Testing")

    summary = get_metrics_summary(db)
    render_synthetic_banner(summary.synthetic_calls, summary.total_calls, context="workspace traces")

    if summary.total_calls == 0:
        render_empty_state(
            "No traces ingested yet",
            "Upload JSON/JSONL traces in Data Ingestion or analyze a recording in Audio Lab to populate metrics.",
        )
        return

    traces = db.list_traces(limit=2000)
    evaluations = db.list_evaluations()
    failures = db.list_failures()
    eval_by_call = {e.call_id: e for e in evaluations}

    # Compute exact, non-fabricated call outcome counts
    annotated_calls = [e for e in evaluations if e.task_completed is not None]
    successful_calls = sum(1 for e in evaluations if e.task_completed is True and len(e.failures) == 0)
    failed_calls = sum(1 for e in evaluations if len(e.failures) > 0 or e.error_count > 0 or e.task_completed is False)
    clean_calls = sum(1 for e in evaluations if len(e.failures) == 0 and e.error_count == 0)

    e2e_stats = summary.latency_percentiles.get("end_to_end_ms")
    wer_measured = sum(1 for e in evaluations if e.wer is not None)
    field_measured = sum(1 for e in evaluations if e.field_exact_match_accuracy is not None)
    coverage_pct = (
        (sum(1 for e in evaluations if e.wer is not None or e.task_completed is not None or e.field_exact_match_accuracy is not None) / summary.total_calls)
        if summary.total_calls > 0
        else None
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card(
            "Total Calls Analyzed",
            str(summary.total_calls),
            f"{summary.evaluated_calls} evaluated · {len(summary.agent_versions)} versions",
            f"{len(summary.languages)} langs",
            "info",
            sample_info=f"synthetic={summary.synthetic_calls}",
        )
    with c2:
        render_kpi_card(
            "Successful Calls",
            str(successful_calls if annotated_calls else clean_calls),
            f"Clean (0 findings): {clean_calls}/{summary.evaluated_calls}",
            "Verified" if annotated_calls else "No ground truth",
            "ok" if (successful_calls if annotated_calls else clean_calls) > 0 else "neutral",
            sample_info=f"task_gt n={len(annotated_calls)}/{summary.total_calls}",
        )
    with c3:
        render_kpi_card(
            "Failed Calls",
            str(failed_calls),
            f"{summary.total_failures} total findings · {summary.total_interruptions} barge-ins",
            "Attention" if failed_calls > 0 else "Clean",
            "err" if failed_calls > 0 else "ok",
            sample_info=f"n={summary.evaluated_calls} evaluated",
        )
    with c4:
        render_kpi_card(
            "Mean Latency",
            fmt_ms(e2e_stats.mean_ms if e2e_stats else None),
            f"P50: {fmt_ms(e2e_stats.p50_ms if e2e_stats else None)}",
            sample_info=f"n={e2e_stats.count if e2e_stats else 0} · miss={e2e_stats.missing_count if e2e_stats else summary.total_calls}",
            tooltip="Mean measured end-to-end turn latency. Missing telemetry is never treated as 0 ms.",
        )
    with c5:
        render_kpi_card(
            "P95 Latency",
            fmt_ms(e2e_stats.p95_ms if e2e_stats else None),
            f"P90: {fmt_ms(e2e_stats.p90_ms if e2e_stats else None)}",
            sample_info=f"n={e2e_stats.count if e2e_stats else 0} measured",
            tooltip="95th percentile of measured end-to-end latencies.",
        )
    with c6:
        render_kpi_card(
            "Eval Coverage",
            fmt_pct(coverage_pct),
            f"WER: {wer_measured}/{summary.total_calls} · Fields: {field_measured}/{summary.total_calls}",
            "Coverage",
            "cyan" if (coverage_pct or 0) >= 0.7 else "warn",
            sample_info=f"mean WER={fmt_pct(summary.mean_wer)}",
        )

    eval_rows = [
        {
            "call_id": e.call_id,
            "agent_version": e.agent_version,
            "language": e.conversation_language,
            "wer": e.wer,
            "field_acc": e.field_exact_match_accuracy,
            "task_completed": e.task_completed,
            "turns": e.turn_count,
            "interruptions": e.interruption_count,
            "failures": len(e.failures),
            "stt_latency_ms": e.latency.stt_latency_ms,
            "llm_ttft_ms": e.latency.llm_ttft_ms,
            "llm_completion_ms": e.latency.llm_completion_ms,
            "tts_ttfa_ms": e.latency.tts_ttfa_ms,
            "tts_completion_ms": e.latency.tts_completion_ms,
            "end_to_end_ms": e.latency.end_to_end_ms,
        }
        for e in evaluations
    ]
    df_eval = pd.DataFrame(eval_rows)

    trace_rows = []
    for t in traces:
        ev = eval_by_call.get(t.call_id)
        if ev is None:
            st_lbl = "Unevaluated"
        elif len(ev.failures) > 0 or ev.error_count > 0 or ev.task_completed is False:
            st_lbl = "Issues"
        else:
            st_lbl = "Clean"
        trace_rows.append(
            {
                "call_id": t.call_id,
                "session_id": t.session_id,
                "timestamp": t.timestamp.isoformat(),
                "language": t.conversation_language,
                "agent_version": t.agent_version,
                "status_label": st_lbl,
                "event_count": len(t.events),
                "e2e_ms": ev.latency.end_to_end_ms if ev else None,
                "failures": len(ev.failures) if ev else 0,
            }
        )
    df_traces = pd.DataFrame(trace_rows)

    # Row 1 Charts: Volume + Latency Distribution
    r1_l, r1_r = st.columns(2)
    with r1_l:
        st.plotly_chart(call_volume_over_time_chart(df_traces), use_container_width=True)
    with r1_r:
        st.plotly_chart(latency_distribution_chart(df_eval), use_container_width=True)

    # Row 2 Charts: Stage Latency + Failures
    r2_l, r2_r = st.columns(2)
    with r2_l:
        if not df_eval.empty:
            st.plotly_chart(stage_latency_bar_chart(df_eval), use_container_width=True)
    with r2_r:
        st.plotly_chart(failure_category_chart(summary.failure_counts_by_category), use_container_width=True)

    # Row 3 Charts: Language Distribution + Version Performance
    r3_l, r3_r = st.columns(2)
    with r3_l:
        lang_counts: dict[str, int] = {}
        for t in traces:
            lang_counts[t.conversation_language] = lang_counts.get(t.conversation_language, 0) + 1
        st.plotly_chart(language_distribution_chart(lang_counts), use_container_width=True)
    with r3_r:
        if not df_eval.empty:
            st.plotly_chart(version_performance_chart(df_eval), use_container_width=True)

    # Bottom Columns: Recent Traces & Recent Failures
    b_left, b_right = st.columns([1.25, 1])
    with b_left:
        render_section_header("Recent Traces", f"Showing latest {min(8, len(df_traces))}")
        if not df_traces.empty:
            recent_df = df_traces.head(8).copy()
            recent_df["measured_latency"] = recent_df["e2e_ms"].apply(lambda v: fmt_ms(v) if pd.notna(v) else "N/A")
            st.dataframe(
                recent_df[["call_id", "language", "agent_version", "status_label", "measured_latency", "event_count", "timestamp"]],
                use_container_width=True,
                hide_index=True,
            )
            sel_recent = st.selectbox(
                "Jump to Trace Explorer",
                recent_df["call_id"].tolist(),
                key="ov_jump_trace_sel",
            )
            if st.button("Inspect Selected Trace →", key="ov_jump_trace_btn"):
                _navigate("Trace Explorer", call_id=sel_recent)

    with b_right:
        render_section_header("Recent Failure Findings", f"{len(failures)} total")
        if not failures:
            render_empty_state("No failures recorded", "All evaluated traces passed deterministic failure checks.")
        else:
            for idx, f in enumerate(failures[:5]):
                sev_kind = "err" if f.severity in {"critical", "high"} else "warn"
                conf_kind = "info" if f.confidence == "confirmed" else "neutral"
                st.markdown(
                    f"""
                    <div class="vb-finding-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
                            <strong style="font-size:13px;color:#EDF2FC;">{html.escape(f.category)}</strong>
                            <div>
                                {status_badge_html(f.severity.upper(), sev_kind)}
                                {status_badge_html(f.confidence.upper(), conf_kind)}
                            </div>
                        </div>
                        <div style="font-size:12px;color:#9AAAC2;margin-bottom:6px;">{html.escape(f.evidence)}</div>
                        <div class="vb-mono" style="font-size:11px;color:#7284A3;">Call: {html.escape(f.call_id)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Investigate {f.call_id}", key=f"ov_fail_jump_{idx}"):
                    _navigate("Trace Explorer", call_id=f.call_id)
