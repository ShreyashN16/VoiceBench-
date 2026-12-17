"""Trace Explorer — Signature VoiceBench Distributed Trace & Event Inspector."""

from __future__ import annotations

import html
import math
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.database.db import DatabaseManager
from backend.evaluator.wer import compute_wer_details
from backend.models.schemas import ConversationTrace, EventType, TraceEvent
from backend.services.evaluation_service import evaluate_trace
from dashboard.components.kpi_cards import fmt_ms, fmt_pct, render_kpi_card
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_pipeline_flow,
    render_section_header,
    render_synthetic_banner,
    status_badge_html,
)
from dashboard.styles import PALETTE, apply_plotly_theme


def _build_event_index_rows(trace: ConversationTrace) -> list[dict[str, object]]:
    """Map raw events with their original source index and anomaly flags."""
    seen_ids: set[str] = set()
    dup_ids: set[str] = set()
    for ev in trace.events:
        if ev.event_id in seen_ids:
            dup_ids.add(ev.event_id)
        seen_ids.add(ev.event_id)

    # Detect out-of-order events in original sequence (among first occurrences)
    out_of_order_indices: set[int] = set()
    prev_ts = None
    for idx, ev in enumerate(trace.events):
        if prev_ts is not None and ev.timestamp < prev_ts:
            out_of_order_indices.add(idx)
        prev_ts = ev.timestamp

    rows = []
    for src_idx, ev in enumerate(trace.events):
        flags: list[str] = []
        if ev.event_id in dup_ids:
            flags.append("DUPLICATE_ID")
        if src_idx in out_of_order_indices:
            flags.append("OUT_OF_ORDER")
        st_lower = ev.status.lower()
        if st_lower == "timeout":
            flags.append("TIMEOUT")
        elif st_lower in {"error", "failed"} or ev.event_type == EventType.ERROR:
            flags.append("FAILED")

        req_id = (ev.metadata or {}).get("request_id") or (ev.metadata or {}).get("trace_id")
        rows.append(
            {
                "source_index": src_idx,
                "event_id": ev.event_id,
                "event_type": ev.event_type.value,
                "timestamp": ev.timestamp,
                "timestamp_iso": ev.timestamp.isoformat(),
                "duration_ms": ev.duration_ms,
                "duration_display": f"{ev.duration_ms:.1f} ms" if ev.duration_ms is not None else "Not available",
                "provider": ev.provider or "Not instrumented",
                "request_id": str(req_id) if req_id else "—",
                "status": ev.status,
                "flags": ", ".join(flags) if flags else "OK",
                "event": ev,
            }
        )

    rows.sort(key=lambda r: (r["timestamp"], r["source_index"]))  # type: ignore[arg-type, return-value]
    return rows


def render_trace_explorer(db: DatabaseManager) -> None:
    render_page_header(
        "Trace Explorer",
        "Inspect chronological STT → LLM → TTS pipelines, event metadata, latency gaps, and evidence-backed anomalies.",
    )

    traces = db.list_traces(limit=2000)
    if not traces:
        render_empty_state(
            "No traces ingested",
            "Upload JSON/JSONL traces in Data Ingestion or synthesize one in Audio Lab.",
        )
        return

    evals = {e.call_id: e for e in db.list_evaluations()}

    # Filter & Search Toolbar
    versions = ["All"] + sorted({t.agent_version for t in traces})
    languages = ["All"] + sorted({t.conversation_language for t in traces})
    min_date = min(t.timestamp.date() for t in traces)
    max_date = max(t.timestamp.date() for t in traces)

    f1, f2, f3, f4, f5, f6 = st.columns([1.8, 1, 0.9, 1.1, 1.2, 0.7])
    with f1:
        search_q = st.text_input(
            "Search Call ID / Session ID / Scenario",
            value=st.session_state.pop("global_trace_search", "") if "global_trace_search" in st.session_state else "",
            placeholder="e.g. call_syn_001 or sess_001",
            key="te_search",
        )
    with f2:
        f_ver = st.selectbox("Agent Version", versions, key="te_ver")
    with f3:
        f_lang = st.selectbox("Language", languages, key="te_lang")
    with f4:
        f_status = st.selectbox(
            "Status",
            ["All", "With Failures", "Clean Only", "With Errors"],
            key="te_status",
        )
    with f5:
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="te_date_range",
        )
    with f6:
        st.markdown("<div style='padding-top:26px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh", use_container_width=True, key="te_refresh"):
            st.rerun()

    # Apply filters
    start_d: date | None = None
    end_d: date | None = None
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    elif isinstance(date_range, date):
        start_d = end_d = date_range

    filtered_rows: list[dict[str, object]] = []
    for t in traces:
        if f_ver != "All" and t.agent_version != f_ver:
            continue
        if f_lang != "All" and t.conversation_language != f_lang:
            continue
        t_date = t.timestamp.date()
        if start_d and t_date < start_d:
            continue
        if end_d and t_date > end_d:
            continue

        ev = evals.get(t.call_id)
        fail_cnt = len(ev.failures) if ev else 0
        err_cnt = ev.error_count if ev else 0

        if f_status == "With Failures" and fail_cnt == 0:
            continue
        if f_status == "Clean Only" and (fail_cnt > 0 or err_cnt > 0):
            continue
        if f_status == "With Errors" and err_cnt == 0:
            continue

        if search_q.strip():
            q = search_q.strip().lower()
            if (
                q not in t.call_id.lower()
                and q not in t.session_id.lower()
                and q not in (t.scenario or "").lower()
            ):
                continue

        dur_ms = ev.latency.total_call_duration_ms if ev else None
        e2e_ms = ev.latency.end_to_end_ms if ev else None
        status_str = "Failed" if (fail_cnt > 0 or err_cnt > 0) else ("Clean" if ev else "Unevaluated")
        filtered_rows.append(
            {
                "call_id": t.call_id,
                "session_id": t.session_id,
                "language": t.conversation_language,
                "agent_version": t.agent_version,
                "status": status_str,
                "event_count": len(t.events),
                "measured_duration_ms": dur_ms,
                "measured_duration": f"{dur_ms:.0f} ms" if dur_ms is not None else "N/A",
                "e2e_ms": e2e_ms,
                "failures": fail_cnt,
                "timestamp": t.timestamp.isoformat(),
                "synthetic": t.is_synthetic,
            }
        )

    if not filtered_rows:
        render_empty_state("No matching traces", "Adjust search or filter criteria to see traces.")
        return

    # Sorting & Pagination Controls
    s1, s2, s3 = st.columns([1.4, 1, 2])
    with s1:
        sort_by = st.selectbox(
            "Sort By",
            ["Timestamp (Newest)", "Timestamp (Oldest)", "Duration (Highest)", "Failures (Highest)", "Events (Highest)"],
            key="te_sort",
        )
    with s2:
        default_ps = int(st.session_state.get("pref_page_size", 10))
        ps_opts = [10, 25, 50]
        ps_idx = ps_opts.index(default_ps) if default_ps in ps_opts else 0
        page_size = st.selectbox("Page Size", ps_opts, index=ps_idx, key="te_page_size")

    if sort_by == "Timestamp (Newest)":
        filtered_rows.sort(key=lambda r: str(r["timestamp"]), reverse=True)
    elif sort_by == "Timestamp (Oldest)":
        filtered_rows.sort(key=lambda r: str(r["timestamp"]))
    elif sort_by == "Duration (Highest)":
        filtered_rows.sort(key=lambda r: float(r["measured_duration_ms"] or -1.0), reverse=True)
    elif sort_by == "Failures (Highest)":
        filtered_rows.sort(key=lambda r: int(r["failures"]), reverse=True)
    elif sort_by == "Events (Highest)":
        filtered_rows.sort(key=lambda r: int(r["event_count"]), reverse=True)

    total_items = len(filtered_rows)
    total_pages = max(1, math.ceil(total_items / page_size))
    cur_page = min(int(st.session_state.get("te_page_num", 1)), total_pages)

    with s3:
        p_prev, p_info, p_next = st.columns([1, 1.5, 1])
        with p_prev:
            st.markdown("<div style='padding-top:26px;'></div>", unsafe_allow_html=True)
            if st.button("← Prev", disabled=cur_page <= 1, use_container_width=True, key="te_prev_pg"):
                st.session_state["te_page_num"] = max(1, cur_page - 1)
                st.rerun()
        with p_info:
            st.markdown(
                f"<div style='padding-top:32px;text-align:center;font-size:12px;color:#9AAAC2;'>Page {cur_page} of {total_pages} ({total_items} traces)</div>",
                unsafe_allow_html=True,
            )
        with p_next:
            st.markdown("<div style='padding-top:26px;'></div>", unsafe_allow_html=True)
            if st.button("Next →", disabled=cur_page >= total_pages, use_container_width=True, key="te_next_pg"):
                st.session_state["te_page_num"] = min(total_pages, cur_page + 1)
                st.rerun()

    start_idx = (cur_page - 1) * page_size
    page_rows = filtered_rows[start_idx : start_idx + page_size]

    df_table = pd.DataFrame(page_rows)[
        ["call_id", "session_id", "language", "agent_version", "status", "event_count", "measured_duration", "failures", "timestamp", "synthetic"]
    ]
    st.dataframe(df_table, use_container_width=True, hide_index=True)

    # Trace Selector for Deep Inspection
    all_filtered_ids = [str(r["call_id"]) for r in filtered_rows]
    stored_id = st.session_state.get("selected_call_id")
    default_idx = all_filtered_ids.index(stored_id) if stored_id in all_filtered_ids else 0
    selected_id = st.selectbox(
        "Inspect Call Trace Detail",
        all_filtered_ids,
        index=default_idx,
        key="te_selected_call_box",
    )
    st.session_state["selected_call_id"] = selected_id

    trace = db.get_trace(selected_id)
    if trace is None:
        st.error(f"Trace '{selected_id}' not found in SQLite.")
        return

    _render_trace_detail_workspace(trace, db)


def _render_trace_detail_workspace(trace: ConversationTrace, db: DatabaseManager) -> None:
    analysis = evaluate_trace(trace)
    tl = analysis.timeline
    lat = analysis.latency
    ev_rows = _build_event_index_rows(trace)

    render_section_header(f"Trace Detail — {trace.call_id}", f"{len(trace.events)} raw events")
    if trace.is_synthetic:
        render_synthetic_banner(1, 1, context=f"trace {trace.call_id}")

    has_fail = len(analysis.failures) > 0 or tl.error_count > 0
    call_status_badge = status_badge_html("Issues Detected" if has_fail else "Clean", "err" if has_fail else "ok")
    syn_badge = status_badge_html("SYNTHETIC", "info") if trace.is_synthetic else status_badge_html("UPLOADED", "cyan")

    st.markdown(
        f"""
        <div class="vb-card" style="padding:14px 16px;margin-bottom:14px;">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
                <div style="display:flex;flex-wrap:wrap;gap:16px;align-items:center;">
                    <div><span style="font-size:11px;color:#7284A3;">CALL ID</span><br><span class="vb-mono" style="font-weight:700;color:#EDF2FC;">{html.escape(trace.call_id)}</span></div>
                    <div><span style="font-size:11px;color:#7284A3;">SESSION ID</span><br><span class="vb-mono" style="color:#9AAAC2;">{html.escape(trace.session_id)}</span></div>
                    <div><span style="font-size:11px;color:#7284A3;">VERSION</span><br><span class="vb-mono" style="color:#EDF2FC;">{html.escape(trace.agent_version)}</span></div>
                    <div><span style="font-size:11px;color:#7284A3;">LANGUAGE</span><br><span class="vb-mono" style="color:#35D5D0;">{html.escape(trace.conversation_language)}</span></div>
                    <div><span style="font-size:11px;color:#7284A3;">EVENTS</span><br><span class="vb-mono" style="color:#EDF2FC;">{len(trace.events)} raw · {len(tl.ordered_events)} deduped</span></div>
                </div>
                <div style="display:flex;gap:8px;align-items:center;">
                    {call_status_badge}
                    {syn_badge}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if tl.anomalies:
        for anom in tl.anomalies:
            st.warning(f"**Timeline Anomaly ({anom.anomaly_type}):** {anom.description}")

    tab_tl, tab_ev, tab_tr, tab_lat, tab_fail, tab_raw = st.tabs(
        ["Timeline", "Events", "Transcript", "Latency", "Failures", "Raw JSON"]
    )

    # TAB 1: TIMELINE
    with tab_tl:
        stt_ev = next((e for e in tl.ordered_events if e.event_type == EventType.STT_COMPLETED), None)
        llm_ev = next((e for e in tl.ordered_events if e.event_type == EventType.LLM_COMPLETED), None)
        tts_ev = next((e for e in tl.ordered_events if e.event_type == EventType.TTS_COMPLETED), None)

        def _stage_card(name: str, ev: TraceEvent | None, dur_val: float | None, extra: str) -> dict[str, str]:
            if ev is None:
                return {
                    "name": name,
                    "duration": "Not instrumented",
                    "provider": "—",
                    "status_label": "Missing",
                    "status_kind": "warn",
                    "detail": extra,
                }
            st_l = ev.status.lower()
            kind = "err" if st_l in {"error", "timeout"} else "ok"
            req_id = (ev.metadata or {}).get("request_id") or ev.event_id
            return {
                "name": name,
                "duration": fmt_ms(dur_val, "Not available"),
                "provider": ev.provider or "Not instrumented",
                "status_label": ev.status.upper(),
                "status_kind": kind,
                "detail": f"Ref: {req_id}" + (f" · {extra}" if extra else ""),
            }

        render_pipeline_flow(
            [
                _stage_card("1. STT (Speech-to-Text)", stt_ev, lat.stt_latency_ms, f"{len(tl.user_transcripts)} user turns"),
                _stage_card("2. LLM (Reasoning)", llm_ev, lat.llm_completion_ms, f"TTFT: {fmt_ms(lat.llm_ttft_ms, 'N/A')}"),
                _stage_card("3. TTS (Synthesis)", tts_ev, lat.tts_completion_ms, f"TTFA: {fmt_ms(lat.tts_ttfa_ms, 'N/A')}"),
                {
                    "name": "End-to-End Turn",
                    "duration": fmt_ms(lat.end_to_end_ms, "Not available"),
                    "provider": f"{len(tl.turns)} turn(s)",
                    "status_label": "Measured" if lat.end_to_end_ms is not None else "Partial",
                    "status_kind": "cyan" if lat.end_to_end_ms is not None else "neutral",
                    "detail": f"Call dur: {fmt_ms(lat.total_call_duration_ms, 'N/A')}",
                },
            ]
        )

        # Waterfall Gantt
        if tl.ordered_events:
            t0 = tl.ordered_events[0].timestamp
            stage_colors = {
                "call_started": PALETTE["text_muted"],
                "speech_detected": PALETTE["secondary"],
                "stt_completed": PALETTE["success"],
                "llm_started": PALETTE["accent"],
                "llm_completed": PALETTE["accent"],
                "tts_started": PALETTE["violet"],
                "tts_completed": PALETTE["violet"],
                "user_interrupted": PALETTE["warning"],
                "error": PALETTE["error"],
                "call_ended": PALETTE["text_muted"],
            }
            fig = go.Figure()
            for ev in reversed(tl.ordered_events):
                offset_ms = (ev.timestamp - t0).total_seconds() * 1000.0
                is_measured = ev.duration_ms is not None
                dur = float(ev.duration_ms) if is_measured else 20.0
                start_x = max(0.0, offset_ms - dur) if (ev.event_type.value.endswith("_completed") and is_measured and dur > 0) else offset_ms
                color = PALETTE["error"] if ev.status.lower() in {"error", "timeout"} else stage_colors.get(ev.event_type.value, PALETTE["secondary"])
                fig.add_trace(
                    go.Bar(
                        y=[f"{ev.event_type.value} ({ev.event_id})"],
                        x=[max(dur, 18.0)],
                        base=[start_x],
                        orientation="h",
                        marker_color=color,
                        marker_pattern_shape="/" if not is_measured else "",
                        showlegend=False,
                        hovertemplate=(
                            f"<b>{ev.event_type.value}</b><br>"
                            f"Event ID: {ev.event_id}<br>"
                            f"Timestamp: {ev.timestamp.isoformat()}<br>"
                            f"Duration: {f'{ev.duration_ms:.1f} ms' if is_measured else 'Not instrumented'}<br>"
                            f"Provider: {ev.provider or 'Not instrumented'}<br>"
                            f"Status: {ev.status}<extra></extra>"
                        ),
                    )
                )
            fig.update_layout(
                xaxis_title="Elapsed Time from First Event (ms) · Hatched markers = point events without duration_ms",
                yaxis_title="",
            )
            st.plotly_chart(apply_plotly_theme(fig, height=max(280, min(520, 38 * len(tl.ordered_events))), title="Chronological Event Waterfall"), use_container_width=True)

        render_section_header("Reconstructed Conversational Turns", f"{len(tl.turns)} turn(s)")
        if not tl.turns:
            render_empty_state("No speech/LLM turns reconstructed", "Events in this trace did not form complete turn pairs.")
        for turn in tl.turns:
            int_badge = f" {status_badge_html('INTERRUPTED', 'warn')}" if turn.interrupted else ""
            st.markdown(f"**Turn {turn.turn_index}** {int_badge}", unsafe_allow_html=True)
            if turn.user_transcript:
                st.markdown(
                    f'<div class="vb-bubble-user"><strong>User</strong> <span class="vb-mono" style="font-size:11px;color:#9AAAC2;">(STT: {fmt_ms(turn.stt_duration_ms, "Not instrumented")})</span><br>{html.escape(turn.user_transcript)}</div>',
                    unsafe_allow_html=True,
                )
            if turn.ai_response:
                st.markdown(
                    f'<div class="vb-bubble-ai"><strong>Agent</strong> <span class="vb-mono" style="font-size:11px;color:#9AAAC2;">(LLM: {fmt_ms(turn.llm_duration_ms, "N/A")} · TTS: {fmt_ms(turn.tts_duration_ms, "N/A")})</span><br>{html.escape(turn.ai_response)}</div>',
                    unsafe_allow_html=True,
                )
            for err in turn.errors:
                st.error(err)

    # TAB 2: EVENTS & EVENT INSPECTOR
    with tab_ev:
        render_section_header("Chronological Events (with Original Source Index)", f"{len(ev_rows)} raw events")
        ev_df = pd.DataFrame(
            [
                {
                    "chron_idx": i,
                    "source_index": r["source_index"],
                    "event_id": r["event_id"],
                    "event_type": r["event_type"],
                    "timestamp": r["timestamp_iso"],
                    "duration": r["duration_display"],
                    "provider": r["provider"],
                    "request_id": r["request_id"],
                    "status": r["status"],
                    "flags": r["flags"],
                }
                for i, r in enumerate(ev_rows)
            ]
        )
        st.dataframe(ev_df, use_container_width=True, hide_index=True)

        render_section_header("Event Inspector")
        opts = [
            f"[chron #{i} | src #{r['source_index']}] {r['event_type']} · {r['event_id']} ({r['flags']})"
            for i, r in enumerate(ev_rows)
        ]
        chosen_opt = st.selectbox("Select an event to inspect", opts, key=f"te_ev_pick_{trace.call_id}")
        picked_row = ev_rows[opts.index(chosen_opt)]
        picked_ev: TraceEvent = picked_row["event"]  # type: ignore[assignment]

        ei1, ei2 = st.columns([1.1, 1])
        with ei1:
            st.markdown(
                f"""
                <div class="vb-card">
                    <div style="font-size:13px;font-weight:600;margin-bottom:10px;color:#EDF2FC;">Event Properties</div>
                    <div style="display:grid;grid-template-columns:140px 1fr;row-gap:6px;font-size:12px;">
                        <span style="color:#7284A3;">Event ID</span><span class="vb-mono">{html.escape(picked_ev.event_id)}</span>
                        <span style="color:#7284A3;">Event Type</span><span class="vb-mono">{html.escape(picked_ev.event_type.value)}</span>
                        <span style="color:#7284A3;">Timestamp</span><span class="vb-mono">{html.escape(picked_ev.timestamp.isoformat())}</span>
                        <span style="color:#7284A3;">Duration</span><span class="vb-mono">{html.escape(str(picked_row["duration_display"]))}</span>
                        <span style="color:#7284A3;">Provider</span><span class="vb-mono">{html.escape(picked_ev.provider or "Not instrumented")}</span>
                        <span style="color:#7284A3;">Request ID</span><span class="vb-mono">{html.escape(str(picked_row["request_id"]))}</span>
                        <span style="color:#7284A3;">Status</span><span class="vb-mono">{html.escape(picked_ev.status)}</span>
                        <span style="color:#7284A3;">Source Index</span><span class="vb-mono">{picked_row["source_index"]}</span>
                        <span style="color:#7284A3;">Flags</span><span class="vb-mono">{html.escape(str(picked_row["flags"]))}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if picked_ev.input_text is not None:
                st.text_area("Input Text", value=picked_ev.input_text, disabled=True, height=75, key=f"ev_in_{picked_ev.event_id}_{picked_row['source_index']}")
            if picked_ev.output_text is not None:
                st.text_area("Output Text", value=picked_ev.output_text, disabled=True, height=75, key=f"ev_out_{picked_ev.event_id}_{picked_row['source_index']}")

        with ei2:
            with st.expander("Event Metadata JSON", expanded=True):
                st.json(picked_ev.metadata or {})

    # TAB 3: TRANSCRIPT
    with tab_tr:
        hyp = " ".join(tl.user_transcripts) if tl.user_transcripts else None
        ref = trace.reference_transcript
        wer_det = compute_wer_details(ref, hyp)
        t1, t2, t3 = st.columns(3)
        with t1:
            render_kpi_card("WER", fmt_pct(analysis.evaluation.wer, "Not measured"), "Requires reference transcript" if ref is None else f"Subs:{wer_det.substitutions} Del:{wer_det.deletions} Ins:{wer_det.insertions}" if wer_det else "")
        with t2:
            render_kpi_card("CER", fmt_pct(analysis.evaluation.cer, "Not measured"), "Character-level edit rate")
        with t3:
            render_kpi_card("User Turns", str(len(tl.user_transcripts)), f"AI responses: {len(tl.ai_responses)}")

        c_ref, c_hyp = st.columns(2)
        with c_ref:
            st.text_area("Human Reference Transcript", value=ref or "(Not provided on trace)", disabled=True, height=110, key=f"tr_ref_{trace.call_id}")
        with c_hyp:
            st.text_area("Observed STT Transcript Hypothesis", value=hyp or "(No STT output recorded)", disabled=True, height=110, key=f"tr_hyp_{trace.call_id}")

    # TAB 4: LATENCY
    with tab_lat:
        render_section_header("Stage-Level Latency Breakdown", "Missing stages are never replaced with 0")
        lat_items = [
            ("STT Completion Latency", lat.stt_latency_ms),
            ("LLM Time to First Token (TTFT)", lat.llm_ttft_ms),
            ("LLM Completion Latency", lat.llm_completion_ms),
            ("TTS Time to First Audio (TTFA)", lat.tts_ttfa_ms),
            ("TTS Completion Latency", lat.tts_completion_ms),
            ("End-to-End Turn Latency", lat.end_to_end_ms),
            ("Total Call Duration", lat.total_call_duration_ms),
        ]
        lat_df = pd.DataFrame(
            [
                {
                    "stage": name,
                    "measured_ms": round(val, 2) if val is not None else None,
                    "display": f"{val:.2f} ms" if val is not None else "Not instrumented",
                    "instrumented": val is not None,
                }
                for name, val in lat_items
            ]
        )
        st.dataframe(lat_df, use_container_width=True, hide_index=True)

    # TAB 5: FAILURES
    with tab_fail:
        render_section_header("Evidence-Backed Failure Findings", f"{len(analysis.failures)} findings")
        if not analysis.failures:
            st.success("No failures classified for this trace.")
        else:
            for f in analysis.failures:
                sev_kind = "err" if f.severity in {"critical", "high"} else "warn"
                conf_kind = "info" if f.confidence == "confirmed" else "neutral"
                st.markdown(
                    f"""
                    <div class="vb-finding-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                            <strong style="font-size:14px;color:#EDF2FC;">{html.escape(f.category)}</strong>
                            <div>{status_badge_html(f.severity.upper(), sev_kind)} {status_badge_html(f.confidence.upper(), conf_kind)}</div>
                        </div>
                        <div style="font-size:13px;color:#EDF2FC;margin-bottom:6px;"><strong>Evidence:</strong> {html.escape(f.evidence)}</div>
                        <div class="vb-mono" style="font-size:11px;color:#9AAAC2;margin-bottom:6px;">
                            Affected Event: {html.escape(f.affected_event_id or 'N/A')} ({html.escape(f.affected_event_type or 'N/A')})
                        </div>
                        <div style="font-size:12px;color:#9AAAC2;">
                            <strong>Suggested Investigation (not a proven root cause):</strong> {html.escape(f.suggested_investigation)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # TAB 6: RAW JSON
    with tab_raw:
        raw_str = trace.model_dump_json(indent=2)
        st.download_button(
            "Download Trace JSON",
            data=raw_str,
            file_name=f"{trace.call_id}.json",
            mime="application/json",
        )
        with st.expander("Full ConversationTrace JSON", expanded=True):
            st.json(trace.model_dump(mode="json"))
