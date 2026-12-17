"""Latency Analytics — Stage-level percentiles, measurement coverage, and per-call breakdowns."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.database.db import DatabaseManager
from backend.evaluator.latency import compute_percentile_stats
from dashboard.components.charts import stage_latency_bar_chart
from dashboard.components.kpi_cards import fmt_ms, render_kpi_card
from dashboard.components.ui import render_empty_state, render_page_header, render_section_header
from dashboard.styles import PALETTE, apply_plotly_theme


def render_latency_analytics(db: DatabaseManager) -> None:
    render_page_header(
        "Latency Analytics",
        "Inspect P50/P90/P95 stage latencies and measurement coverage. Missing provider timings are shown as N/A, never zero.",
    )

    evals = db.list_evaluations()
    if not evals:
        render_empty_state("No evaluated calls available", "Ingest traces or run evaluations to inspect latency telemetry.")
        return

    versions = ["All"] + sorted({e.agent_version for e in evals})
    languages = ["All"] + sorted({e.conversation_language for e in evals})

    f1, f2, _ = st.columns([1, 1, 2])
    with f1:
        f_ver = st.selectbox("Filter by Agent Version", versions, key="lat_ver_filter")
    with f2:
        f_lang = st.selectbox("Filter by Language", languages, key="lat_lang_filter")

    filtered = [
        e
        for e in evals
        if (f_ver == "All" or e.agent_version == f_ver)
        and (f_lang == "All" or e.conversation_language == f_lang)
    ]

    if not filtered:
        render_empty_state("No matching evaluations", "Adjust the version or language filter.")
        return

    metrics_spec = [
        ("stt_latency_ms", "STT Completion", lambda e: e.latency.stt_latency_ms),
        ("llm_ttft_ms", "LLM TTFT", lambda e: e.latency.llm_ttft_ms),
        ("llm_completion_ms", "LLM Completion", lambda e: e.latency.llm_completion_ms),
        ("tts_ttfa_ms", "TTS TTFA", lambda e: e.latency.tts_ttfa_ms),
        ("tts_completion_ms", "TTS Completion", lambda e: e.latency.tts_completion_ms),
        ("end_to_end_ms", "End-to-End Turn", lambda e: e.latency.end_to_end_ms),
        ("total_call_duration_ms", "Total Call Duration", lambda e: e.latency.total_call_duration_ms),
    ]
    stats_map = {
        key: compute_percentile_stats([getter(e) for e in filtered])
        for key, _, getter in metrics_spec
    }

    e2e = stats_map["end_to_end_ms"]
    stt = stats_map["stt_latency_ms"]
    llm = stats_map["llm_completion_ms"]
    tts = stats_map["tts_completion_ms"]

    total_n = len(filtered)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "E2E Turn P50 / P95",
            f"{fmt_ms(e2e.p50_ms)} / {fmt_ms(e2e.p95_ms)}",
            f"Mean: {fmt_ms(e2e.mean_ms)} · P90: {fmt_ms(e2e.p90_ms)}",
            sample_info=f"n={e2e.count}/{total_n} · miss={e2e.missing_count}",
        )
    with c2:
        render_kpi_card(
            "STT P50 / P95",
            f"{fmt_ms(stt.p50_ms)} / {fmt_ms(stt.p95_ms)}",
            f"Mean: {fmt_ms(stt.mean_ms)}",
            sample_info=f"n={stt.count}/{total_n} · zero={stt.zero_count}",
        )
    with c3:
        render_kpi_card(
            "LLM P50 / P95",
            f"{fmt_ms(llm.p50_ms)} / {fmt_ms(llm.p95_ms)}",
            f"TTFT P50: {fmt_ms(stats_map['llm_ttft_ms'].p50_ms)}",
            sample_info=f"n={llm.count}/{total_n} · zero={llm.zero_count}",
        )
    with c4:
        render_kpi_card(
            "TTS P50 / P95",
            f"{fmt_ms(tts.p50_ms)} / {fmt_ms(tts.p95_ms)}",
            f"TTFA P50: {fmt_ms(stats_map['tts_ttfa_ms'].p50_ms)}",
            sample_info=f"n={tts.count}/{total_n} · miss={tts.missing_count}",
        )

    df = pd.DataFrame(
        [
            {
                "call_id": e.call_id,
                "agent_version": e.agent_version,
                "language": e.conversation_language,
                "stt_latency_ms": e.latency.stt_latency_ms,
                "llm_ttft_ms": e.latency.llm_ttft_ms,
                "llm_completion_ms": e.latency.llm_completion_ms,
                "tts_ttfa_ms": e.latency.tts_ttfa_ms,
                "tts_completion_ms": e.latency.tts_completion_ms,
                "end_to_end_ms": e.latency.end_to_end_ms,
                "total_call_duration_ms": e.latency.total_call_duration_ms,
            }
            for e in filtered
        ]
    )

    col_l, col_r = st.columns(2)
    with col_l:
        melted = df.melt(
            id_vars=["call_id", "agent_version"],
            value_vars=[
                "stt_latency_ms",
                "llm_ttft_ms",
                "llm_completion_ms",
                "tts_ttfa_ms",
                "tts_completion_ms",
                "end_to_end_ms",
            ],
            var_name="Stage",
            value_name="Latency (ms)",
        ).dropna()
        if not melted.empty:
            fig_box = px.box(
                melted,
                x="Stage",
                y="Latency (ms)",
                color="Stage",
                color_discrete_sequence=[
                    PALETTE["secondary"],
                    PALETTE["accent"],
                    PALETTE["violet"],
                    PALETTE["success"],
                    PALETTE["warning"],
                    PALETTE["error"],
                ],
            )
            st.plotly_chart(apply_plotly_theme(fig_box, height=340, title="Stage Latency Distributions (Measured Only)"), use_container_width=True)
    with col_r:
        st.plotly_chart(stage_latency_bar_chart(df), use_container_width=True)

    valid_e2e = df.dropna(subset=["end_to_end_ms"])
    if not valid_e2e.empty:
        fig_hist = px.histogram(
            valid_e2e,
            x="end_to_end_ms",
            color="agent_version",
            nbins=15,
            barmode="overlay",
            color_discrete_sequence=[PALETTE["secondary"], PALETTE["accent"], PALETTE["success"]],
        )
        fig_hist.update_layout(xaxis_title="End-to-End Turn Latency (ms)", yaxis_title="Call Count")
        st.plotly_chart(apply_plotly_theme(fig_hist, height=290, title="End-to-End Latency Histogram"), use_container_width=True)

    render_section_header("Percentile & Measurement Coverage Table", "Missing vs Actual Zero")
    pct_rows = []
    for key, label, _ in metrics_spec:
        st_obj = stats_map[key]
        cov = (st_obj.count / total_n * 100.0) if total_n > 0 else 0.0
        pct_rows.append(
            {
                "metric": label,
                "measured_n": st_obj.count,
                "missing_n": st_obj.missing_count,
                "actual_zero_n": st_obj.zero_count,
                "coverage": f"{cov:.1f}%",
                "mean_ms": st_obj.mean_ms,
                "p50_ms": st_obj.p50_ms,
                "p90_ms": st_obj.p90_ms,
                "p95_ms": st_obj.p95_ms,
                "min_ms": st_obj.min_ms,
                "max_ms": st_obj.max_ms,
            }
        )
    st.dataframe(pd.DataFrame(pct_rows), use_container_width=True, hide_index=True)

    render_section_header("Per-Call Latency Breakdown", f"{len(df)} calls")
    disp = df.copy()
    for col in ["stt_latency_ms", "llm_ttft_ms", "llm_completion_ms", "tts_ttfa_ms", "tts_completion_ms", "end_to_end_ms", "total_call_duration_ms"]:
        disp[col] = disp[col].apply(lambda v: f"{v:.0f} ms" if pd.notna(v) else "N/A")
    st.dataframe(disp, use_container_width=True, hide_index=True)

    sel_call = st.selectbox("Inspect Call in Trace Explorer", df["call_id"].tolist(), key="lat_jump_call")
    if st.button("Open Selected Call in Trace Explorer →", key="lat_jump_btn"):
        st.session_state["selected_call_id"] = sel_call
        st.session_state["active_page"] = "Trace Explorer"
        st.rerun()
