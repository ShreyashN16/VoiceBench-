"""Failure Analysis — Evidence-Backed Investigation Center."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from backend.database.db import DatabaseManager
from dashboard.components.charts import failure_category_chart
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_section_header,
    status_badge_html,
)


def render_failure_analysis(db: DatabaseManager) -> None:
    render_page_header(
        "Failure Analysis",
        "Investigate evidence-backed pipeline failures. Confirmed findings are strictly separated from possible causes.",
    )

    failures = db.list_failures()
    traces_by_id = {t.call_id: t for t in db.list_traces(limit=2000)}

    if not failures:
        render_empty_state("Zero failures detected", "All evaluated traces passed deterministic failure checks.")
        return

    cats = ["All"] + sorted({f.category for f in failures})
    sevs = ["All", "critical", "high", "medium", "low"]
    confs = ["All", "confirmed", "possible"]
    vers = ["All"] + sorted({traces_by_id[f.call_id].agent_version for f in failures if f.call_id in traces_by_id})
    langs = ["All"] + sorted({traces_by_id[f.call_id].conversation_language for f in failures if f.call_id in traces_by_id})

    f1, f2, f3, f4, f5 = st.columns([1.4, 1, 1, 1, 1])
    with f1:
        f_cat = st.selectbox("Category", cats, key="fa_cat")
    with f2:
        f_sev = st.selectbox("Severity", sevs, key="fa_sev")
    with f3:
        f_conf = st.selectbox("Confidence", confs, key="fa_conf")
    with f4:
        f_ver = st.selectbox("Agent Version", vers, key="fa_ver")
    with f5:
        f_lang = st.selectbox("Language", langs, key="fa_lang")

    search_txt = st.text_input("Search Call ID or Evidence", placeholder="e.g. timeout or call_syn_004", key="fa_search")

    filtered = []
    for f in failures:
        tr = traces_by_id.get(f.call_id)
        if f_cat != "All" and f.category != f_cat:
            continue
        if f_sev != "All" and f.severity != f_sev:
            continue
        if f_conf != "All" and f.confidence != f_conf:
            continue
        if f_ver != "All" and (tr is None or tr.agent_version != f_ver):
            continue
        if f_lang != "All" and (tr is None or tr.conversation_language != f_lang):
            continue
        if search_txt.strip():
            q = search_txt.strip().lower()
            if q not in f.call_id.lower() and q not in f.evidence.lower() and q not in f.category.lower():
                continue
        filtered.append(f)

    confirmed_cnt = sum(1 for f in filtered if f.confidence == "confirmed")
    possible_cnt = len(filtered) - confirmed_cnt
    crit_high_cnt = sum(1 for f in filtered if f.severity in {"critical", "high"})
    affected_calls = len({f.call_id for f in filtered})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Matching Findings", str(len(filtered)), f"Across {affected_calls} call(s) (of {len(failures)} total)")
    with k2:
        render_kpi_card("Confirmed Findings", str(confirmed_cnt), "Directly proven by trace events", "Confirmed", "info")
    with k3:
        render_kpi_card("Possible Findings", str(possible_cnt), "Circumstantial / incomplete telemetry", "Possible", "warn" if possible_cnt > 0 else "neutral")
    with k4:
        render_kpi_card("Critical / High Severity", str(crit_high_cnt), "Immediate investigation priority", "Triage" if crit_high_cnt > 0 else "None", "err" if crit_high_cnt > 0 else "ok")

    counts: dict[str, int] = {}
    for f in filtered:
        counts[f.category] = counts.get(f.category, 0) + 1
    st.plotly_chart(failure_category_chart(counts), use_container_width=True)

    if not filtered:
        render_empty_state("No matching failure findings", "Adjust the filters above to view failure records.")
        return

    render_section_header("Evidence-Backed Failure Findings", f"{len(filtered)} findings")
    for idx, f in enumerate(filtered):
        tr = traces_by_id.get(f.call_id)
        sev_kind = "err" if f.severity in {"critical", "high"} else "warn"
        conf_kind = "info" if f.confidence == "confirmed" else "warn"
        ver_str = tr.agent_version if tr else "unknown"
        lang_str = tr.conversation_language if tr else "unknown"

        c_card, c_btn = st.columns([5, 1])
        with c_card:
            st.markdown(
                f"""
                <div class="vb-finding-card">
                    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
                        <div>
                            <strong style="font-size:14px;color:#EDF2FC;">{html.escape(f.category)}</strong>
                            <span class="vb-mono" style="font-size:12px;color:#35D5D0;margin-left:10px;">{html.escape(f.call_id)}</span>
                            <span style="font-size:11px;color:#7284A3;margin-left:8px;">{html.escape(ver_str)} · {html.escape(lang_str)}</span>
                        </div>
                        <div>
                            {status_badge_html(f.severity.upper(), sev_kind)}
                            {status_badge_html(f.confidence.upper(), conf_kind)}
                        </div>
                    </div>
                    <div style="font-size:13px;color:#EDF2FC;margin-bottom:6px;">
                        <strong>Evidence:</strong> {html.escape(f.evidence)}
                    </div>
                    <div class="vb-mono" style="font-size:11px;color:#9AAAC2;margin-bottom:6px;">
                        Affected Event ID: {html.escape(f.affected_event_id or "N/A")} &nbsp;|&nbsp; Event Type: {html.escape(f.affected_event_type or "N/A")}
                    </div>
                    <div style="font-size:12px;color:#9AAAC2;">
                        <strong>Suggested Investigation</strong> <em>(not a proven root cause)</em>: {html.escape(f.suggested_investigation)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_btn:
            st.markdown("<div style='padding-top:16px;'></div>", unsafe_allow_html=True)
            if st.button("View Trace →", key=f"fa_view_trace_{idx}_{f.call_id}", use_container_width=True):
                st.session_state["selected_call_id"] = f.call_id
                st.session_state["active_page"] = "Trace Explorer"
                st.rerun()

    with st.expander("Tabular Export View"):
        st.dataframe(pd.DataFrame([f.model_dump() for f in filtered]), use_container_width=True, hide_index=True)
