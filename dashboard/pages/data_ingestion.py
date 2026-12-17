"""Data Ingestion — Idempotent JSON & JSONL Trace Uploader with Validation Feedback."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.models.schemas import EvaluationRunRequest
from backend.services.evaluation_service import run_evaluations
from backend.services.ingestion import ingest_traces_from_text, parse_trace_payload
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.components.ui import render_page_header, render_section_header


def render_data_ingestion(db: DatabaseManager) -> None:
    render_page_header(
        "Data Ingestion",
        "Upload or paste JSON / JSONL conversation traces. Validates against Pydantic v2 schemas and prevents duplicate call_id ingestion.",
    )

    tab_file, tab_paste = st.tabs(["Upload JSON / JSONL File", "Paste Raw JSON / JSONL"])

    raw_text: str | None = None
    source_name = ""

    with tab_file:
        uploaded = st.file_uploader(
            "Drag and drop a .json or .jsonl trace payload",
            type=["json", "jsonl"],
            key="ingest_file_uploader",
        )
        if uploaded is not None:
            try:
                raw_text = uploaded.getvalue().decode("utf-8")
                source_name = uploaded.name
                st.caption(f"Loaded `{uploaded.name}` ({len(uploaded.getvalue()) / 1024:.1f} KB)")
            except UnicodeDecodeError as exc:
                st.error(f"File must be UTF-8 encoded: {exc}")
                return

    with tab_paste:
        pasted = st.text_area(
            "Paste single JSON object, JSON array, or newline-delimited JSONL",
            height=180,
            placeholder='{"call_id": "call_001", "session_id": "sess_001", "timestamp": "2026-12-15T10:00:00Z", "conversation_language": "en", "agent_version": "v1.3.0", "events": [...]}',
            key="ingest_paste_area",
        )
        if pasted.strip() and raw_text is None:
            raw_text = pasted
            source_name = "pasted_payload"

    if raw_text is not None and raw_text.strip():
        render_section_header("Pre-Ingestion Schema & Duplicate Validation", source_name)
        valid_traces, parse_errors = parse_trace_payload(raw_text)

        seen_batch: set[str] = set()
        new_count = 0
        dup_count = 0
        preview_rows = []
        for tr in valid_traces:
            is_dup = tr.call_id in seen_batch or db.trace_exists(tr.call_id)
            seen_batch.add(tr.call_id)
            if is_dup:
                dup_count += 1
            else:
                new_count += 1
            preview_rows.append(
                {
                    "call_id": tr.call_id,
                    "session_id": tr.session_id,
                    "agent_version": tr.agent_version,
                    "language": tr.conversation_language,
                    "events": len(tr.events),
                    "status": "Duplicate (will skip)" if is_dup else "New (ready)",
                }
            )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Valid Traces", str(len(valid_traces)), "Passed Pydantic validation")
        with k2:
            render_kpi_card("New to Ingest", str(new_count), "Will insert into SQLite", "Ready" if new_count > 0 else "None", "ok" if new_count > 0 else "neutral")
        with k3:
            render_kpi_card("Duplicates Detected", str(dup_count), "Idempotent skip", "Skipped" if dup_count > 0 else "0", "warn" if dup_count > 0 else "neutral")
        with k4:
            render_kpi_card("Schema Errors", str(len(parse_errors)), "Malformed lines/records", "Errors" if parse_errors else "Clean", "err" if parse_errors else "ok")

        if preview_rows:
            st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

        if parse_errors:
            with st.expander(f"View {len(parse_errors)} Validation Error(s)", expanded=True):
                st.json(parse_errors)

        if st.button("Ingest & Run Deterministic Evaluation", type="primary", disabled=len(valid_traces) == 0, key="ingest_commit_btn"):
            with st.spinner("Ingesting traces and computing deterministic evaluations..."):
                res = ingest_traces_from_text(raw_text, db)
                if res.ingested_call_ids:
                    run_evaluations(db, EvaluationRunRequest(call_ids=res.ingested_call_ids))
                st.session_state["last_ingest_result"] = res
            st.rerun()

    last_res = st.session_state.get("last_ingest_result")
    if last_res is not None:
        render_section_header("Last Ingestion Summary")
        st.success(
            f"Ingested: **{last_res.ingested_count}** · Skipped duplicates: **{last_res.skipped_duplicate_count}** · Rejected: **{last_res.rejected_count}**"
        )
        if last_res.ingested_call_ids:
            sel_ing = st.selectbox("Inspect Newly Imported Trace", last_res.ingested_call_ids, key="ingest_jump_sel")
            if st.button("Open in Trace Explorer →", key="ingest_jump_btn"):
                st.session_state["selected_call_id"] = sel_ing
                st.session_state["active_page"] = "Trace Explorer"
                st.rerun()

    render_section_header("Re-Seed Built-in Synthetic Sample Traces")
    st.caption(f"Idempotently ingest any missing traces from `{settings.sample_traces_path}`.")
    if st.button("Check & Ingest Missing Sample Fixtures", key="ingest_reseed_btn"):
        if not settings.sample_traces_path.exists():
            st.error(f"Sample traces file missing at {settings.sample_traces_path}")
        else:
            raw = settings.sample_traces_path.read_text(encoding="utf-8")
            res = ingest_traces_from_text(raw, db)
            if res.ingested_call_ids:
                run_evaluations(db, EvaluationRunRequest(call_ids=res.ingested_call_ids))
            st.info(f"Sample fixture check complete: Ingested {res.ingested_count}, Skipped {res.skipped_duplicate_count} existing.")
