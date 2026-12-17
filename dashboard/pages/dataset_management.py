"""Datasets — Read-only Inspection of Golden Dataset & Synthetic Fixtures."""

from __future__ import annotations

from datetime import datetime, timezone
import json

import pandas as pd
import streamlit as st

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.models.schemas import GoldenTestCase
from backend.services.evaluation_service import load_golden_dataset
from dashboard.components.charts import language_distribution_chart
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_section_header,
    render_synthetic_banner,
)


def render_dataset_management(db: DatabaseManager) -> None:
    render_page_header(
        "Datasets",
        "Inspect the multilingual Golden Dataset, synthetic fixtures, reference transcripts, expected fields, and schema validation status.",
    )

    golden_path = settings.golden_dataset_path
    sample_path = settings.sample_traces_path
    golden = load_golden_dataset()

    render_synthetic_banner(len(golden), len(golden), context="golden dataset fixtures")

    # Dataset file metadata & validation
    mtime_str = "N/A"
    if golden_path.exists():
        mtime = datetime.fromtimestamp(golden_path.stat().st_mtime, tz=timezone.utc)
        mtime_str = mtime.strftime("%Y-%m-%d %H:%M UTC")

    valid_count = 0
    validation_errors: list[str] = []
    if golden_path.exists():
        try:
            raw = json.loads(golden_path.read_text(encoding="utf-8"))
            for idx, item in enumerate(raw):
                try:
                    GoldenTestCase.model_validate(item)
                    valid_count += 1
                except Exception as exc:
                    validation_errors.append(f"Item {idx}: {exc}")
        except Exception as exc:
            validation_errors.append(f"JSON parse error: {exc}")

    lang_counts: dict[str, int] = {}
    ref_avail = 0
    for g in golden:
        lang_counts[g.language] = lang_counts.get(g.language, 0) + 1
        if g.reference_transcript.strip():
            ref_avail += 1

    sample_count = len([ln for ln in sample_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if sample_path.exists() else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Golden Test Cases", str(len(golden)), "Type: Synthetic Fixtures", "Read-Only", "info")
    with k2:
        render_kpi_card("Language Coverage", str(len(lang_counts)), ", ".join(sorted(lang_counts.keys())) or "None")
    with k3:
        render_kpi_card("Reference Transcripts", f"{ref_avail}/{len(golden)}", "100% ground truth" if golden and ref_avail == len(golden) else "Partial")
    with k4:
        render_kpi_card(
            "Schema Validation",
            f"{valid_count}/{len(golden)}",
            "Zero validation errors" if not validation_errors else f"{len(validation_errors)} error(s)",
            "Valid" if not validation_errors and golden else "Check",
            "ok" if not validation_errors and golden else "err",
        )
    with k5:
        render_kpi_card("Sample Traces Fixture", str(sample_count), f"Updated: {mtime_str}")

    if validation_errors:
        st.error("Dataset schema validation errors:\n" + "\n".join(validation_errors))

    if not golden:
        render_empty_state("Golden dataset not found", f"Expected file at {golden_path}")
        return

    col_chart, col_meta = st.columns([1.1, 1])
    with col_chart:
        st.plotly_chart(language_distribution_chart(lang_counts), use_container_width=True)
    with col_meta:
        render_section_header("Dataset Registry")
        reg_df = pd.DataFrame(
            [
                {
                    "dataset": "Multilingual Golden Dataset",
                    "type": "Synthetic Fixtures (is_synthetic=True)",
                    "cases": len(golden),
                    "languages": ", ".join(sorted(lang_counts.keys())),
                    "source": str(golden_path.name),
                    "updated": mtime_str,
                },
                {
                    "dataset": "Sample Call Traces",
                    "type": "Synthetic JSONL Fixtures",
                    "cases": sample_count,
                    "languages": "en, hi, mr, hinglish",
                    "source": str(sample_path.name),
                    "updated": datetime.fromtimestamp(sample_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if sample_path.exists() else "N/A",
                },
            ]
        )
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

    render_section_header("Golden Test Case Browser", f"{len(golden)} cases")
    f_lang = st.selectbox("Filter by Language", ["All"] + sorted(lang_counts.keys()), key="ds_lang_filter")
    filtered = [g for g in golden if f_lang == "All" or g.language == f_lang]

    g_rows = [
        {
            "test_id": g.test_id,
            "language": g.language,
            "scenario": g.scenario,
            "reference_transcript": g.reference_transcript,
            "required_fields": ", ".join(g.required_fields),
            "expected_outcome": g.expected_task_outcome,
            "expected_state": g.expected_conversation_state,
            "paired_versions": f"{g.v1_trace.agent_version if g.v1_trace else '—'} vs {g.v2_trace.agent_version if g.v2_trace else '—'}",
        }
        for g in filtered
    ]
    st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

    render_section_header("Test Case Inspector")
    sel_id = st.selectbox("Inspect Golden Test Case", [g.test_id for g in filtered], key="ds_inspect_id")
    chosen = next(g for g in filtered if g.test_id == sel_id)

    c_l, c_r = st.columns(2)
    with c_l:
        st.text_area("Reference Transcript", value=chosen.reference_transcript, disabled=True, height=80, key=f"ds_ref_{chosen.test_id}")
        st.write(f"**Expected Task Outcome:** `{chosen.expected_task_outcome}` · **Expected State:** `{chosen.expected_conversation_state}`")
        st.write("**Expected Extracted Fields & Required Fields:**")
        st.json({"expected_extracted_fields": chosen.expected_extracted_fields, "required_fields": chosen.required_fields})
    with c_r:
        st.write("**Paired Synthetic Trace Fixtures:**")
        st.json(
            {
                "v1_trace_summary": {
                    "call_id": chosen.v1_trace.call_id,
                    "version": chosen.v1_trace.agent_version,
                    "events": len(chosen.v1_trace.events),
                }
                if chosen.v1_trace
                else None,
                "v2_trace_summary": {
                    "call_id": chosen.v2_trace.call_id,
                    "version": chosen.v2_trace.agent_version,
                    "events": len(chosen.v2_trace.events),
                }
                if chosen.v2_trace
                else None,
            }
        )
