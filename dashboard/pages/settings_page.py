"""Settings — Configuration, Local Preferences, and Confirmed Maintenance Actions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.evaluator.asr_local import SUPPORTED_WHISPER_MODELS
from backend.models.schemas import EvaluationRunRequest
from backend.services.evaluation_service import run_evaluations, seed_sample_data_if_empty
from dashboard.components.ui import render_page_header, render_section_header


@st.dialog("Confirm Destructive Action")
def _confirm_clear_audio_dialog(db: DatabaseManager) -> None:
    st.warning("This will permanently delete all saved Audio Session reports from SQLite. Trace records will remain intact.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Confirm Delete Audio Sessions", type="primary", use_container_width=True):
            deleted = db.clear_audio_sessions()
            st.session_state["settings_feedback"] = f"Deleted {deleted} saved audio session report(s)."
            st.rerun()
    with c2:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


@st.dialog("Confirm Full Trace Database Reset")
def _confirm_reset_db_dialog(db: DatabaseManager) -> None:
    st.error("This will permanently delete ALL traces, evaluations, and failure records from SQLite.")
    typed = st.text_input("Type RESET to confirm", key="settings_reset_confirm_txt")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Confirm Reset All Traces", type="primary", disabled=typed.strip() != "RESET", use_container_width=True):
            deleted = db.clear_all_traces()
            st.session_state["settings_feedback"] = f"Deleted {deleted} trace(s) and cascading evaluations/failures."
            st.rerun()
    with c2:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


def render_settings_page(db: DatabaseManager) -> None:
    render_page_header(
        "Settings",
        "Inspect local runtime configuration, manage workspace defaults, and execute maintenance actions safely.",
    )

    if "settings_feedback" in st.session_state:
        st.success(st.session_state.pop("settings_feedback"))

    render_section_header("Workspace Preferences (Session Persisted)")
    p1, p2 = st.columns(2)
    with p1:
        cur_ps = int(st.session_state.get("pref_page_size", 10))
        ps_opts = [10, 25, 50]
        new_ps = st.selectbox("Default Trace Explorer Page Size", ps_opts, index=ps_opts.index(cur_ps) if cur_ps in ps_opts else 0)
        st.session_state["pref_page_size"] = new_ps
    with p2:
        cur_asr = st.session_state.get("pref_asr_model", "base")
        new_asr = st.selectbox("Default Local Whisper Model", list(SUPPORTED_WHISPER_MODELS), index=list(SUPPORTED_WHISPER_MODELS).index(cur_asr) if cur_asr in SUPPORTED_WHISPER_MODELS else 1)
        st.session_state["pref_asr_model"] = new_asr

    render_section_header("Runtime & Storage Configuration (Read-Only)")
    db_size_kb = db.db_path.stat().st_size / 1024.0 if db.db_path.exists() else 0.0
    counts = db.get_table_counts()
    cfg_rows = [
        {"setting": "Environment (VOICEBENCH_ENV)", "value": settings.env},
        {"setting": "SQLite Database Path", "value": str(settings.db_path)},
        {"setting": "Database Size", "value": f"{db_size_kb:.1f} KB"},
        {"setting": "Stored Records", "value": f"traces={counts['traces']}, evaluations={counts['evaluations']}, failures={counts['failures']}, audio_sessions={counts['audio_sessions']}"},
        {"setting": "Data Retention Policy", "value": "Local persistent SQLite (manual reset only; raw uploaded audio is never persisted)"},
        {"setting": "Sample Traces Path", "value": str(settings.sample_traces_path)},
        {"setting": "Golden Dataset Path", "value": str(settings.golden_dataset_path)},
        {"setting": "Sample Audio Directory", "value": str(settings.sample_audio_dir)},
        {"setting": "FastAPI Target URL", "value": settings.api_url},
        {"setting": "Auto-Seed on Empty DB", "value": str(settings.auto_seed)},
    ]
    st.dataframe(pd.DataFrame(cfg_rows), use_container_width=True, hide_index=True)

    render_section_header("Maintenance & Destructive Actions")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        if st.button("Re-evaluate All Traces", use_container_width=True, key="set_reeval"):
            res = run_evaluations(db, EvaluationRunRequest())
            st.success(f"Re-evaluated {len(res)} trace(s).")
    with m2:
        if st.button("Seed Sample Data (If Empty)", use_container_width=True, key="set_seed"):
            seeded = seed_sample_data_if_empty(db)
            if seeded > 0:
                st.success(f"Seeded {seeded} sample traces.")
            else:
                st.info("Database already contains traces; no seeding needed.")
    with m3:
        if st.button("Clear Audio Session Reports", use_container_width=True, key="set_clear_audio"):
            _confirm_clear_audio_dialog(db)
    with m4:
        if st.button("Reset Trace Database", use_container_width=True, key="set_reset_db"):
            _confirm_reset_db_dialog(db)
