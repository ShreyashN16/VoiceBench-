"""API & System Health — Live Diagnostics Without Fabricated Status."""

from __future__ import annotations

import platform
import sys

import pandas as pd
import streamlit as st

from backend.database.db import DatabaseManager
from backend.services.system_health import collect_system_health
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.components.ui import render_page_header, render_section_header


def render_system_health(db: DatabaseManager) -> None:
    render_page_header(
        "API & System Health",
        "Real-time runtime availability for FastAPI, SQLite, local Whisper ASR, FFmpeg, and local fixture directories.",
    )

    if st.button("Re-run Diagnostics", type="primary", key="health_refresh_btn"):
        st.rerun()

    health = collect_system_health(db, probe_http_api=True)

    api_badge_map = {
        "ok": ("Reachable", "ok"),
        "unreachable": ("Unreachable", "err"),
        "unknown": ("Unknown", "warn"),
    }
    api_lbl, api_kind = api_badge_map.get(health.api_status, ("Unknown", "warn"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "FastAPI Service",
            api_lbl,
            health.api_url,
            api_lbl,
            api_kind,
            tooltip="Live HTTP GET probe to /health. Shows Unreachable when running Streamlit standalone without uvicorn.",
        )
    with c2:
        render_kpi_card(
            "SQLite Store",
            "Ready" if health.sqlite_ready else "Unavailable",
            f"{health.sqlite_size_bytes / 1024:.1f} KB · {health.trace_count} traces",
            "Ready" if health.sqlite_ready else "Error",
            "ok" if health.sqlite_ready else "err",
        )
    with c3:
        render_kpi_card(
            "Local ASR (Whisper)",
            "Available" if health.asr_available else "Unavailable",
            health.asr_backend,
            "Installed" if health.asr_available else "Not Installed",
            "ok" if health.asr_available else "warn",
        )
    with c4:
        render_kpi_card(
            "FFmpeg Codec",
            "Available" if health.ffmpeg_available else "Unavailable",
            health.ffmpeg_path or "WAV native only; install ffmpeg for MP3/M4A/OGG",
            "Found" if health.ffmpeg_available else "Missing",
            "ok" if health.ffmpeg_available else "warn",
        )

    render_section_header("Component Diagnostics Matrix")
    diag_rows = [
        {"component": "Application Version", "status": "Active", "detail": f"v{health.app_version} ({health.environment})"},
        {"component": "Python Runtime", "status": "Active", "detail": f"{sys.version.split()[0]} on {platform.system()} {platform.release()}"},
        {"component": "Streamlit UI", "status": "Active", "detail": st.__version__},
        {"component": "FastAPI HTTP Endpoint", "status": api_lbl, "detail": f"{health.api_url}/health"},
        {"component": "SQLite Database", "status": "Ready" if health.sqlite_ready else "Error", "detail": f"{health.sqlite_path} ({health.sqlite_size_bytes} bytes)"},
        {"component": "SQLite Table Counts", "status": "Measured", "detail": f"traces={health.trace_count}, evaluations={health.evaluation_count}, failures={health.failure_count}, audio_sessions={health.audio_session_count}"},
        {"component": "faster-whisper (CPU INT8)", "status": "Available" if health.asr_available else "Unavailable", "detail": health.asr_backend},
        {"component": "FFmpeg Binary", "status": "Available" if health.ffmpeg_available else "Unavailable", "detail": health.ffmpeg_path or "Not found on PATH"},
        {"component": "Data Directory", "status": "Exists" if health.data_dir_exists else "Missing", "detail": str(db.db_path.parent)},
        {"component": "Golden Dataset Fixture", "status": "Available" if health.golden_dataset_available else "Missing", "detail": f"{health.golden_case_count} cases"},
        {"component": "Sample Traces Fixture", "status": "Available" if health.sample_traces_available else "Missing", "detail": "sample_traces.jsonl"},
    ]
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)
