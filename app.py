"""VoiceBench — Local-First Voice AI Observability & Evaluation Platform."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure voicebench/ root is on sys.path when launched via `streamlit run app.py`
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from dashboard.api_client import get_initialized_db
from dashboard.components.ui import status_badge_html
from dashboard.pages.audio_studio import render_audio_studio
from dashboard.pages.data_ingestion import render_data_ingestion
from dashboard.pages.dataset_management import render_dataset_management
from dashboard.pages.evaluation_results import render_evaluation_results
from dashboard.pages.failure_analysis import render_failure_analysis
from dashboard.pages.latency_analytics import render_latency_analytics
from dashboard.pages.overview import render_overview
from dashboard.pages.settings_page import render_settings_page
from dashboard.pages.system_health import render_system_health
from dashboard.pages.trace_explorer import render_trace_explorer
from dashboard.pages.version_comparison import render_version_comparison
from dashboard.styles import inject_custom_css

st.set_page_config(
    page_title="VoiceBench · Voice AI Observability & Evaluation",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
db = get_initialized_db()

WORKSPACE_PAGES = [
    ("Overview", "📊"),
    ("Audio Lab", "🎙️"),
    ("Trace Explorer", "🔍"),
    ("Latency Analytics", "⚡"),
    ("Evaluations", "✅"),
    ("Regression Testing", "🧬"),
    ("Failure Analysis", "🚨"),
    ("Datasets", "🗂️"),
]

SYSTEM_PAGES = [
    ("Data Ingestion", "📥"),
    ("API & System Health", "🩺"),
    ("Settings", "⚙️"),
]

ALL_PAGES = WORKSPACE_PAGES + SYSTEM_PAGES
PAGE_ICONS = dict(ALL_PAGES)
WORKSPACE_NAMES = {p[0] for p in WORKSPACE_PAGES}

if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGE_ICONS:
    st.session_state["active_page"] = "Overview"

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 4px 4px 14px 4px; border-bottom: 1px solid #26334A; margin-bottom: 8px;">
            <div style="display:flex;align-items:center;gap:10px;">
                <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                    <rect width="28" height="28" rx="8" fill="#1B2740" stroke="#26334A"/>
                    <rect x="6" y="11" width="2.5" height="6" rx="1.25" fill="#35D5D0"/>
                    <rect x="10.5" y="7" width="2.5" height="14" rx="1.25" fill="#6485FF"/>
                    <rect x="15" y="5" width="2.5" height="18" rx="1.25" fill="#35D5D0"/>
                    <rect x="19.5" y="9" width="2.5" height="10" rx="1.25" fill="#6485FF"/>
                </svg>
                <div>
                    <div style="font-size: 16px; font-weight: 700; color: #EDF2FC; letter-spacing: -0.02em; line-height:1.1;">
                        VoiceBench
                    </div>
                    <div style="font-size: 10px; font-weight: 600; color: #9AAAC2; letter-spacing: 0.06em; text-transform: uppercase;">
                        Engineering Workspace
                    </div>
                </div>
            </div>
            <div style="margin-top: 10px; display:flex; gap:6px; flex-wrap:wrap;">
                <span class="vb-badge vb-badge-cyan">LOCAL-FIRST</span>
                <span class="vb-badge vb-badge-neutral">v1.0.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="vb-sidebar-group">Workspace</div>', unsafe_allow_html=True)
    for name, icon in WORKSPACE_PAGES:
        is_active = st.session_state["active_page"] == name
        if st.button(
            f"{icon}  {name}",
            key=f"nav_{name}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = name
            st.rerun()

    st.markdown('<div class="vb-sidebar-group">System</div>', unsafe_allow_html=True)
    for name, icon in SYSTEM_PAGES:
        is_active = st.session_state["active_page"] == name
        if st.button(
            f"{icon}  {name}",
            key=f"nav_{name}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = name
            st.rerun()

    counts = db.get_table_counts()
    db_size_kb = db.db_path.stat().st_size / 1024.0 if db.db_path.exists() else 0.0
    st.markdown(
        f"""
        <div class="vb-sidebar-footer">
            <div style="font-weight:600;color:#EDF2FC;margin-bottom:4px;">Local SQLite Storage</div>
            <div class="vb-mono" style="font-size:11px;color:#9AAAC2;">
                {counts['traces']} traces · {counts['failures']} failures<br>
                {counts['audio_sessions']} audio reports · {db_size_kb:.0f} KB
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Top Navigation / Breadcrumb + Global Trace Search
active_page = st.session_state["active_page"]
section_label = "Workspace" if active_page in WORKSPACE_NAMES else "System"

tb1, tb2, tb3 = st.columns([2.2, 1.5, 1])
with tb1:
    st.markdown(
        f"""
        <div class="vb-topbar">
            <div class="vb-breadcrumb">
                <span>VoiceBench</span>
                <span>/</span>
                <span>{section_label}</span>
                <span>/</span>
                <strong>{active_page}</strong>
            </div>
            <div>{status_badge_html('Local SQLite Active', 'ok')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with tb2:
    g_query = st.text_input(
        "Global Trace Search",
        placeholder="Jump to call_id / session_id...",
        label_visibility="collapsed",
        key="topbar_global_search",
    )
with tb3:
    if st.button("Search Traces →", use_container_width=True, key="topbar_search_btn"):
        if g_query.strip():
            st.session_state["global_trace_search"] = g_query.strip()
        st.session_state["active_page"] = "Trace Explorer"
        st.rerun()

# Active Screen Router
if active_page == "Overview":
    render_overview(db)
elif active_page == "Audio Lab":
    render_audio_studio(db)
elif active_page == "Trace Explorer":
    render_trace_explorer(db)
elif active_page == "Latency Analytics":
    render_latency_analytics(db)
elif active_page == "Evaluations":
    render_evaluation_results(db)
elif active_page == "Regression Testing":
    render_version_comparison(db)
elif active_page == "Failure Analysis":
    render_failure_analysis(db)
elif active_page == "Datasets":
    render_dataset_management(db)
elif active_page == "Data Ingestion":
    render_data_ingestion(db)
elif active_page == "API & System Health":
    render_system_health(db)
elif active_page == "Settings":
    render_settings_page(db)
