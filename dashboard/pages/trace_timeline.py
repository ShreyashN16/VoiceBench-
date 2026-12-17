"""Compatibility wrapper redirecting Trace Timeline to unified Trace Explorer."""

from __future__ import annotations

from backend.database.db import DatabaseManager
from dashboard.pages.trace_explorer import render_trace_explorer


def render_trace_timeline(db: DatabaseManager) -> None:
    render_trace_explorer(db)
