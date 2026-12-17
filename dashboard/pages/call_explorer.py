"""Compatibility wrapper redirecting Call Explorer to unified Trace Explorer."""

from __future__ import annotations

from backend.database.db import DatabaseManager
from dashboard.pages.trace_explorer import render_trace_explorer


def render_call_explorer(db: DatabaseManager) -> None:
    render_trace_explorer(db)
