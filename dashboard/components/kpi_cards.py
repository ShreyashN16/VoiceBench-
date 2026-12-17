"""Reusable KPI metric cards and deterministic formatting helpers."""

from __future__ import annotations

import html

import streamlit as st


def fmt_ms(val: float | None, missing_label: str = "N/A") -> str:
    return f"{val:.0f} ms" if val is not None else missing_label


def fmt_pct(val: float | None, missing_label: str = "N/A") -> str:
    return f"{val * 100:.1f}%" if val is not None else missing_label


def fmt_num(val: float | int | None, suffix: str = "", missing_label: str = "N/A") -> str:
    if val is None:
        return missing_label
    return f"{val}{suffix}"


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    badge_text: str | None = None,
    badge_kind: str = "info",
    sample_info: str | None = None,
    tooltip: str | None = None,
) -> None:
    """Render a structured KPI card with sample-count transparency and optional tooltip."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext) if subtext else ""
    safe_tip = f' title="{html.escape(tooltip)}"' if tooltip else ""
    badge_html = (
        f'<span class="vb-badge vb-badge-{badge_kind}">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    sub_html = f'<div class="vb-kpi-sub">{safe_sub}</div>' if safe_sub else ""
    meta_html = f'<div class="vb-kpi-meta">{html.escape(sample_info)}</div>' if sample_info else ""
    st.markdown(
        f"""
        <div class="vb-card"{safe_tip}>
            <div class="vb-kpi-header">
                <span class="vb-kpi-label">{safe_label}</span>
                {badge_html}
            </div>
            <div class="vb-kpi-value">{safe_value}</div>
            {sub_html}
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
