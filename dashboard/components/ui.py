"""Reusable UI primitives: headers, badges, empty states, banners, and pipeline views."""

from __future__ import annotations

import html

import streamlit as st


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="vb-page-header">
            <h1 class="vb-page-title">{html.escape(title)}</h1>
            <div class="vb-page-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, right_label: str | None = None) -> None:
    right_html = (
        f'<span class="vb-badge vb-badge-neutral">{html.escape(right_label)}</span>'
        if right_label
        else ""
    )
    st.markdown(
        f'<div class="vb-section-header"><span>{html.escape(title)}</span>{right_html}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="vb-empty">
            <div class="vb-empty-title">{html.escape(title)}</div>
            <div>{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_banner(synthetic_count: int, total_count: int | None = None, context: str = "dataset") -> None:
    if synthetic_count <= 0:
        return
    scope = f"{synthetic_count} of {total_count} traces" if total_count is not None else f"{synthetic_count} items"
    st.markdown(
        f"""
        <div class="vb-banner vb-banner-synthetic">
            <strong>SYNTHETIC FIXTURE DATA ({html.escape(context.upper())}):</strong>
            {html.escape(scope)} are explicitly marked <code>is_synthetic=True</code> for deterministic
            demonstration and regression testing. Do not interpret synthetic metrics as real production performance.
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(label: str, kind: str = "neutral") -> str:
    icons = {
        "ok": "✓",
        "warn": "▲",
        "err": "✕",
        "info": "●",
        "cyan": "◆",
        "neutral": "•",
    }
    icon = icons.get(kind, "•")
    return f'<span class="vb-badge vb-badge-{kind}">{icon} {html.escape(label)}</span>'


def render_pipeline_flow(stages: list[dict[str, str]]) -> None:
    """Render horizontal STT -> LLM -> TTS pipeline cards with explicit instrumentation status."""
    parts: list[str] = ['<div class="vb-pipeline">']
    for idx, stg in enumerate(stages):
        if idx > 0:
            parts.append('<div class="vb-stage-arrow">→</div>')
        badge = status_badge_html(stg.get("status_label", "Unknown"), stg.get("status_kind", "neutral"))
        parts.append(
            f"""
            <div class="vb-stage-box">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                    <span style="font-size:12px;font-weight:700;color:#EDF2FC;">{html.escape(stg["name"])}</span>
                    {badge}
                </div>
                <div class="vb-mono" style="font-size:16px;font-weight:700;color:#EDF2FC;margin-bottom:4px;">
                    {html.escape(stg["duration"])}
                </div>
                <div style="font-size:11px;color:#9AAAC2;">Provider: <span class="vb-mono">{html.escape(stg.get("provider", "Not instrumented"))}</span></div>
                <div style="font-size:11px;color:#7284A3;">{html.escape(stg.get("detail", ""))}</div>
            </div>
            """
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
