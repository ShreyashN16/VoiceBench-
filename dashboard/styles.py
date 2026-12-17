"""VoiceBench Dark-First Developer Design System & Plotly Theme."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg": "#0B1020",
    "sidebar": "#101729",
    "card": "#151F32",
    "elevated": "#1B2740",
    "border": "#26334A",
    "border_hover": "#374969",
    "accent": "#6485FF",
    "secondary": "#35D5D0",
    "success": "#32C997",
    "warning": "#F5B84B",
    "error": "#F16D78",
    "text": "#EDF2FC",
    "text_secondary": "#9AAAC2",
    "text_muted": "#7284A3",
    # Aliases for backward compatibility
    "surface": "#151F32",
    "surface_alt": "#101729",
    "muted": "#9AAAC2",
    "indigo": "#6485FF",
    "cyan": "#35D5D0",
    "emerald": "#32C997",
    "amber": "#F5B84B",
    "rose": "#F16D78",
    "violet": "#9D8BFF",
}


def inject_custom_css() -> None:
    """Inject consistent 8px-grid dark developer workspace styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --vb-bg: #0B1020;
            --vb-sidebar: #101729;
            --vb-card: #151F32;
            --vb-elevated: #1B2740;
            --vb-border: #26334A;
            --vb-accent: #6485FF;
            --vb-cyan: #35D5D0;
            --vb-success: #32C997;
            --vb-warning: #F5B84B;
            --vb-error: #F16D78;
            --vb-text: #EDF2FC;
            --vb-text-2: #9AAAC2;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            font-variant-numeric: tabular-nums;
            color: var(--vb-text);
        }

        .stApp {
            background-color: var(--vb-bg);
        }

        code, pre, .vb-mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
        }

        .block-container {
            padding-top: 16px;
            padding-bottom: 40px;
            padding-left: 24px;
            padding-right: 24px;
            max-width: 1480px;
        }

        /* Accessible focus rings */
        button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {
            outline: 2px solid var(--vb-accent) !important;
            outline-offset: 2px !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--vb-sidebar);
            border-right: 1px solid var(--vb-border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 16px;
            padding-left: 12px;
            padding-right: 12px;
        }
        .vb-sidebar-group {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7284A3;
            padding: 12px 8px 4px 8px;
        }
        .vb-sidebar-footer {
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-radius: 10px;
            padding: 12px;
            margin-top: 12px;
            font-size: 12px;
            color: var(--vb-text-2);
        }

        /* Top Bar & Breadcrumb */
        .vb-topbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 10px 16px;
            margin-bottom: 16px;
            background: var(--vb-sidebar);
            border: 1px solid var(--vb-border);
            border-radius: 12px;
        }
        .vb-breadcrumb {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            color: var(--vb-text-2);
        }
        .vb-breadcrumb strong {
            color: var(--vb-text);
            font-weight: 600;
        }

        /* Page Header */
        .vb-page-header {
            margin-bottom: 16px;
        }
        .vb-page-title {
            font-size: 22px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--vb-text);
            margin: 0;
            line-height: 1.25;
        }
        .vb-page-subtitle {
            font-size: 14px;
            color: var(--vb-text-2);
            margin-top: 4px;
        }

        /* Cards */
        .vb-card {
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-radius: 12px;
            padding: 16px;
            transition: border-color 0.15s ease, background-color 0.15s ease;
            height: 100%;
        }
        .vb-card:hover {
            border-color: #374969;
        }
        .vb-card-elevated {
            background: var(--vb-elevated);
            border: 1px solid var(--vb-border);
            border-radius: 12px;
            padding: 16px;
        }
        .vb-kpi-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 8px;
        }
        .vb-kpi-label {
            color: var(--vb-text-2);
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .vb-kpi-value {
            color: var(--vb-text);
            font-size: 26px;
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .vb-kpi-unit {
            font-size: 13px;
            font-weight: 500;
            color: var(--vb-text-2);
            margin-left: 4px;
        }
        .vb-kpi-sub {
            color: var(--vb-text-2);
            font-size: 12px;
            margin-top: 8px;
            line-height: 1.4;
        }
        .vb-kpi-meta {
            color: #7284A3;
            font-size: 11px;
            margin-top: 4px;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Badges (never color alone - always includes clear label/symbol) */
        .vb-badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }
        .vb-badge-ok { background: rgba(50, 201, 151, 0.14); color: #32C997; border: 1px solid rgba(50, 201, 151, 0.35); }
        .vb-badge-warn { background: rgba(245, 184, 75, 0.14); color: #F5B84B; border: 1px solid rgba(245, 184, 75, 0.35); }
        .vb-badge-err { background: rgba(241, 109, 120, 0.14); color: #F16D78; border: 1px solid rgba(241, 109, 120, 0.35); }
        .vb-badge-info { background: rgba(100, 133, 255, 0.14); color: #8FA7FF; border: 1px solid rgba(100, 133, 255, 0.35); }
        .vb-badge-cyan { background: rgba(53, 213, 208, 0.14); color: #35D5D0; border: 1px solid rgba(53, 213, 208, 0.35); }
        .vb-badge-neutral { background: rgba(154, 170, 194, 0.12); color: #9AAAC2; border: 1px solid #26334A; }

        /* Section headers */
        .vb-section-header {
            font-size: 15px;
            font-weight: 600;
            color: var(--vb-text);
            margin: 20px 0 12px 0;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--vb-border);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        /* Banners */
        .vb-banner {
            border-radius: 10px;
            padding: 12px 16px;
            font-size: 13px;
            line-height: 1.45;
            margin-bottom: 16px;
        }
        .vb-banner-synthetic {
            background: rgba(100, 133, 255, 0.10);
            border: 1px solid rgba(100, 133, 255, 0.32);
            color: #DCE5F9;
        }
        .vb-banner-warn {
            background: rgba(245, 184, 75, 0.10);
            border: 1px solid rgba(245, 184, 75, 0.35);
            color: #FBE4BA;
        }
        .vb-banner-err {
            background: rgba(241, 109, 120, 0.10);
            border: 1px solid rgba(241, 109, 120, 0.35);
            color: #FAD2D6;
        }

        /* Empty states */
        .vb-empty {
            background: var(--vb-card);
            border: 1px dashed var(--vb-border);
            border-radius: 12px;
            padding: 32px 24px;
            text-align: center;
            color: var(--vb-text-2);
            margin: 12px 0;
        }
        .vb-empty-title {
            font-size: 15px;
            font-weight: 600;
            color: var(--vb-text);
            margin-bottom: 6px;
        }

        /* Pipeline flow diagram */
        .vb-pipeline {
            display: flex;
            flex-wrap: wrap;
            align-items: stretch;
            gap: 8px;
            margin: 12px 0 16px 0;
        }
        .vb-stage-box {
            flex: 1 1 180px;
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-radius: 10px;
            padding: 12px 14px;
        }
        .vb-stage-arrow {
            display: flex;
            align-items: center;
            color: #7284A3;
            font-weight: 700;
            font-size: 16px;
            padding: 0 2px;
        }

        /* Transcript bubbles */
        .vb-bubble-user {
            background: #162238;
            border: 1px solid var(--vb-border);
            border-left: 3px solid var(--vb-cyan);
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 8px;
        }
        .vb-bubble-ai {
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-left: 3px solid var(--vb-accent);
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 12px;
        }

        /* Failure finding card */
        .vb-finding-card {
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }

        /* Streamlit widget tuning */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--vb-border);
            border-radius: 10px;
            overflow: hidden;
        }
        div[data-testid="stExpander"] {
            background: var(--vb-card);
            border: 1px solid var(--vb-border);
            border-radius: 10px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--vb-border);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 8px 14px;
            color: var(--vb-text-2);
        }
        .stTabs [aria-selected="true"] {
            color: var(--vb-text) !important;
            background: var(--vb-card) !important;
        }

        /* Responsive adjustments */
        @media (max-width: 900px) {
            .block-container {
                padding-left: 12px;
                padding-right: 12px;
            }
            .vb-kpi-value {
                font-size: 22px;
            }
            .vb-stage-arrow {
                display: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    """Apply consistent VoiceBench dark developer theme to any Plotly chart."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151F32",
        plot_bgcolor="#101729",
        font=dict(family="Inter, sans-serif", color="#EDF2FC", size=12),
        height=height,
        margin=dict(l=16, r=16, t=44 if title else 20, b=20),
        title=dict(text=title, font=dict(size=14, color="#EDF2FC"), x=0.02) if title else None,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#9AAAC2", size=11),
        ),
        xaxis=dict(gridcolor="#26334A", zerolinecolor="#26334A", tickfont=dict(color="#9AAAC2")),
        yaxis=dict(gridcolor="#26334A", zerolinecolor="#26334A", tickfont=dict(color="#9AAAC2")),
    )
    return fig
