"""Reusable Plotly charts for VoiceBench observability & evaluation screens."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.styles import PALETTE, apply_plotly_theme


def stage_latency_bar_chart(df_eval: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of mean measured stage latencies by agent version."""
    stages = ["stt_latency_ms", "llm_ttft_ms", "llm_completion_ms", "tts_ttfa_ms", "tts_completion_ms"]
    labels = ["STT", "LLM TTFT", "LLM Total", "TTS TTFA", "TTS Total"]
    fig = go.Figure()
    colors = [PALETTE["secondary"], PALETTE["accent"], PALETTE["success"], PALETTE["warning"]]
    versions = sorted(df_eval["agent_version"].dropna().unique())

    for idx, ver in enumerate(versions):
        sub = df_eval[df_eval["agent_version"] == ver]
        means: list[float | None] = []
        texts: list[str] = []
        for s in stages:
            vals = sub[s].dropna() if s in sub.columns else pd.Series(dtype=float)
            if vals.empty:
                means.append(None)
                texts.append("N/A")
            else:
                m = float(vals.mean())
                means.append(m)
                texts.append(f"{m:.0f}ms (n={len(vals)})")
        fig.add_trace(
            go.Bar(
                name=ver,
                x=labels,
                y=[m if m is not None else 0 for m in means],
                marker_color=colors[idx % len(colors)],
                text=texts,
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Mean Measured Latency (ms)")
    return apply_plotly_theme(fig, height=330, title="Pipeline Stage Mean Latency by Agent Version")


def failure_category_chart(failure_counts: dict[str, int]) -> go.Figure:
    """Horizontal bar chart of failure counts by category."""
    if not failure_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No classified failures in current selection",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color="#9AAAC2", size=13),
        )
        return apply_plotly_theme(fig, height=330, title="Failure Category Distribution")

    items = sorted(failure_counts.items(), key=lambda x: x[1])
    cats = [k for k, _ in items]
    counts = [v for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=counts,
            y=cats,
            orientation="h",
            marker_color=PALETTE["error"],
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Failure Findings", yaxis_title="")
    return apply_plotly_theme(fig, height=330, title="Failure Category Distribution")


def language_distribution_chart(lang_counts: dict[str, int]) -> go.Figure:
    """Bar chart of calls by conversation language."""
    if not lang_counts:
        fig = go.Figure()
        return apply_plotly_theme(fig, height=300, title="Language Distribution")

    items = sorted(lang_counts.items(), key=lambda x: -x[1])
    fig = go.Figure(
        go.Bar(
            x=[k.upper() for k, _ in items],
            y=[v for _, v in items],
            marker_color=PALETTE["secondary"],
            text=[v for _, v in items],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Language", yaxis_title="Calls")
    return apply_plotly_theme(fig, height=300, title="Language Distribution")


def call_volume_over_time_chart(df_traces: pd.DataFrame) -> go.Figure:
    """Timeline bar chart of conversation volume grouped by hour/day."""
    if df_traces.empty or "timestamp" not in df_traces.columns:
        fig = go.Figure()
        return apply_plotly_theme(fig, height=300, title="Conversation Volume Over Time")

    tmp = df_traces.copy()
    tmp["ts"] = pd.to_datetime(tmp["timestamp"], utc=True, errors="coerce")
    tmp = tmp.dropna(subset=["ts"])
    if tmp.empty:
        fig = go.Figure()
        return apply_plotly_theme(fig, height=300, title="Conversation Volume Over Time")

    span_hours = (tmp["ts"].max() - tmp["ts"].min()).total_seconds() / 3600.0
    freq = "h" if span_hours <= 48 else "D"
    tmp["bucket"] = tmp["ts"].dt.floor(freq)
    grouped = tmp.groupby(["bucket", "status_label"]).size().reset_index(name="calls")

    color_map = {
        "Clean": PALETTE["success"],
        "Issues": PALETTE["error"],
        "Unevaluated": PALETTE["text_muted"],
    }
    fig = px.bar(
        grouped,
        x="bucket",
        y="calls",
        color="status_label",
        color_discrete_map=color_map,
        barmode="stack",
    )
    fig.update_layout(xaxis_title="Timestamp (UTC)", yaxis_title="Calls", legend_title_text="")
    return apply_plotly_theme(fig, height=300, title="Conversation Volume Over Time")


def latency_distribution_chart(df_eval: pd.DataFrame) -> go.Figure:
    """Histogram of measured end-to-end latencies (never plots missing values)."""
    valid = df_eval.dropna(subset=["end_to_end_ms"]) if "end_to_end_ms" in df_eval.columns else pd.DataFrame()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No measured end-to-end latency values available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color="#9AAAC2", size=13),
        )
        return apply_plotly_theme(fig, height=300, title="End-to-End Latency Distribution (Measured Only)")

    fig = px.histogram(
        valid,
        x="end_to_end_ms",
        color="agent_version",
        nbins=14,
        barmode="overlay",
        color_discrete_sequence=[PALETTE["secondary"], PALETTE["accent"], PALETTE["success"]],
    )
    fig.update_layout(xaxis_title="Measured E2E Latency (ms)", yaxis_title="Call Count", legend_title_text="")
    return apply_plotly_theme(fig, height=300, title="End-to-End Latency Distribution (Measured Only)")


def version_performance_chart(df_eval: pd.DataFrame) -> go.Figure:
    """Grouped comparison of key measured quality rates per agent version."""
    if df_eval.empty:
        fig = go.Figure()
        return apply_plotly_theme(fig, height=300, title="Agent Version Performance")

    versions = sorted(df_eval["agent_version"].dropna().unique())
    metrics = [
        ("field_acc", "Field Exact Match"),
        ("task_completed_num", "Task Completion"),
        ("wer", "Mean WER (Lower Better)"),
    ]
    tmp = df_eval.copy()
    tmp["task_completed_num"] = tmp["task_completed"].apply(
        lambda v: 1.0 if v is True else (0.0 if v is False else None)
    )

    fig = go.Figure()
    colors = [PALETTE["accent"], PALETTE["secondary"], PALETTE["warning"]]
    for idx, ver in enumerate(versions):
        sub = tmp[tmp["agent_version"] == ver]
        vals = []
        texts = []
        for col, _ in metrics:
            s = sub[col].dropna() if col in sub.columns else pd.Series(dtype=float)
            if s.empty:
                vals.append(0.0)
                texts.append("N/A")
            else:
                pct = float(s.mean()) * 100.0
                vals.append(pct)
                texts.append(f"{pct:.1f}% (n={len(s)})")
        fig.add_trace(
            go.Bar(
                name=ver,
                x=[lbl for _, lbl in metrics],
                y=vals,
                marker_color=colors[idx % len(colors)],
                text=texts,
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Rate (%)", yaxis_range=[0, 118])
    return apply_plotly_theme(fig, height=300, title="Agent Version Quality Summary")
