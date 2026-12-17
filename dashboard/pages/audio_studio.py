"""Audio Lab — Voice Recording Signal Diagnostics, Optional Local ASR, & WER/CER."""

from __future__ import annotations

import html
import json
import uuid
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.evaluator.asr_local import (
    SUPPORTED_WHISPER_MODELS,
    get_ffmpeg_path,
    is_faster_whisper_available,
    transcribe_audio_local,
)
from backend.evaluator.audio_analyzer import analyze_voice_recording
from backend.evaluator.wer import compute_wer_details
from backend.models.schemas import AudioSessionRecord
from dashboard.components.audio_player import render_waveform_audio_player
from dashboard.components.kpi_cards import fmt_ms, fmt_pct, render_kpi_card
from dashboard.components.reports import build_audio_html_report
from dashboard.components.ui import (
    render_empty_state,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from dashboard.styles import PALETTE, apply_plotly_theme


def _load_audio_bytes_and_name() -> tuple[bytes | None, str | None]:
    uploaded = st.session_state.get("audio_lab_uploaded_bytes")
    if uploaded is not None:
        return uploaded
    return None, None


def render_audio_studio(db: DatabaseManager) -> None:
    render_page_header(
        "Audio Lab",
        "Inspect voice recordings locally with signal diagnostics, adaptive VAD segmentation, optional local Whisper ASR, and reference-based WER/CER.",
    )

    ffmpeg_path = get_ffmpeg_path()
    asr_available = is_faster_whisper_available()

    # Upload & Sample Selector
    col_up, col_demo = st.columns([1.8, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Drag and drop a voice recording (WAV, MP3, M4A, FLAC, OGG, AAC, WMA, WEBM)",
            type=["wav", "mp3", "m4a", "flac", "ogg", "aac", "wma", "webm"],
            key="audio_studio_uploader",
        )
    with col_demo:
        sample_files = sorted(settings.sample_audio_dir.glob("*.wav")) if settings.sample_audio_dir.exists() else []
        sample_names = [p.name for p in sample_files]
        selected_sample = st.selectbox(
            "Or load a synthetic sample WAV",
            ["(None)"] + sample_names,
            key="sample_wav_select",
        )
        if not ffmpeg_path:
            st.caption("FFmpeg not detected on PATH: `.wav` decodes natively; compressed formats (`.mp3`, `.m4a`, `.ogg`, `.aac`, `.wma`) require `ffmpeg`.")

    file_bytes: bytes | None = None
    filename: str | None = None
    is_sample_fixture = False

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        filename = uploaded.name
    elif selected_sample != "(None)":
        sample_path = settings.sample_audio_dir / selected_sample
        if sample_path.exists():
            file_bytes = sample_path.read_bytes()
            filename = sample_path.name
            is_sample_fixture = True

    # Saved Audio Session Reports History (expander at bottom or side)
    if file_bytes is None or filename is None:
        render_empty_state(
            "No recording loaded",
            "Drop an audio file above or select one of the built-in sample WAV recordings to run signal diagnostics.",
        )
        _render_saved_sessions_section(db)
        return

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
    size_kb = len(file_bytes) / 1024.0

    # File metadata & codec status strip
    if ext != "wav" and not ffmpeg_path:
        st.markdown(
            f"""
            <div class="vb-banner vb-banner-err">
                <strong>Codec Requirement Missing:</strong> Uploaded file <code>{html.escape(filename)}</code>
                requires <code>ffmpeg</code> for decoding. Install FFmpeg and ensure it is on PATH, or upload a <code>.wav</code> file.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f"""
        <div class="vb-card" style="padding:12px 16px;margin-bottom:14px;display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;">
            <div>
                <span style="font-weight:600;color:#EDF2FC;" class="vb-mono">{html.escape(filename)}</span>
                <span style="color:#9AAAC2;font-size:12px;margin-left:10px;">{size_kb:.1f} KB · {ext.upper()}</span>
                {(' ' + status_badge_html('SYNTHETIC SAMPLE', 'info')) if is_sample_fixture else ''}
            </div>
            <div>
                {status_badge_html('In-Memory Processing Only (Raw Audio Not Saved)', 'cyan')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Configuration Row: Language, Version, ASR Settings
    with st.container():
        cfg1, cfg2, cfg3, cfg4, cfg5 = st.columns([1, 1, 1, 1, 1.2])
        with cfg1:
            lang = st.selectbox(
                "Language",
                ["auto", "en", "hi", "mr", "hinglish"],
                index=1,
                key="audio_lang",
            )
        with cfg2:
            version = st.text_input("Agent Version Tag", value="audio-eval-v1", key="audio_ver")
        with cfg3:
            default_asr_idx = SUPPORTED_WHISPER_MODELS.index(st.session_state.get("pref_asr_model", "base")) if st.session_state.get("pref_asr_model", "base") in SUPPORTED_WHISPER_MODELS else 1
            asr_model = st.selectbox(
                "Whisper Model (CPU INT8)",
                list(SUPPORTED_WHISPER_MODELS),
                index=default_asr_idx,
                key="audio_asr_model",
                disabled=not asr_available,
            )
        with cfg4:
            asr_enabled = st.toggle(
                "Local ASR",
                value=asr_available,
                disabled=not asr_available,
                key="audio_asr_enabled",
                help="Runs local faster-whisper CPU INT8 transcription when installed.",
            )
        with cfg5:
            if asr_available:
                st.markdown(
                    f'<div style="padding-top:24px;">{status_badge_html("ASR Ready · CPU INT8", "ok")}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="padding-top:24px;">{status_badge_html("ASR Unavailable (faster-whisper not installed)", "warn")}</div>',
                    unsafe_allow_html=True,
                )

    if not asr_available:
        st.caption(
            "Local `faster-whisper` is not installed in this environment. Signal/VAD diagnostics and reference-based WER/CER work normally; "
            "you can paste or edit a hypothesis transcript manually below."
        )

    # Optional local ASR execution (cached in session_state per file+model+lang)
    asr_cache_key = f"{filename}:{len(file_bytes)}:{asr_model}:{lang}"
    asr_result = st.session_state.get("audio_lab_asr_cache", {}).get(asr_cache_key)
    if asr_available and asr_enabled:
        run_asr_col, _ = st.columns([1.4, 3])
        with run_asr_col:
            if st.button("Run Local Whisper Transcription", type="primary", key="run_local_asr_btn"):
                with st.spinner(f"Running local faster-whisper ({asr_model}, CPU INT8)..."):
                    asr_result = transcribe_audio_local(
                        file_bytes=file_bytes,
                        filename=filename,
                        model_name=asr_model,
                        language="auto" if lang == "hinglish" else lang,
                    )
                    st.session_state.setdefault("audio_lab_asr_cache", {})[asr_cache_key] = asr_result
                    if asr_result.hypothesis_transcript:
                        st.session_state[f"audio_hyp_{filename}"] = asr_result.hypothesis_transcript
                    st.rerun()

    # Editable Hypothesis & Human Reference Transcript
    render_section_header("Transcript Hypothesis & Human Reference")
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        hyp_key = f"audio_hyp_{filename}"
        if hyp_key not in st.session_state:
            st.session_state[hyp_key] = (asr_result.hypothesis_transcript or "") if asr_result else ""
        hyp_text = st.text_area(
            "Transcript Hypothesis (HYPOTHESIS — Unverified ASR / Manual Input)",
            key=hyp_key,
            height=100,
            placeholder="Paste ASR output or run local Whisper when installed...",
        )
    with t_col2:
        ref_text = st.text_area(
            "Human Reference Transcript (Ground Truth — Required for WER/CER)",
            key=f"audio_ref_{filename}",
            height=100,
            placeholder="Enter verified human transcript to measure WER & CER...",
        )

    with st.expander("Optional: Expected & Extracted Structured Fields (JSON)"):
        f1, f2 = st.columns(2)
        with f1:
            exp_json = st.text_area("Expected Fields (JSON)", placeholder='{"intent": "book_appointment", "time": "10:00"}', key="audio_exp_json")
        with f2:
            act_json = st.text_area("Extracted Fields (JSON)", placeholder='{"intent": "book_appointment", "time": "10:00"}', key="audio_act_json")

    exp_dict = None
    act_dict = None
    try:
        if exp_json.strip():
            exp_dict = json.loads(exp_json)
            if not isinstance(exp_dict, dict):
                st.error("Expected Fields must be a JSON object.")
                return
        if act_json.strip():
            act_dict = json.loads(act_json)
            if not isinstance(act_dict, dict):
                st.error("Extracted Fields must be a JSON object.")
                return
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON in expected/extracted fields: {exc.msg}")
        return

    analysis_lang = "en" if lang == "auto" else lang
    try:
        result = analyze_voice_recording(
            file_bytes=file_bytes,
            filename=filename,
            conversation_language=analysis_lang,
            agent_version=version.strip() or "audio-eval-v1",
            reference_transcript=ref_text.strip() or None,
            hypothesis_transcript=hyp_text.strip() or None,
            expected_fields=exp_dict,
            actual_fields=act_dict,
        )
    except Exception as exc:
        st.error(f"Audio decoding or analysis failed for '{filename}': {exc}")
        return

    # Interactive Audio Player + Waveform Scrubber
    render_section_header("Audio Waveform & Playback Controls")
    seek_ms = st.session_state.get("audio_lab_seek_ms")
    render_waveform_audio_player(
        file_bytes=file_bytes,
        filename=filename,
        waveform_preview=result.waveform_preview,
        segments=result.segments,
        duration_ms=result.duration_ms,
        seek_to_ms=seek_ms,
    )

    # Signal Diagnostics Scorecard
    render_section_header("Signal & Acoustic Diagnostics")
    health_badge = "ok" if result.acoustic_health_score >= 80 else ("warn" if result.acoustic_health_score >= 60 else "err")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        render_kpi_card("Acoustic Health", f"{result.acoustic_health_score:.0f}/100", f"{result.sample_rate_hz} Hz · {result.channels} ch", "Score", health_badge)
    with s2:
        render_kpi_card("Duration", f"{result.duration_ms / 1000:.2f} s", f"Speech: {result.speech_ratio * 100:.1f}%")
    with s3:
        render_kpi_card("Peak / RMS", f"{result.peak_dbfs:.1f} dBFS", f"RMS: {result.rms_dbfs:.1f} dBFS")
    with s4:
        render_kpi_card("Est. SNR", f"{result.estimated_snr_db:.1f} dB", f"Noise floor: {result.noise_floor_dbfs:.1f} dBFS")
    with s5:
        low_energy_pct = (1.0 - result.speech_ratio) * 100.0
        render_kpi_card("Low-Energy / Dead Air", f"{low_energy_pct:.1f}%", f"Dead air (>=2s): {result.dead_air_count} ({result.dead_air_ms:.0f} ms)")
    with s6:
        render_kpi_card(
            "Clipped Ratio",
            f"{result.clipping_ratio * 100:.3f}%",
            f"Gaps P50: {fmt_ms(result.response_gap_p50_ms)}",
            "Clipped" if result.clipping_ratio > 0.005 else "Clean",
            "err" if result.clipping_ratio > 0.005 else "ok",
        )

    # Transcript & WER/CER Metrics
    render_section_header("Transcript Quality & Speaking Metrics")
    hyp_clean = hyp_text.strip()
    ref_clean = ref_text.strip()
    word_count = len(hyp_clean.split()) if hyp_clean else 0
    char_count = len(hyp_clean) if hyp_clean else 0
    speech_min = (result.duration_ms * result.speech_ratio) / 60000.0
    wpm = round(word_count / speech_min, 1) if (word_count > 0 and speech_min > 0.01) else None
    wer_details = compute_wer_details(ref_clean or None, hyp_clean or None)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card(
            "WER",
            fmt_pct(result.evaluation.wer, "Not measured"),
            f"S:{wer_details.substitutions} D:{wer_details.deletions} I:{wer_details.insertions}" if wer_details else "Requires human reference & hypothesis",
            "Measured" if result.evaluation.wer is not None else "Not measured",
            "ok" if (result.evaluation.wer is not None and result.evaluation.wer < 0.15) else ("warn" if result.evaluation.wer is not None else "neutral"),
        )
    with m2:
        render_kpi_card(
            "CER",
            fmt_pct(result.evaluation.cer, "Not measured"),
            "Character edit rate" if result.evaluation.cer is not None else "Requires human reference & hypothesis",
        )
    with m3:
        render_kpi_card("Hypothesis Words / Chars", f"{word_count} / {char_count}", f"VAD segments: {len(result.segments)}")
    with m4:
        render_kpi_card("Approx. Speaking Rate", f"{wpm} WPM" if wpm is not None else "N/A", "Estimated over active speech duration")
    with m5:
        render_kpi_card("Inter-Segment Gaps", fmt_ms(result.response_gap_p50_ms), f"P95: {fmt_ms(result.response_gap_p95_ms)} · Barge-ins: {result.estimated_interruptions}")

    # Evidence transparency callout
    st.markdown(
        """
        <div class="vb-banner vb-banner-warn">
            <strong>Evidence Boundaries:</strong>
            (1) Automatic transcripts are <strong>hypotheses</strong>, not ground truth.
            (2) WER/CER is only computed when a human reference transcript is provided.
            (3) Energy-based speech segments do <strong>not</strong> constitute speaker diarization.
            (4) Model <code>avg_logprob</code> and <code>no_speech_prob</code> are raw model diagnostics, not calibrated correctness probabilities.
            (5) Raw audio analysis alone does not measure downstream LLM latency or task completion.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Detailed Plotly VAD Chart + Segment Tables
    wf_df = pd.DataFrame(result.waveform_preview)
    fig = go.Figure()
    if not wf_df.empty:
        fig.add_trace(
            go.Scatter(
                x=wf_df["time_ms"],
                y=wf_df["rms"],
                mode="lines",
                name="RMS Energy",
                line=dict(color=PALETTE["secondary"], width=1.8),
                fill="tozeroy",
                fillcolor="rgba(53, 213, 208, 0.12)",
            )
        )
    for seg in result.segments:
        if seg.kind == "speech":
            color = "rgba(100, 133, 255, 0.16)" if seg.speaker_slot == "ai_agent" else "rgba(50, 201, 151, 0.16)"
            fig.add_vrect(x0=seg.start_ms, x1=seg.end_ms, fillcolor=color, line_width=0)
        elif seg.kind == "crosstalk_or_barge_in":
            fig.add_vrect(x0=seg.start_ms, x1=seg.end_ms, fillcolor="rgba(241, 109, 120, 0.24)", line_width=0)
        elif seg.kind == "silence" and seg.duration_ms >= 2000.0:
            fig.add_vrect(x0=seg.start_ms, x1=seg.end_ms, fillcolor="rgba(245, 184, 75, 0.20)", line_width=0)
    fig.update_layout(xaxis_title="Timeline (ms)", yaxis_title="Normalized RMS")
    st.plotly_chart(
        apply_plotly_theme(fig, height=280, title=f"Frame-Level RMS Energy & Adaptive VAD Overlay — {result.filename}"),
        use_container_width=True,
    )

    col_seg, col_diag = st.columns([1.35, 1])
    with col_seg:
        render_section_header("Timestamped Segments", "Click Jump to seek player")
        if asr_result and asr_result.segments:
            st.caption("Local Whisper ASR Hypothesis Segments (with raw model diagnostics)")
            asr_df = pd.DataFrame([s.model_dump() for s in asr_result.segments])
            st.dataframe(asr_df, use_container_width=True, hide_index=True)

        st.caption("Acoustic VAD Energy Segments (heuristic alternating energy slots — not speaker diarization)")
        seg_df = pd.DataFrame([s.model_dump() for s in result.segments])
        st.dataframe(seg_df, use_container_width=True, hide_index=True)
        if result.segments:
            seg_opts = [
                f"#{s.segment_index} [{s.kind}] {s.start_ms:.0f}–{s.end_ms:.0f} ms"
                for s in result.segments
            ]
            chosen_seg = st.selectbox("Seek Player to Segment", seg_opts, key="audio_seek_seg_sel")
            if st.button("Seek Player to Selected Segment", key="audio_seek_btn"):
                idx = seg_opts.index(chosen_seg)
                st.session_state["audio_lab_seek_ms"] = result.segments[idx].start_ms
                st.rerun()

    with col_diag:
        render_section_header("Diagnostics, Persistence & Reports")
        for note in result.analysis_notes:
            st.info(note)
        if result.failures:
            for f in result.failures:
                st.warning(f"**{f.category}** ({f.confidence}): {f.evidence}")
        else:
            st.success("No acoustic cutoff or structural failures detected in synthesized trace.")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Session Report", type="primary", use_container_width=True, key="audio_save_session_btn"):
                rec = AudioSessionRecord(
                    audio_session_id=f"audsess_{uuid.uuid4().hex[:10]}",
                    filename=result.filename,
                    format=result.format,
                    conversation_language=analysis_lang,
                    agent_version=version.strip() or "audio-eval-v1",
                    duration_ms=result.duration_ms,
                    sample_rate_hz=result.sample_rate_hz,
                    channels=result.channels,
                    acoustic_health_score=result.acoustic_health_score,
                    wer=result.evaluation.wer,
                    cer=result.evaluation.cer,
                    hypothesis_transcript=hyp_clean or None,
                    reference_transcript=ref_clean or None,
                    asr_model=asr_model if (asr_available and asr_enabled and asr_result and not asr_result.error) else None,
                    created_at=datetime.now(timezone.utc),
                    analysis=result,
                )
                db.save_audio_session(rec)
                st.success(f"Saved report `{rec.audio_session_id}` (metadata only; raw audio not stored).")

        with b2:
            if st.button("Ingest Trace to DB", use_container_width=True, key="audio_ingest_trace_btn"):
                db.insert_trace_if_new(result.generated_trace)
                db.save_evaluation(result.evaluation)
                st.success(f"Ingested `{result.generated_trace.call_id}` into Trace Explorer.")

        asr_status_str = (
            f"faster-whisper ({asr_model}, CPU INT8)"
            if (asr_available and asr_result and not asr_result.error)
            else "Unavailable / Manual hypothesis"
        )
        html_report = build_audio_html_report(
            result,
            hypothesis=hyp_clean or None,
            reference=ref_clean or None,
            asr_status=asr_status_str,
        )
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Export Light HTML Report",
                data=html_report,
                file_name=f"voicebench_audio_{result.filename}.html",
                mime="text/html",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Export Analysis JSON",
                data=result.model_dump_json(indent=2),
                file_name=f"voicebench_audio_{result.filename}.json",
                mime="application/json",
                use_container_width=True,
            )

    _render_saved_sessions_section(db)


def _render_saved_sessions_section(db: DatabaseManager) -> None:
    sessions = db.list_audio_sessions(limit=50)
    render_section_header("Saved Audio Session Reports", f"{len(sessions)} saved")
    if not sessions:
        st.caption("No saved audio session reports yet. Analyze a recording and click 'Save Session Report'.")
        return

    rows = [
        {
            "session_id": s.audio_session_id,
            "filename": s.filename,
            "language": s.conversation_language,
            "duration_s": round(s.duration_ms / 1000.0, 2),
            "health_score": s.acoustic_health_score,
            "wer": fmt_pct(s.wer, "Not measured"),
            "cer": fmt_pct(s.cer, "Not measured"),
            "asr_model": s.asr_model or "None",
            "created_at": s.created_at.isoformat(),
        }
        for s in sessions
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
