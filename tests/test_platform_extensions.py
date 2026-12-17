"""Tests for extended VoiceBench endpoints, local ASR fallback, reports, and Streamlit UI smoke."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.evaluator.asr_local import is_faster_whisper_available, transcribe_audio_local
from backend.evaluator.audio_analyzer import analyze_voice_recording
from backend.evaluator.regression import run_version_comparison
from backend.services.evaluation_service import evaluate_trace, load_golden_dataset
from dashboard.components.reports import build_audio_html_report, build_regression_html_report
from tests.conftest import make_trace


def test_extended_api_endpoints(client: TestClient) -> None:
    # Golden dataset alias
    r_gd = client.get("/api/dataset/golden")
    assert r_gd.status_code == 200
    assert len(r_gd.json()) >= 15

    # System health
    r_sys = client.get("/api/system/health")
    assert r_sys.status_code == 200
    body = r_sys.json()
    assert body["sqlite_ready"] is True
    assert body["api_status"] == "ok"
    assert isinstance(body["asr_available"], bool)
    assert isinstance(body["ffmpeg_available"], bool)

    # Save & retrieve audio session report (metadata only, no raw audio stored)
    sample_wav = settings.sample_audio_dir / "sample_clean_appointment_call.wav"
    analysis = analyze_voice_recording(
        file_bytes=sample_wav.read_bytes(),
        filename=sample_wav.name,
        conversation_language="en",
        reference_transcript="Book a dental checkup",
        hypothesis_transcript="Book a dental checkup",
    )
    r_save = client.post("/api/audio/sessions", json=analysis.model_dump(mode="json"))
    assert r_save.status_code == 201
    sess_id = r_save.json()["audio_session_id"]

    r_list = client.get("/api/audio/sessions")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1
    assert r_list.json()[0]["audio_session_id"] == sess_id

    r_one = client.get(f"/api/audio/sessions/{sess_id}")
    assert r_one.status_code == 200
    assert r_one.json()["filename"] == sample_wav.name

    r_missing = client.get("/api/audio/sessions/nonexistent")
    assert r_missing.status_code == 404


def test_local_asr_unavailable_graceful_fallback() -> None:
    if is_faster_whisper_available():
        return
    sample_wav = settings.sample_audio_dir / "sample_clean_appointment_call.wav"
    res = transcribe_audio_local(sample_wav.read_bytes(), sample_wav.name, model_name="base", language="en")
    assert res.available is False
    assert res.hypothesis_transcript is None
    assert res.segments == []
    assert res.error is not None


def test_expected_state_override_and_db_clear(temp_db: DatabaseManager) -> None:
    tr = make_trace("call_state_1", expected_outcome="booked", expected_state="open")
    temp_db.insert_trace_if_new(tr)

    # make_trace emits conversation_state="closed" -> mismatch with "open"
    res_fail = evaluate_trace(tr)
    assert res_fail.evaluation.task_completed is False

    # Override expected_state="closed" -> passes
    res_ok = evaluate_trace(tr, expected_state_override="closed")
    assert res_ok.evaluation.task_completed is True

    assert temp_db.clear_all_traces() == 1
    assert temp_db.list_traces() == []


def test_light_html_report_builders() -> None:
    cases = load_golden_dataset()
    cmp_res = run_version_comparison("v1.2.0", "v1.3.0", golden_cases=cases)
    reg_html = build_regression_html_report(cmp_res, is_synthetic=True)
    assert "VoiceBench Regression Comparison Report" in reg_html
    assert "SYNTHETIC FIXTURE NOTICE" in reg_html

    sample_wav = settings.sample_audio_dir / "sample_clean_appointment_call.wav"
    aud_res = analyze_voice_recording(sample_wav.read_bytes(), sample_wav.name)
    aud_html = build_audio_html_report(aud_res)
    assert "Not measured (no reference transcript)" in aud_html
    assert "Evidence &amp; Scope Notice" in aud_html


def test_streamlit_all_screens_smoke() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    pages = [
        "Overview",
        "Audio Lab",
        "Trace Explorer",
        "Latency Analytics",
        "Evaluations",
        "Regression Testing",
        "Failure Analysis",
        "Datasets",
        "Data Ingestion",
        "API & System Health",
        "Settings",
    ]
    for page_name in pages:
        at.session_state["active_page"] = page_name
        at.run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
