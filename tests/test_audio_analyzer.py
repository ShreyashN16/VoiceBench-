"""Tests for deterministic local voice recording analyzer."""

from __future__ import annotations

from pathlib import Path

from backend.config import settings
from backend.evaluator.audio_analyzer import analyze_voice_recording


def test_analyze_clean_and_noisy_sample_wavs() -> None:
    clean_path = settings.sample_audio_dir / "sample_clean_appointment_call.wav"
    noisy_path = settings.sample_audio_dir / "sample_noisy_barge_in_call.wav"
    assert clean_path.exists()
    assert noisy_path.exists()

    clean_res = analyze_voice_recording(
        file_bytes=clean_path.read_bytes(),
        filename=clean_path.name,
        conversation_language="en",
        reference_transcript="Book a dental checkup",
        hypothesis_transcript="Book a dental checkup",
    )
    assert clean_res.duration_ms > 7000
    assert clean_res.turn_count >= 3
    assert clean_res.dead_air_count == 0
    assert clean_res.evaluation.wer == 0.0
    assert clean_res.acoustic_health_score >= 80.0

    noisy_res = analyze_voice_recording(
        file_bytes=noisy_path.read_bytes(),
        filename=noisy_path.name,
        conversation_language="en",
    )
    assert noisy_res.dead_air_count >= 1
    assert noisy_res.dead_air_ms >= 2000.0
    assert noisy_res.abrupt_ending is True
