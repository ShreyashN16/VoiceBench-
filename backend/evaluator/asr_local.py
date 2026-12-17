"""Optional local faster-whisper (CPU INT8) ASR helper with explicit availability reporting."""

from __future__ import annotations

import importlib.util
import io
import shutil
from functools import lru_cache
from typing import Any

import numpy as np
from pydub import AudioSegment as PydubAudioSegment

from backend.models.schemas import ASRTranscriptSegment, LocalASRResult

SUPPORTED_WHISPER_MODELS = ("tiny", "base", "small", "medium")
SUPPORTED_ASR_LANGUAGES = {
    "auto": None,
    "en": "en",
    "hi": "hi",
    "mr": "mr",
}


def is_faster_whisper_available() -> bool:
    """Return True only if faster-whisper is actually importable in the environment."""
    return importlib.util.find_spec("faster_whisper") is not None


def get_ffmpeg_path() -> str | None:
    """Return resolved ffmpeg binary path if installed on PATH, else None."""
    return shutil.which("ffmpeg")


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str) -> Any:
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe_audio_local(
    file_bytes: bytes,
    filename: str,
    model_name: str = "base",
    language: str = "auto",
) -> LocalASRResult:
    """Run local CPU INT8 Whisper transcription when faster-whisper is installed.

    Never fabricates transcripts or diagnostic probabilities if faster-whisper is unavailable.
    """
    if model_name not in SUPPORTED_WHISPER_MODELS:
        return LocalASRResult(
            available=is_faster_whisper_available(),
            model_name=model_name,
            language=None if language == "auto" else language,
            error=f"Unsupported model '{model_name}'. Choose from: {', '.join(SUPPORTED_WHISPER_MODELS)}.",
        )

    if not is_faster_whisper_available():
        return LocalASRResult(
            available=False,
            model_name=model_name,
            language=None if language == "auto" else language,
            error="Local ASR unavailable: optional dependency 'faster-whisper' is not installed.",
        )

    try:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
        audio = PydubAudioSegment.from_file(io.BytesIO(file_bytes), format=ext)
        mono = audio.set_channels(1).set_frame_rate(16000)
        raw_samples = np.array(mono.get_array_of_samples(), dtype=np.float32)
        max_possible = float(1 << (8 * mono.sample_width - 1))
        samples = raw_samples / max_possible if max_possible > 0 else raw_samples

        model = _load_whisper_model(model_name)
        lang_code = SUPPORTED_ASR_LANGUAGES.get(language, None if language == "auto" else language)
        segments_iter, info = model.transcribe(samples, language=lang_code)

        out_segments: list[ASRTranscriptSegment] = []
        texts: list[str] = []
        for idx, seg in enumerate(segments_iter):
            seg_text = (seg.text or "").strip()
            if seg_text:
                texts.append(seg_text)
            out_segments.append(
                ASRTranscriptSegment(
                    segment_index=idx,
                    start_ms=round(float(seg.start) * 1000.0, 1),
                    end_ms=round(float(seg.end) * 1000.0, 1),
                    text=seg_text,
                    avg_logprob=round(float(seg.avg_logprob), 4) if getattr(seg, "avg_logprob", None) is not None else None,
                    no_speech_prob=round(float(seg.no_speech_prob), 4) if getattr(seg, "no_speech_prob", None) is not None else None,
                )
            )

        detected_lang = getattr(info, "language", None) or lang_code
        return LocalASRResult(
            available=True,
            model_name=model_name,
            language=detected_lang,
            hypothesis_transcript=" ".join(texts) if texts else None,
            segments=out_segments,
        )
    except Exception as exc:
        return LocalASRResult(
            available=True,
            model_name=model_name,
            language=None if language == "auto" else language,
            error=f"Local ASR transcription failed: {exc}",
        )
