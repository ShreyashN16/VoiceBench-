"""Real-time system health and runtime dependency diagnostics."""

from __future__ import annotations

import requests

from backend.config import settings
from backend.database.db import DatabaseManager
from backend.evaluator.asr_local import get_ffmpeg_path, is_faster_whisper_available
from backend.models.schemas import SystemHealthResponse
from backend.services.evaluation_service import load_golden_dataset

APP_VERSION = "1.0.0"


def probe_api_health(api_url: str | None = None, timeout_s: float = 1.0) -> str:
    """Probe the live FastAPI /health endpoint; return 'ok', 'unreachable', or 'unknown'."""
    target = (api_url or settings.api_url).rstrip("/") + "/health"
    try:
        resp = requests.get(target, timeout=timeout_s)
        if resp.status_code == 200 and resp.json().get("status") == "ok":
            return "ok"
        return "unknown"
    except requests.RequestException:
        return "unreachable"
    except Exception:
        return "unknown"


def collect_system_health(
    db: DatabaseManager,
    probe_http_api: bool = True,
    api_status_override: str | None = None,
) -> SystemHealthResponse:
    """Collect real runtime diagnostics for SQLite, ASR, FFmpeg, and data fixtures."""
    sqlite_ready = False
    counts = {"traces": 0, "evaluations": 0, "failures": 0, "audio_sessions": 0}
    try:
        counts = db.get_table_counts()
        sqlite_ready = True
    except Exception:
        sqlite_ready = False

    db_size = db.db_path.stat().st_size if db.db_path.exists() else 0
    ffmpeg_path = get_ffmpeg_path()
    asr_avail = is_faster_whisper_available()
    golden_avail = settings.golden_dataset_path.exists()
    golden_count = len(load_golden_dataset()) if golden_avail else 0

    if api_status_override in {"ok", "unreachable", "unknown"}:
        api_status = api_status_override
    elif probe_http_api:
        api_status = probe_api_health(settings.api_url)
    else:
        api_status = "unknown"

    return SystemHealthResponse(
        app_version=APP_VERSION,
        environment=settings.env,
        api_status=api_status,  # type: ignore[arg-type]
        api_url=settings.api_url,
        sqlite_ready=sqlite_ready,
        sqlite_path=str(db.db_path),
        sqlite_size_bytes=db_size,
        trace_count=counts["traces"],
        evaluation_count=counts["evaluations"],
        failure_count=counts["failures"],
        audio_session_count=counts["audio_sessions"],
        asr_available=asr_avail,
        asr_backend="faster-whisper (cpu/int8)" if asr_avail else "Unavailable (not installed)",
        ffmpeg_available=ffmpeg_path is not None,
        ffmpeg_path=ffmpeg_path,
        data_dir_exists=settings.db_path.parent.exists(),
        golden_dataset_available=golden_avail,
        golden_case_count=golden_count,
        sample_traces_available=settings.sample_traces_path.exists(),
    )
