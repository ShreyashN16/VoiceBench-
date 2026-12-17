"""Application configuration for VoiceBench without hardcoded paths."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_var: str, default_relative: str) -> Path:
    raw = os.getenv(env_var, default_relative)
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p)


class Settings:
    """Centralized runtime settings loaded from environment variables."""

    def __init__(self) -> None:
        self.env: str = os.getenv("VOICEBENCH_ENV", "development")
        self.log_level: str = os.getenv("VOICEBENCH_LOG_LEVEL", "INFO").upper()
        self.db_path: Path = _resolve_path("VOICEBENCH_DB_PATH", "data/voicebench.db")
        self.sample_traces_path: Path = _resolve_path(
            "VOICEBENCH_SAMPLE_TRACES_PATH", "data/sample_traces.jsonl"
        )
        self.golden_dataset_path: Path = _resolve_path(
            "VOICEBENCH_GOLDEN_DATASET_PATH", "data/golden_dataset.json"
        )
        self.sample_audio_dir: Path = _resolve_path(
            "VOICEBENCH_SAMPLE_AUDIO_DIR", "data/sample_audio"
        )
        self.api_host: str = os.getenv("VOICEBENCH_API_HOST", "0.0.0.0")
        self.api_port: int = int(os.getenv("VOICEBENCH_API_PORT", "8000"))
        self.api_url: str = os.getenv("VOICEBENCH_API_URL", "http://127.0.0.1:8000")
        self.auto_seed: bool = os.getenv("VOICEBENCH_AUTO_SEED", "true").lower() in {
            "1",
            "true",
            "yes",
        }


settings = Settings()


def configure_logging(level: str | None = None) -> None:
    """Configure structured logging for VoiceBench."""
    log_level = getattr(logging, (level or settings.log_level).upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
