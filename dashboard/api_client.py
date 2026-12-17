"""Dashboard data bridge (initializes SQLite and seeds sample data if empty)."""

from __future__ import annotations

from functools import lru_cache

from backend.config import settings
from backend.database.db import DatabaseManager, default_db
from backend.services.evaluation_service import seed_sample_data_if_empty


@lru_cache(maxsize=1)
def get_initialized_db() -> DatabaseManager:
    """Return initialized SQLite DatabaseManager, auto-seeding sample traces on first load."""
    default_db.init_db()
    if settings.auto_seed:
        seed_sample_data_if_empty(default_db)
    return default_db
