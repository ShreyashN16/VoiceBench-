"""FastAPI application entrypoint for VoiceBench."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import configure_logging, settings
from backend.database.db import DatabaseManager, default_db
from backend.services.evaluation_service import seed_sample_data_if_empty

configure_logging()
logger = logging.getLogger(__name__)


def create_app(db: DatabaseManager | None = None, auto_seed: bool | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    target_db = db or default_db
    should_seed = settings.auto_seed if auto_seed is None else auto_seed

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        target_db.init_db()
        if should_seed:
            seed_sample_data_if_empty(target_db)
        yield

    application = FastAPI(
        title="VoiceBench API",
        description=(
            "Production-style Voice AI Evaluation, Trace Reconstruction, "
            "Audio Signal Diagnostics, and Regression Benchmarking API."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.db = target_db

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
