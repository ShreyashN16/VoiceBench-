"""Trace ingestion service for JSON and JSONL payloads with deduplication."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from backend.database.db import DatabaseManager
from backend.models.schemas import ConversationTrace, TraceUploadResponse

logger = logging.getLogger(__name__)


def parse_trace_payload(raw_text: str) -> tuple[list[ConversationTrace], list[dict[str, Any]]]:
    """Parse raw JSON (single object or array) or JSONL text into validated ConversationTraces."""
    stripped = raw_text.strip()
    if not stripped:
        return [], [{"index": 0, "error": "Empty payload; expected JSON or JSONL traces."}]

    valid_traces: list[ConversationTrace] = []
    errors: list[dict[str, Any]] = []

    # Try standard JSON first (single object or list of objects)
    try:
        parsed = json.loads(stripped)
        items = parsed if isinstance(parsed, list) else [parsed]
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append({"index": idx, "error": "Each trace item must be a JSON object."})
                continue
            try:
                valid_traces.append(ConversationTrace.model_validate(item))
            except ValidationError as exc:
                errors.append(
                    {
                        "index": idx,
                        "call_id": item.get("call_id"),
                        "error": exc.errors(include_url=False),
                    }
                )
        return valid_traces, errors
    except json.JSONDecodeError:
        pass

    # Fallback to JSONL line-by-line
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        line_str = line.strip()
        if not line_str:
            continue
        try:
            obj = json.loads(line_str)
        except json.JSONDecodeError as exc:
            errors.append({"line": line_no, "error": f"Malformed JSON: {exc.msg}"})
            continue
        if not isinstance(obj, dict):
            errors.append({"line": line_no, "error": "JSONL line must decode to a JSON object."})
            continue
        try:
            valid_traces.append(ConversationTrace.model_validate(obj))
        except ValidationError as exc:
            errors.append(
                {
                    "line": line_no,
                    "call_id": obj.get("call_id"),
                    "error": exc.errors(include_url=False),
                }
            )

    return valid_traces, errors


def ingest_traces_from_text(raw_text: str, db: DatabaseManager) -> TraceUploadResponse:
    """Parse, validate, deduplicate, and store traces into SQLite."""
    valid_traces, errors = parse_trace_payload(raw_text)
    ingested_ids: list[str] = []
    skipped_dup = 0
    seen_in_batch: set[str] = set()

    for trace in valid_traces:
        if trace.call_id in seen_in_batch:
            skipped_dup += 1
            continue
        seen_in_batch.add(trace.call_id)

        inserted = db.insert_trace_if_new(trace)
        if inserted:
            ingested_ids.append(trace.call_id)
        else:
            skipped_dup += 1

    logger.info(
        "Ingested=%d skipped_duplicates=%d rejected=%d",
        len(ingested_ids),
        skipped_dup,
        len(errors),
    )
    return TraceUploadResponse(
        ingested_count=len(ingested_ids),
        skipped_duplicate_count=skipped_dup,
        rejected_count=len(errors),
        ingested_call_ids=ingested_ids,
        errors=errors,
    )
