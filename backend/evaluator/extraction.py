"""Deterministic structured field exact-match accuracy and required-field completeness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExtractionEvalResult:
    exact_match_accuracy: float | None
    required_completeness: float | None
    matched_fields: int
    total_expected_fields: int
    present_required_fields: int
    total_required_fields: int


def _normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return " ".join(val.strip().lower().split())
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        return [_normalize_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k).strip().lower(): _normalize_value(v) for k, v in val.items()}
    return val


def evaluate_structured_extraction(
    expected_fields: dict[str, Any] | None,
    actual_fields: dict[str, Any] | None,
    required_fields: list[str] | None = None,
) -> ExtractionEvalResult:
    """Evaluate exact-match accuracy and required-field completeness deterministically."""
    if not expected_fields and not required_fields:
        return ExtractionEvalResult(
            exact_match_accuracy=None,
            required_completeness=None,
            matched_fields=0,
            total_expected_fields=0,
            present_required_fields=0,
            total_required_fields=0,
        )

    actual_norm = {
        str(k).strip().lower(): v for k, v in (actual_fields or {}).items()
    }

    matched = 0
    total_expected = len(expected_fields or {})
    if expected_fields:
        for key, exp_val in expected_fields.items():
            norm_key = str(key).strip().lower()
            if norm_key in actual_norm:
                if _normalize_value(actual_norm[norm_key]) == _normalize_value(exp_val):
                    matched += 1
        accuracy = round(matched / total_expected, 4)
    else:
        accuracy = None

    req_list = required_fields if required_fields is not None else list((expected_fields or {}).keys())
    present_req = 0
    total_req = len(req_list)
    if total_req > 0:
        for req_key in req_list:
            norm_key = str(req_key).strip().lower()
            val = actual_norm.get(norm_key)
            if val is not None and str(val).strip() != "":
                present_req += 1
        completeness = round(present_req / total_req, 4)
    else:
        completeness = None

    return ExtractionEvalResult(
        exact_match_accuracy=accuracy,
        required_completeness=completeness,
        matched_fields=matched,
        total_expected_fields=total_expected,
        present_required_fields=present_req,
        total_required_fields=total_req,
    )
