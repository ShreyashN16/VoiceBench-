"""Deterministic task completion evaluator (no LLM score fabrication)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.models.schemas import ConversationTrace, EventType, ReconstructedTimeline


@dataclass(frozen=True)
class TaskCompletionResult:
    completed: bool | None
    score: float | None
    reason: str


def evaluate_task_completion(
    trace: ConversationTrace,
    timeline: ReconstructedTimeline,
    expected_outcome_override: str | None = None,
    expected_state_override: str | None = None,
) -> TaskCompletionResult:
    """Deterministically evaluate whether a call achieved its expected outcome/state."""
    expected_outcome = expected_outcome_override or trace.expected_outcome
    expected_state = expected_state_override or trace.expected_state

    # Collect observable outcome & state from events
    observed_outcomes: list[str] = []
    observed_states: list[str] = []
    has_call_ended_ok = False
    has_fatal_error = False

    for ev in timeline.ordered_events:
        if ev.event_type == EventType.ERROR or ev.status.lower() in {"error", "timeout"}:
            has_fatal_error = True
        if ev.event_type == EventType.CALL_ENDED and ev.status.lower() in {"ok", "success"}:
            has_call_ended_ok = True
        meta: dict[str, Any] = ev.metadata or {}
        if "task_outcome" in meta and meta["task_outcome"] is not None:
            observed_outcomes.append(str(meta["task_outcome"]).strip().lower())
        if "conversation_state" in meta and meta["conversation_state"] is not None:
            observed_states.append(str(meta["conversation_state"]).strip().lower())

    if expected_outcome is None and expected_state is None:
        # Without ground truth, we only report None unless there is no ground truth to score against
        return TaskCompletionResult(
            completed=None,
            score=None,
            reason="No expected_outcome or expected_state provided; task completion not scored.",
        )

    checks: list[bool] = []
    reasons: list[str] = []

    if expected_outcome is not None:
        exp_out = expected_outcome.strip().lower()
        if observed_outcomes:
            matched = exp_out in observed_outcomes
            checks.append(matched)
            reasons.append(
                f"expected_outcome='{exp_out}' {'matched' if matched else 'did not match'} observed={observed_outcomes[-1]}"
            )
        else:
            checks.append(False)
            reasons.append(f"expected_outcome='{exp_out}' missing from trace event metadata")

    if expected_state is not None:
        exp_st = expected_state.strip().lower()
        if observed_states:
            matched_st = exp_st in observed_states
            checks.append(matched_st)
            reasons.append(
                f"expected_state='{exp_st}' {'matched' if matched_st else 'did not match'} observed={observed_states[-1]}"
            )
        else:
            checks.append(False)
            reasons.append(f"expected_state='{exp_st}' missing from trace event metadata")

    if has_fatal_error and not has_call_ended_ok:
        checks.append(False)
        reasons.append("fatal error or timeout occurred without clean call_ended")

    passed = all(checks) if checks else False
    score = round(sum(1 for c in checks if c) / len(checks), 4) if checks else 0.0
    return TaskCompletionResult(
        completed=passed,
        score=score,
        reason="; ".join(reasons),
    )
