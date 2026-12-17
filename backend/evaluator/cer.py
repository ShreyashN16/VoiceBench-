"""Deterministic Character Error Rate (CER) calculation."""

from __future__ import annotations

from backend.evaluator.wer import normalize_text


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str | None, hypothesis: str | None) -> float | None:
    """Compute deterministic Character Error Rate, or None if unavailable."""
    if reference is None or hypothesis is None:
        return None
    ref_norm = normalize_text(reference).replace(" ", "")
    hyp_norm = normalize_text(hypothesis).replace(" ", "")
    if not ref_norm:
        return None
    dist = _levenshtein_distance(ref_norm, hyp_norm)
    return round(dist / len(ref_norm), 4)
