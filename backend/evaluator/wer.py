"""Deterministic Word Error Rate (WER) calculation with multilingual Unicode support."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class WERResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    hypothesis_words: int


_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize text for deterministic WER/CER comparison (Unicode NFC, lowercase, strip punctuation)."""
    normalized = unicodedata.normalize("NFC", text).lower().strip()
    normalized = _PUNCT_RE.sub(" ", normalized)
    return " ".join(normalized.split())


def compute_wer_details(reference: str | None, hypothesis: str | None) -> WERResult | None:
    """Compute Word Error Rate and edit breakdown. Returns None if reference or hypothesis is unavailable."""
    if reference is None or hypothesis is None:
        return None
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    if not ref_norm:
        return None

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    n = len(ref_words)
    m = len(hyp_words)

    # DP table storing (cost, subs, dels, ins)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                delete = dp[i - 1][j]
                insert = dp[i][j - 1]
                best = min(
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                    (insert[0] + 1, insert[1], insert[2], insert[3] + 1),
                    key=lambda x: x[0],
                )
                dp[i][j] = best

    cost, subs, dels, ins = dp[n][m]
    wer_value = round(cost / n, 4)
    return WERResult(
        wer=wer_value,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        reference_words=n,
        hypothesis_words=m,
    )


def compute_wer(reference: str | None, hypothesis: str | None) -> float | None:
    """Return deterministic WER as a float in [0, inf), or None if unavailable."""
    res = compute_wer_details(reference, hypothesis)
    return res.wer if res is not None else None
