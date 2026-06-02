"""Reward functions for GSM8K GRPO.

Pure string-in / float-out logic: parse the model's completion for a final
numeric answer and compare it to the gold answer. A small format bonus gives
gradient signal during the cold start, before the model is ever fully correct.
"""

from __future__ import annotations

import re

_ANSWER_MARKER = "####"
# A signed number, optionally with thousands commas and a decimal part.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _normalize_number(s: str) -> str | None:
    """Strip commas / trailing dot and canonicalize "12.0" -> "12"; None if bad."""
    s = s.strip().replace(",", "").rstrip(".")
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    # Integers print without a trailing ".0" so gold "72" matches model "72.0".
    return str(int(f)) if f == int(f) else str(f)


def extract_answer(text: str) -> str | None:
    """Extract the model's final numeric answer from a completion.

    Prefers the number after the last ``####`` marker; falls back to the last
    number anywhere in the text. Returns a normalized string, or None.
    """
    if _ANSWER_MARKER in text:
        tail = text.rsplit(_ANSWER_MARKER, 1)[1]
        match = _NUMBER_RE.search(tail)
        if match is not None:
            return _normalize_number(match.group())

    matches = _NUMBER_RE.findall(text)
    if matches:
        return _normalize_number(matches[-1])
    return None


def has_answer_format(text: str) -> bool:
    """True if the completion emits a parsable ``#### <n>``."""
    if _ANSWER_MARKER not in text:
        return False
    tail = text.rsplit(_ANSWER_MARKER, 1)[1]
    match = _NUMBER_RE.search(tail)
    return match is not None and _normalize_number(match.group()) is not None


def compute_reward(completion: str, gold: str, format_bonus: float = 0.0) -> float:
    """Reward one completion: 1.0 if correct, else 0.0, plus optional format bonus."""
    pred = extract_answer(completion)
    gold_norm = _normalize_number(gold)
    if pred is not None and gold_norm is not None and pred == gold_norm:
        return 1.0
    return format_bonus if has_answer_format(completion) else 0.0


def compute_rewards(
    completions: list[str], golds: list[str], format_bonus: float = 0.0
) -> list[float]:
    """Vectorized :func:`compute_reward` over a rollout batch."""
    return [
        compute_reward(c, g, format_bonus=format_bonus)
        for c, g in zip(completions, golds)
    ]
