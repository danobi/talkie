"""Reward functions for GSM8K GRPO.

Pure string-in / float-out logic: parse the model's completion for a final
numeric answer and compare it to the gold answer. A small format bonus gives
gradient signal during the cold start, before the model is ever fully correct.
"""

from __future__ import annotations

import re

# Marker the model is prompted to emit before its final answer
_ANSWER_MARKER = "Ans."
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


def extract_answers(text: str) -> list[str]:
    """Extract every numeric answer the completion emits, in order.

    A completion model often keeps going and produces several ``Ans. <n>``
    markers (one per invented follow-up problem). We return the normalized
    number following each marker. If there is no marker at all, fall back to the
    last number anywhere in the text. Markers with no parsable number are
    skipped.
    """
    if _ANSWER_MARKER in text:
        answers: list[str] = []
        # ``split`` drops the text before the first marker; each remaining
        # segment runs from one marker up to the next.
        for segment in text.split(_ANSWER_MARKER)[1:]:
            match = _NUMBER_RE.search(segment)
            if match is not None:
                num = _normalize_number(match.group())
                if num is not None:
                    answers.append(num)
        return answers

    matches = _NUMBER_RE.findall(text)
    if matches:
        num = _normalize_number(matches[-1])
        if num is not None:
            return [num]
    return []


def has_answer_format(text: str) -> bool:
    """True if there is exactly one ``Ans.`` followed by a parsable number.

    Requiring a single marker penalizes the model for rambling on into further
    invented problems (which add more markers), while allowing any trailing text
    (e.g. units like "11 marbles.") after the number itself.
    """
    if text.count(_ANSWER_MARKER) != 1:
        return False
    tail = text.rsplit(_ANSWER_MARKER, 1)[1]
    match = _NUMBER_RE.search(tail)
    return match is not None and _normalize_number(match.group()) is not None


def compute_reward(completion: str, gold: str, format_bonus: float = 0.0) -> float:
    """Reward one completion: 1.0 if any answer is correct, plus optional format bonus."""
    gold_norm = _normalize_number(gold)
    if gold_norm is not None and gold_norm in extract_answers(completion):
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
