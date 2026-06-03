"""Reward functions for GSM8K GRPO.

Pure string-in / float-out logic: parse the model's completion for a final
numeric answer and compare it to the gold answer. A small format bonus gives
gradient signal during the cold start, before the model is ever fully correct.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Marker the model is prompted to emit before its final answer
_ANSWER_MARKER = "Ans."
# A signed number, optionally with thousands commas and a decimal part.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# The answer marker, accepting both the prompted "Ans." and the longer
# "Answer." the model often emits instead. Used only for the *format* reward.
_MARKER = r"(?:Answer|Ans)\."
# Marker followed (after optional spaces/tabs) by some non-whitespace text,
# anywhere in the completion (e.g. inline "... Ans. 12¢").
_MARKER_INLINE_RE = re.compile(_MARKER + r"[ \t]*\S")
# Same, but anchored to the start of a line -- the marker begins its own line.
_MARKER_LINE_RE = re.compile(r"(?m)^[ \t]*" + _MARKER + r"[ \t]*\S")

# Graded format-quality tiers (fraction of ``format_bonus`` awarded). Escalating:
# a marker with text after it is worth a little; on its own line a bit more; as
# the final line of the response the most.
_FMT_INLINE = 0.4   # "Ans."/"Answer." + text, anywhere
_FMT_OWN_LINE = 0.7  # marker begins its own line
_FMT_LAST_LINE = 1.0  # that line is the last non-empty line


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


def all_numbers(text: str) -> list[str]:
    """Every normalized number appearing anywhere in the completion, in order.

    Unlike :func:`extract_answers`, this ignores the answer marker entirely and
    just collects every parsable number in the text. Used to credit a
    completion whenever the gold answer shows up *anywhere* in the response.
    """
    numbers: list[str] = []
    for match in _NUMBER_RE.findall(text):
        num = _normalize_number(match)
        if num is not None:
            numbers.append(num)
    return numbers


def format_score(text: str) -> float:
    """Graded format quality in ``[0, 1]`` for the answer marker.

    Escalating tiers (best match wins), to shape the model toward emitting its
    answer after a clean ``Ans.``/``Answer.`` marker:

    * ``0.0`` -- no marker followed by text.
    * ``_FMT_INLINE`` -- a marker appears with text after it (inline is fine).
    * ``_FMT_OWN_LINE`` -- a marker *begins its own line*, with text after it.
    * ``_FMT_LAST_LINE`` -- that marker line is the last non-empty line.

    The tiers are nested (last-line implies own-line implies inline), so we
    return the highest one that applies.
    """
    if _last_line_is_marker(text):
        return _FMT_LAST_LINE
    if _MARKER_LINE_RE.search(text) is not None:
        return _FMT_OWN_LINE
    if _MARKER_INLINE_RE.search(text) is not None:
        return _FMT_INLINE
    return 0.0


def _last_line_is_marker(text: str) -> bool:
    """True if the last non-empty line begins with the marker + text."""
    for line in reversed(text.splitlines()):
        if line.strip():
            return _MARKER_LINE_RE.match(line) is not None
    return False


def reward_components(
    completion: str, gold: str, format_bonus: float = 0.0
) -> tuple[float, float]:
    """The ``(answer_reward, format_reward)`` components for one completion.

    ``answer_reward`` is 1.0 iff the gold answer appears anywhere in the
    completion (any number in the text matches the gold), else 0.0.
    ``format_reward`` is ``format_bonus`` scaled by the graded format quality
    (see :func:`format_score`): partial credit for a marker with text after it,
    more for one on its own line, full for one as the last line. These are
    reported separately; :func:`compute_rewards` folds them into the single
    scalar used for training.
    """
    gold_norm = _normalize_number(gold)
    correct = gold_norm is not None and gold_norm in all_numbers(completion)
    answer_reward = 1.0 if correct else 0.0
    format_reward = format_bonus * format_score(completion)
    return answer_reward, format_reward


@dataclass
class RewardBreakdown:
    """Per-completion reward lists over a rollout batch.

    ``total`` is what training optimizes; ``answer`` and ``format`` are the
    components, logged separately for diagnostics. Note ``total`` is *not* the
    sum: a correct completion scores 1.0 and the format bonus is not added.
    """

    total: list[float]
    answer: list[float]
    format: list[float]


def compute_rewards(
    completions: list[str], golds: list[str], format_bonus: float = 0.0
) -> RewardBreakdown:
    """Vectorized reward over a rollout batch, broken into components."""
    total: list[float] = []
    answer: list[float] = []
    fmt: list[float] = []
    for c, g in zip(completions, golds):
        a, f = reward_components(c, g, format_bonus=format_bonus)
        total.append(a if a > 0.0 else f)
        answer.append(a)
        fmt.append(f)
    return RewardBreakdown(total=total, answer=answer, format=fmt)
