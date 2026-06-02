"""GSM8K prompt source for GRPO.

The DataLoader yields batches of *prompt strings* and *gold answers* — no
tensoring happens here. Tokenization and rollout live in ``rollout.py``.

The Talkie base model is a pre-1931 completion model with no chat template, so
we elicit the answer format with a few in-context worked examples and a dangling
``Answer:`` for the model to continue.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
from torch.utils.data import Dataset

# Marker that precedes the final numeric answer in a GSM8K answer string.
_GSM8K_ANSWER_MARKER = "####"


def extract_gold_answer(answer: str) -> str:
    """Pull the gold numeric answer (the text after ``####``) from a GSM8K row.

    Commas and surrounding whitespace are stripped so "1,024" -> "1024".
    """
    if _GSM8K_ANSWER_MARKER not in answer:
        raise ValueError(f"No {_GSM8K_ANSWER_MARKER!r} marker in answer: {answer!r}")
    tail = answer.rsplit(_GSM8K_ANSWER_MARKER, 1)[1]
    return tail.strip().replace(",", "")


def build_prompt(question: str, few_shot_examples: list[tuple[str, str]]) -> str:
    """Assemble a few-shot completion prompt ending in a dangling ``Answer:``.

    ``few_shot_examples`` is a list of ``(question, answer)`` pairs, where each
    answer is the raw GSM8K answer string (reasoning + ``#### <n>``).
    """
    parts: list[str] = []
    for ex_q, ex_a in few_shot_examples:
        parts.append(f"Question: {ex_q.strip()}\nAnswer: {ex_a.strip()}")
    parts.append(f"Question: {question.strip()}\nAnswer:")
    return "\n\n".join(parts)


class GSM8KDataset(Dataset):
    """GSM8K questions paired with their gold answers and a few-shot prefix.

    Each item is ``{"prompt": str, "gold": str}``. The few-shot examples are a
    fixed prefix drawn from the head of the dataset (and excluded from the
    trainable pool so we never few-shot a question with itself).
    """

    def __init__(self, parquet_path: str | Path, num_few_shot: int = 2):
        table = pq.read_table(str(parquet_path), columns=["question", "answer"])
        questions = table.column("question").to_pylist()
        answers = table.column("answer").to_pylist()

        self.few_shot_examples: list[tuple[str, str]] = list(
            zip(questions[:num_few_shot], answers[:num_few_shot])
        )
        # Remaining rows are the trainable pool.
        self.questions = questions[num_few_shot:]
        self.golds = [extract_gold_answer(a) for a in answers[num_few_shot:]]

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {
            "prompt": build_prompt(self.questions[idx], self.few_shot_examples),
            "gold": self.golds[idx],
        }


def collate_prompts(batch: list[dict[str, str]]) -> dict[str, list[str]]:
    """Collate dataset items into lists of strings (no tensors)."""
    return {
        "prompts": [item["prompt"] for item in batch],
        "golds": [item["gold"] for item in batch],
    }
