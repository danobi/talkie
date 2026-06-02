"""GSM8K prompt source for GRPO.

The DataLoader yields batches of *prompt strings* and *gold answers* — no
tensoring happens here. Tokenization and rollout live in ``rollout.py``.

The Talkie base model is a pre-1931 completion model with no chat template, so we elicit the answer format with a fixed instruction preamble and a dangling ``Solution.`` for the model to continue.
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


# Fixed instruction template wrapped around every GSM8K problem. The trailing
# ``Working.`` is a dangling cue for the completion model to continue.
_PROMPT_TEMPLATE = """A Question is posed here and answered in full. The full reasoning solution is set down under "Solution." and the answer is given at the very end after "Ans."

Question. {question}

Solution."""


def build_prompt(question: str) -> str:
    """Assemble a completion prompt ending in a dangling ``Working.``."""
    return _PROMPT_TEMPLATE.format(question=question.strip())


class GSM8KDataset(Dataset):
    """GSM8K questions paired with their gold answers.

    Each item is ``{"prompt": str, "gold": str}``.
    """

    def __init__(self, parquet_path: str | Path):
        table = pq.read_table(str(parquet_path), columns=["question", "answer"])

        self.questions = table.column("question").to_pylist()

        answers = table.column("answer").to_pylist()
        
        # self.golds here is str
        self.golds = [extract_gold_answer(a) for a in answers]

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {
            "prompt": build_prompt(self.questions[idx]),
            "gold": self.golds[idx],
        }


def collate_prompts(batch: list[dict[str, str]]) -> dict[str, list[str]]:
    """Collate dataset items into lists of strings (no tensors)."""
    return {
        "prompts": [item["prompt"] for item in batch],
        "golds": [item["gold"] for item in batch],
    }
