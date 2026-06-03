"""Misc helpers for RL training."""

from __future__ import annotations

import random

import torch

from talkie.rl.rollout import Rollout


def print_rollout_samples(
    batch: dict[str, list[str]],
    out: Rollout,
    rewards: torch.Tensor,
    answer_rewards: torch.Tensor,
    format_rewards: torch.Tensor,
    advantages: torch.Tensor,
    *,
    step: int,
    global_rank: int,
    step_time: float,
    rollout_time: float,
    n_samples: int = 3,
) -> None:
    """Print ``n_samples`` distinct prompts + a completion each, with values.

    Writes to stdout (-> slurm out) for inspection. Rank-0 only, to avoid
    duplicated output across distributed workers.
    """
    if global_rank != 0:
        return

    # Group rollout rows by their source prompt, then pick distinct prompts.
    rows_by_prompt: dict[int, list[int]] = {}
    for row, g in enumerate(out.group_ids.tolist()):
        rows_by_prompt.setdefault(g, []).append(row)
    chosen = random.sample(list(rows_by_prompt), min(n_samples, len(rows_by_prompt)))

    bar = "=" * 70
    print(
        f"\n{bar}\nstep {step} | avg_reward={rewards.mean().item():.3f} "
        f"| step_time={step_time:.2f}s rollout_time={rollout_time:.2f}s "
        f"| {len(chosen)} sampled rollouts\n{bar}",
        flush=True,
    )
    for g in chosen:
        row = random.choice(rows_by_prompt[g])
        print(
            f"\n[prompt {g}] gold={out.golds[row]} | reward={rewards[row].item():.2f} "
            f"(answer={answer_rewards[row].item():.2f} format={format_rewards[row].item():.2f}) "
            f"advantage={advantages[row].item():+.3f}",
            flush=True,
        )
        print(f"--- prompt ---\n{batch['prompts'][g]}", flush=True)
        print(f"--- completion ---\n{out.texts[row]}", flush=True)
    print(bar, flush=True)
