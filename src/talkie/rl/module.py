"""GRPO LightningModule.

The whole GRPO step lives in :meth:`GRPOModule.training_step`:

    rollout (no grad)  ->  reward  ->  group-relative advantage
        ->  recompute per-token log-probs with grad (logits_all)
        ->  masked policy-gradient loss

This is the basic on-policy form: one optimizer update per rollout, so there is
no PPO ratio/clipping (the ratio is identically 1) and ``kl_beta`` must be 0
(a reference model is not loaded). Lightning handles backward + the optimizer.
"""

from __future__ import annotations

import lightning as L
import tiktoken
import torch

from talkie.model import TalkieModel
from talkie.rl.reward import compute_rewards
from talkie.rl.rollout import rollout


def compute_token_logps(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Per-token log-probs of the realized next token.

    ``logits`` is ``[N, T, V]`` (from :meth:`TalkieModel.logits_all`). Position
    ``t`` predicts token ``t+1``, so the result is ``[N, T-1]`` -- one shorter
    than the sequence, since the first token has no predictor.
    """
    logp = logits[:, :-1, :].log_softmax(dim=-1)
    return logp.gather(-1, input_ids[:, 1:, None]).squeeze(-1)


def group_advantages(
    rewards: torch.Tensor, group_ids: torch.Tensor, eps: float
) -> torch.Tensor:
    """Group-relative advantages: ``(r - mean_g) / (std_g + eps)`` per group.

    A group whose rewards are all equal yields zero advantage (no signal).
    """
    advantages = torch.zeros_like(rewards)
    for g in group_ids.unique():
        m = group_ids == g
        r = rewards[m]
        advantages[m] = (r - r.mean()) / (r.std() + eps)
    return advantages


class GRPOModule(L.LightningModule):
    """Minimal GRPO post-training for a Talkie policy model."""

    def __init__(
        self,
        model: TalkieModel,
        tokenizer: tiktoken.Encoding,
        stop_ids: set[int],
        *,
        group_size: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        lr: float,
        kl_beta: float,
        format_bonus: float,
        adv_eps: float,
    ):
        super().__init__()
        if kl_beta != 0.0:
            raise NotImplementedError(
                "kl_beta > 0 needs a frozen reference model, which the basic "
                "trainer does not load. Keep kl_beta=0."
            )
        self.model = model
        self.tokenizer = tokenizer
        self.stop_ids = stop_ids

        self.group_size = group_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.lr = lr
        self.format_bonus = format_bonus
        self.adv_eps = adv_eps

    def training_step(self, batch: dict[str, list[str]], batch_idx: int) -> torch.Tensor:
        # 1. Sample G completions per prompt (no grad).
        out = rollout(
            self.model,
            self.tokenizer,
            batch["prompts"],
            batch["golds"],
            group_size=self.group_size,
            temperature=self.temperature,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            stop_ids=self.stop_ids,
        )

        # 2. Reward each completion, then 3. group-relative advantages.
        reward_list = compute_rewards(out.texts, out.golds, format_bonus=self.format_bonus)
        rewards = torch.tensor(reward_list, dtype=torch.float32, device=self.device)
        advantages = group_advantages(rewards, out.group_ids, self.adv_eps)

        # 4. Recompute per-token log-probs with grad, 5. mask to completion tokens.
        logits = self.model.logits_all(out.input_ids)
        token_logps = compute_token_logps(logits, out.input_ids)
        mask = out.completion_mask[:, 1:].to(token_logps.dtype)

        # 6. Masked policy-gradient loss: -E[A * log pi(a|s)] over completion tokens.
        loss = -(advantages[:, None] * token_logps * mask).sum() / mask.sum().clamp(min=1)

        # Metrics. accuracy = fraction of completions that are exactly correct.
        accuracy = (rewards >= 1.0).float().mean()
        completion_len = out.completion_mask.sum(dim=1).float().mean()
        self.log("loss", loss, prog_bar=True)
        self.log("reward", rewards.mean(), prog_bar=True)
        self.log("accuracy", accuracy, prog_bar=True)
        self.log("completion_len", completion_len, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr)
