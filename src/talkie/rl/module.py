"""GRPO LightningModule.

The whole GRPO step lives in :meth:`GRPOModule.training_step`:

    rollout (no grad)  ->  reward  ->  group-relative advantage
        ->  recompute per-token log-probs with grad (logits_all)
        ->  masked policy-gradient loss

This is the basic on-policy form: one optimizer update per rollout, so there is no PPO ratio/clipping (the ratio is identically 1) and ``kl_beta`` must be 0 (a reference model is not loaded). Lightning handles backward + the optimizer.
"""

from __future__ import annotations

import time

import lightning as L
import tiktoken
import torch

from talkie.model import TalkieModel
from talkie.rl.reward import compute_rewards
from talkie.rl.rollout import rollout
from talkie.rl.utils import print_rollout_samples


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

    def _sync(self) -> None:
        """Block until queued GPU work finishes, so timers measure real work."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def on_train_batch_start(self, batch, batch_idx: int) -> None:
        self._sync()
        self._step_start = time.perf_counter()

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        # Fires after backward + optimizer, so this is the full train-step time.
        self._sync()
        step_time = time.perf_counter() - self._step_start
        self.log("time_step", step_time, prog_bar=True)
        # Print sampled rollouts + timing here (step_time isn't known until now).
        print_rollout_samples(
            *self._sample_data,
            step=self.global_step,
            global_rank=self.global_rank,
            step_time=step_time,
            rollout_time=self._rollout_time,
        )

    def training_step(self, batch: dict[str, list[str]], batch_idx: int) -> torch.Tensor:
        # 1. Sample G completions per prompt; @torch.no_grad already on rollout()
        self._sync()
        rollout_start = time.perf_counter()
        print('Starting rollout')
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
        self._sync()
        self._rollout_time = time.perf_counter() - rollout_start
        self.log("time_rollout", self._rollout_time, prog_bar=True)

        # 2. Reward each completion, then 3. group-relative advantages.
        breakdown = compute_rewards(out.texts, out.golds, format_bonus=self.format_bonus)
        rewards = torch.tensor(breakdown.total, dtype=torch.float32, device=self.device)
        answer_rewards = torch.tensor(breakdown.answer, dtype=torch.float32, device=self.device)
        format_rewards = torch.tensor(breakdown.format, dtype=torch.float32, device=self.device)
        advantages = group_advantages(rewards, out.group_ids, self.adv_eps)

        # 4. Recompute per-token log-probs with grad, 5. mask to completion tokens.
        logits = self.model.logits_all(out.input_ids)
        token_logps = compute_token_logps(logits, out.input_ids)
        mask = out.completion_mask[:, 1:].to(token_logps.dtype)

        # 6. Masked policy-gradient loss: -E[A * log pi(a|s)] over completion tokens.
        loss = -(advantages[:, None] * token_logps * mask).sum() / mask.sum().clamp(min=1)

        # Metrics. accuracy = fraction of completions with a correct answer.
        accuracy = answer_rewards.mean()
        completion_len = out.completion_mask.sum(dim=1).float().mean()
        self.log("loss", loss, prog_bar=True)
        self.log("reward", rewards.mean(), prog_bar=True)
        self.log("reward_answer", answer_rewards.mean(), prog_bar=True)
        self.log("reward_format", format_rewards.mean(), prog_bar=True)
        self.log("accuracy", accuracy, prog_bar=True)
        self.log("completion_len", completion_len, prog_bar=True)

        # Stash for on_train_batch_end, which prints them alongside the full
        # step time (only known once backward + optimizer have run).
        self._sample_data = (batch, out, rewards, answer_rewards, format_rewards, advantages)
        return loss

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        """Clip gradients in an FSDP-aware way.

        Lightning's default norm clipping raises under ``FSDPPrecision`` because
        the global grad norm has to be reduced across shards. The FSDP root
        module exposes ``clip_grad_norm_`` which does exactly that, so we route
        through it instead.
        """
        if gradient_clip_val is None:
            return
        # self.trainer.model is the FSDP-wrapped root module; its clip_grad_norm_
        # reduces the norm across all shards before scaling. Non-FSDP strategies
        # don't expose this, so fall back to Lightning's default there.
        clip_grad_norm_ = getattr(self.trainer.model, "clip_grad_norm_", None)
        if clip_grad_norm_ is None:
            super().configure_gradient_clipping(
                optimizer, gradient_clip_val, gradient_clip_algorithm
            )
            return
        if gradient_clip_algorithm not in (None, "norm"):
            raise NotImplementedError(
                f"FSDP only supports norm-based gradient clipping (got "
                f"{gradient_clip_algorithm!r})."
            )
        clip_grad_norm_(gradient_clip_val)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr)
