"""Rollout: sample groups of completions for GRPO.

Given a batch of ``P`` prompts, sample ``G`` completions per prompt (the GRPO
"group"), producing ``P * G`` rollouts. Everything here runs under ``no_grad``
-- it is pure sampling. The trainable log-probs are recomputed later with
``model.logits_all`` so they carry an autograd graph (see module.py).

Each prompt's group is generated on its own so all rows share one prompt length
and need no padding *during* generation (the model has no attention-mask
support). The finished ``P * G`` sequences are right-padded into one rectangular
batch at the end; right-padding is safe because causal attention never lets a
real token attend to trailing pad positions, and the loss masks them out.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken
import torch

from talkie.model import TalkieModel
from talkie.sampling import scalar_top_p_tensor

PAD_TOKEN_ID = 0  # masked everywhere; value is irrelevant to the loss


@dataclass
class Rollout:
    """One batch of sampled rollouts, aligned row-for-row.

    Attributes
    ----------
    input_ids:
        ``[N, T]`` prompt + completion token ids, right-padded (N = P * G).
    completion_mask:
        ``[N, T]`` 1 on generated (completion) token positions, 0 on prompt and
        padding. Marks the *target* positions the loss should score.
    texts:
        Decoded completion strings (stop token stripped), for reward + logging.
    golds:
        Gold answer per row (each prompt's gold repeated G times).
    group_ids:
        ``[N]`` index of the prompt each row came from, for group-relative
        advantage.
    """

    input_ids: torch.Tensor
    completion_mask: torch.Tensor
    texts: list[str]
    golds: list[str]
    group_ids: torch.Tensor


@torch.no_grad()
def _generate_group(
    model: TalkieModel,
    prompt_ids: list[int],
    group_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    stop_ids: set[int],
) -> list[list[int]]:
    """Sample ``group_size`` completions for one prompt; return token-id lists.

    Each returned list is the generated continuation only (no prompt), including
    the stop token if one was emitted.
    """
    device = model.embed.weight.device
    G = group_size
    prompt_len = len(prompt_ids)

    prompt_tensor = (
        torch.tensor(prompt_ids, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(G, -1)
        .contiguous()
    )
    top_p_t = scalar_top_p_tensor(top_p, device)

    completions: list[list[int]] = [[] for _ in range(G)]
    finished = [False] * G

    def record(next_tokens: torch.Tensor) -> None:
        for i in range(G):
            if finished[i]:
                continue
            tok = int(next_tokens[i])
            completions[i].append(tok)
            if tok in stop_ids:
                finished[i] = True

    kv_cache = model.new_kv_cache(batch_size=G, max_seq_len=prompt_len + max_new_tokens)
    # Prefill on the full prompt, then decode one token at a time.
    print(f"    [gen] prefill (G={G}, prompt_len={prompt_len})", flush=True)
    next_tokens = model.sample_batch(
        prompt_tensor, t=temperature, top_p=top_p_t, start_pos=0, kv_cache=kv_cache
    )
    record(next_tokens)

    pos = prompt_len
    for step in range(1, max_new_tokens):
        if all(finished):
            break
        next_tokens = model.sample_batch(
            next_tokens.view(G, 1),
            t=temperature,
            top_p=top_p_t,
            start_pos=pos,
            kv_cache=kv_cache,
        )
        record(next_tokens)
        pos += 1
        if step % 100 == 0:
            print(f"    [gen] decoded {step}/{max_new_tokens} tokens, "
                  f"{sum(finished)}/{G} finished", flush=True)

    print(f"    [gen] done at {pos - prompt_len} tokens, "
          f"{sum(finished)}/{G} finished", flush=True)
    return completions


@torch.no_grad()
def rollout(
    model: TalkieModel,
    tokenizer: tiktoken.Encoding,
    prompts: list[str],
    golds: list[str],
    *,
    group_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    stop_ids: set[int],
) -> Rollout:
    """Sample ``group_size`` completions per prompt and assemble a batch."""
    seqs: list[list[int]] = []       # full prompt+completion ids per row
    prompt_lens: list[int] = []
    texts: list[str] = []
    row_golds: list[str] = []
    group_ids: list[int] = []

    n_prompts = len(prompts)
    for p_idx, (prompt, gold) in enumerate(zip(prompts, golds)):
        print(f"  [rollout] prompt {p_idx + 1}/{n_prompts}", flush=True)
        prompt_ids = tokenizer.encode(prompt, allowed_special="all")
        completions = _generate_group(
            model, prompt_ids, group_size, temperature, top_p, max_new_tokens, stop_ids
        )
        for comp in completions:
            seqs.append(prompt_ids + comp)
            prompt_lens.append(len(prompt_ids))
            # Strip a trailing stop token before decoding for reward/logging.
            text_ids = comp[:-1] if comp and comp[-1] in stop_ids else comp
            texts.append(tokenizer.decode(text_ids))
            row_golds.append(gold)
            group_ids.append(p_idx)

    # Right-pad all rows to one rectangular batch.
    device = model.embed.weight.device
    max_len = max(len(s) for s in seqs)
    n = len(seqs)
    input_ids = torch.full((n, max_len), PAD_TOKEN_ID, dtype=torch.long, device=device)
    completion_mask = torch.zeros((n, max_len), dtype=torch.long, device=device)
    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        completion_mask[i, p_len : len(seq)] = 1

    return Rollout(
        input_ids=input_ids,
        completion_mask=completion_mask,
        texts=texts,
        golds=row_golds,
        group_ids=torch.tensor(group_ids, dtype=torch.long, device=device),
    )
