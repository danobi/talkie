"""CUDA-graph-accelerated single-token decoding.

Autoregressive decode launches hundreds of tiny kernels per step (~7 per layer
times 40 layers).  On an H200 the host can't issue them quickly enough, so the
GPU sits idle the majority of the time waiting on Python / ATen dispatch — a
profiled decode showed the GPU ~70% idle, with 96% of that idle time being
queue starvation (the next kernel's launch wasn't even submitted until the
previous one had already finished).

Capturing one decode step into a CUDA graph collapses the entire per-step
kernel chain into a single ``cudaGraphLaunch``, removing the dispatch
bottleneck.  Capture requires every tensor shape *and address* to be constant
across replays, so this driver uses the model's static-shape
:meth:`TalkieModel.forward_decode` path: ``pos`` is a GPU tensor, K/V are
written with ``index_copy_``, and attention runs over the full preallocated
cache behind an additive mask that is rebuilt from ``pos`` on every replay.

A graph is captured per generation call (its shapes depend on the batch size
and the prompt-plus-budget cache length), after a few warmup steps so cuBLAS
workspaces are initialised before capture.
"""

from __future__ import annotations

import torch

from talkie.model import TalkieModel
from talkie.sampling import sample_from_logits


class CudaGraphDecoder:
    """Capture and replay a single static-shape decode step as a CUDA graph.

    Parameters
    ----------
    model:
        The loaded :class:`TalkieModel`.
    kv_cache:
        The per-layer KV cache already populated by prefill.  Decode writes new
        K/V into it in place, so it must be the same dict prefill wrote to.
    batch_size:
        Number of sequences decoded in parallel.
    start_pos:
        Absolute position of the *first* token fed to :meth:`step` (i.e. the
        prompt length — the position the prefill-sampled token occupies).
    temps, top_p, top_k:
        Sampling parameters, fixed for the whole generation.  ``temps`` must be
        a tensor; ``top_p`` / ``top_k`` are tensors or ``None``.
    """

    def __init__(
        self,
        model: TalkieModel,
        kv_cache: dict[str, torch.Tensor],
        batch_size: int,
        start_pos: int,
        temps: torch.Tensor,
        top_p: torch.Tensor | None,
        top_k: torch.Tensor | None,
    ):
        self.model = model
        self.kv_cache = kv_cache
        self.batch_size = batch_size
        self.start_pos = start_pos
        self.temps = temps
        self.top_p = top_p
        self.top_k = top_k

        device = model.embed.weight.device
        dtype = model.embed.weight.dtype
        # Attention runs over the full preallocated cache every step.
        self.max_seq_len = kv_cache["blocks.0.k"].shape[1]

        # Persistent (fixed-address) buffers the graph reads from / writes to.
        self.input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.next_tok = torch.zeros(batch_size, dtype=torch.long, device=device)

        # Helpers for rebuilding the additive attention mask from ``pos``.
        self._arange = torch.arange(self.max_seq_len, device=device)
        self._mask_keep = torch.zeros(self.max_seq_len, dtype=dtype, device=device)
        self._mask_hide = torch.full(
            (self.max_seq_len,), float("-inf"), dtype=dtype, device=device
        )

        self._graph: torch.cuda.CUDAGraph | None = None

    def _run(self) -> None:
        """One decode step into the persistent buffers (the captured body)."""
        # Hide every cache position strictly after the current one.
        mask = torch.where(self._arange <= self.pos, self._mask_keep, self._mask_hide)
        attn_mask = mask.view(1, 1, 1, self.max_seq_len)
        logits = self.model.forward_decode(
            self.input_ids, self.pos, self.kv_cache, attn_mask
        )
        sampled = sample_from_logits(
            logits, temperature=self.temps, top_p=self.top_p, top_k=self.top_k
        )
        self.next_tok.copy_(sampled)

    def capture(self, init_token: torch.Tensor, warmup_steps: int = 3) -> None:
        """Warm up and capture the decode step.

        *init_token* (``[B]``) is the token the first :meth:`step` will process;
        it is used to drive the warmup/capture pass.  Capture mutates the cache
        at ``start_pos`` (with that token's K/V, which is exactly what the first
        real step needs) and is idempotent, so the buffers are reset afterwards.
        """
        self.input_ids.copy_(init_token.view(self.batch_size, 1))
        self.pos.fill_(self.start_pos)

        # Warm up on a side stream so allocator / cuBLAS init isn't captured.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_steps):
                self.pos.fill_(self.start_pos)
                self._run()
        torch.cuda.current_stream().wait_stream(s)

        self.pos.fill_(self.start_pos)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run()

        # Reset so the first real ``step`` reproduces the captured computation.
        self.input_ids.copy_(init_token.view(self.batch_size, 1))
        self.pos.fill_(self.start_pos)

    def step(self, token: torch.Tensor) -> torch.Tensor:
        """Process *token* (``[B]``) at the current position; return next token.

        The returned tensor is the internal ``next_tok`` buffer and is
        overwritten by the next :meth:`step`; copy it if you need to retain it.
        """
        self.input_ids.copy_(token.view(self.batch_size, 1))
        self._graph.replay()
        self.pos.add_(1)
        return self.next_tok
