"""Hydra entrypoint: GRPO post-training for a Talkie model.

    uv run python -m talkie.rl.train
    uv run python -m talkie.rl.train grpo.group_size=8 grpo.lr=1e-6 trainer.devices=2

Loads the base checkpoint + tokenizer, builds a prompt DataLoader, wraps the
policy in :class:`GRPOModule`, and runs ``Trainer.fit``.
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import torch
from hydra import main as hydra_main
from hydra.utils import to_absolute_path
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import FSDPStrategy
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from talkie.download import get_model_files
from talkie.model import Block, load_checkpoint
from talkie.rl.dataset import GSM8KDataset, collate_prompts
from talkie.rl.module import GRPOModule
from talkie.tokenizer import build_tokenizer


def _load_policy(cfg: DictConfig) -> tuple:
    """Load the policy model + tokenizer + stop-token ids from config.

    The model is loaded on CPU; Lightning (FSDP) shards and moves it to the
    right device during ``fit`` setup, which also avoids every rank piling onto
    GPU 0.
    """
    if cfg.model.checkpoint_path and cfg.model.vocab_path:
        ckpt_path, vocab_path = cfg.model.checkpoint_path, cfg.model.vocab_path
    else:
        ckpt_path, vocab_path = get_model_files(cfg.model.name)

    tokenizer = build_tokenizer(vocab_path, style="base")
    model = load_checkpoint(str(ckpt_path), torch.device("cpu"))
    model.train()
    stop_ids = {tokenizer.encode_single_token("<|endoftext|>")}
    return model, tokenizer, stop_ids


def _build_strategy(strategy: str):
    """Resolve the trainer `strategy` config value.

    "fsdp" -> shard each transformer Block (ZeRO-2 / SHARD_GRAD_OP). Anything
    else is passed through to Trainer unchanged (e.g. "auto", "ddp").
    """
    if strategy == "fsdp":
        return FSDPStrategy(
            auto_wrap_policy={Block},
            activation_checkpointing_policy={Block},
            # ZeRO-2: shard gradients + optimizer state but keep params
            # replicated rather than re-gathering them on every forward.
            sharding_strategy="SHARD_GRAD_OP",
            state_dict_type="full",
        )
    return strategy


@hydra_main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(cfg.seed)

    model, tokenizer, stop_ids = _load_policy(cfg)

    dataset = GSM8KDataset(to_absolute_path(cfg.data.train_parquet))
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.data.prompt_batch_size,
        shuffle=cfg.data.shuffle,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_prompts,
    )

    module = GRPOModule(model, tokenizer, stop_ids, **cfg.grpo)

    logger = TensorBoardLogger(save_dir=cfg.output_dir, name="grpo")
    # This run's version_X dir; we drop the config and all checkpoints in here.
    log_dir = Path(logger.log_dir)

    ckpt = cfg.checkpoint
    callbacks = (
        [ModelCheckpoint(dirpath=log_dir, filename="last", save_top_k=1,
                         every_n_train_steps=ckpt.every_n_steps)]
        if ckpt.enable
        else []
    )

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    strategy = _build_strategy(trainer_kwargs.pop("strategy", "auto"))

    trainer = L.Trainer(
        logger=logger,
        strategy=strategy,
        callbacks=callbacks,
        enable_checkpointing=ckpt.enable,
        **trainer_kwargs,
    )

    # Persist the resolved Hydra config alongside the TensorBoard logs, in this
    # run's version_X dir. Only rank 0 writes.
    if trainer.is_global_zero:
        log_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, log_dir / "config.yaml")

    trainer.fit(module, dataloader)

    # # Final checkpoint, into the same version_X dir as the periodic ones.
    # trainer.save_checkpoint(log_dir / "last.ckpt")


if __name__ == "__main__":
    main()
