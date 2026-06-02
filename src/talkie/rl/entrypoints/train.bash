#!/bin/bash
#SBATCH --job-name=train
#SBATCH --time=7-00:00:00
#SBATCH --gpus=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=./slurm_out/slurm-%A_%a.out

# IMPORTANT TODO: 
# Check whether the entire node needs to be requested with FSDP FULL_SHARD

# To use these scripts, better to paste them into a day's experiment's dir under a ./scripts subdir 

mkdir -p "../lightning_logs"

source /data2/scratch/jxliu2/talkie/.venv/bin/activate

MODEL_NAME="talkie-1930-13b-base"
# Make sure the checkpoint of the model is already downloaded; for example, by running the "Generate text" example from the README:
# uv run talkie generate "Once upon a time" --model talkie-1930-13b-base -t 0.8

uv run python -m talkie.rl.train \
    seed=0 \
    output_dir="../lightning_logs" \
    model.name="${MODEL_NAME}" \
    model.checkpoint_path=null \
    model.vocab_path=null \
    data.train_parquet=data/gsm8k/main/train-00000-of-00001.parquet \
    data.prompt_batch_size=4 \
    data.shuffle=true \
    data.num_workers=2 \
    grpo.group_size=8 \
    grpo.temperature=1.0 \
    grpo.top_p=1.0 \
    grpo.max_new_tokens=1024 \
    grpo.lr=1e-6 \
    grpo.kl_beta=0.0 \
    grpo.format_bonus=0.1 \
    grpo.adv_eps=1e-4 \
    trainer.accelerator=gpu \
    trainer.devices=2 \
    trainer.strategy=fsdp \
    trainer.precision=bf16-mixed \
    trainer.max_steps=500 \
    trainer.accumulate_grad_batches=1 \
    trainer.log_every_n_steps=1 \
    trainer.gradient_clip_val=1.0 \
    trainer.enable_checkpointing=false \
    hydra.run.dir="../hydra"