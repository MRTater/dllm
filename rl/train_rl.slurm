#!/bin/bash
#SBATCH -A cis260045-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH -J dream_icoder_grpo
#SBATCH -o /anvil/projects/x-cis260045/iCoder/dllm/log/dream_icoder_grpo_%j.out
#SBATCH -e /anvil/projects/x-cis260045/iCoder/dllm/log/dream_icoder_grpo_%j.err
#SBATCH --mail-user=lawrence.luoyy@gmail.com,leonard.keilin@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --exclude=h012

set -euo pipefail

# Always run from the repo root. We cannot use $0 / realpath here because
# SLURM copies the script to /var/spool/slurm/<jobid>/slurm_script before
# executing, so $0 points into the spool directory, not the original file.
REPO_ROOT="/anvil/projects/x-cis260045/iCoder/dllm"
cd "$REPO_ROOT"
mkdir -p log

# ===== Environment =====
source .venv/bin/activate
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONPATH=.
export UV_CACHE_DIR=/anvil/projects/x-cis260045/iCoder/.uv-cache
export HF_HOME=${HF_HOME:-/anvil/projects/x-cis260045/iCoder/.hf-cache}
export TRITON_HOME=${TRITON_HOME:-/anvil/projects/x-cis260045/iCoder}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=True

# ===== Defaults =====
NUM_GPU=$(echo "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi -L | wc -l)}" | tr ',' '\n' | wc -l)
MODEL=${MODEL:-.ckpts/dream_7b_icoder_20260408_152322/checkpoint-final}
TOKENIZER=${TOKENIZER:-tokenizers/icoder_dream}
DATASET=${DATASET:-mbpp}
RUN_TS=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR=${OUTPUT_DIR:-.ckpts/dream_7b_icoder_grpo_${RUN_TS}}

# ===== W&B =====
export WANDB_API_KEY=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
export WANDB_ENTITY=icoder-dev
export WANDB_PROJECT=${WANDB_PROJECT:-dllm-grpo}
export WANDB_RUN_NAME=${WANDB_RUN_NAME:-dream_7b_grpo_${RUN_TS}}
export WANDB_DIR=${WANDB_DIR:-/anvil/projects/x-cis260045/iCoder/.wandb}
mkdir -p "$WANDB_DIR"

nvidia-smi

# ===== Launch — single-node DeepSpeed ZeRO-2 via accelerate config =====
# ZeRO-2 shards grads + optimizer state but NOT parameters — so each GPU keeps
# a full copy of the model weights. This avoids FSDP's per-forward all-gather
# overhead (which is expensive for our ~6000 sampler forwards per step) at the
# cost of ~9 GB extra params per GPU. We have the headroom thanks to 8-bit
# Adam, so ZeRO-2 should be faster than FSDP1 for this RL workload.
accelerate launch \
  --config_file scripts/accelerate_configs/fsdp.yaml \
  --num_processes "${NUM_GPU}" \
  rl/train_grpo.py \
    --optim adamw_8bit \
    --model_name_or_path "${MODEL}" \
    --tokenizer_name_or_path "${TOKENIZER}" \
    --dataset_name "${DATASET}" \
    --output_dir "${OUTPUT_DIR}" \
    --learning_rate 1e-6 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --num_generations 16 \
    --forward_microbatch_size 2 \
    --rollout_microbatch_size 4 \
    --gradient_checkpointing true \
    --max_new_tokens 1024 \
    --steps 512 \
    --temperature 0.6 \
    --top_p 0.95 \
    --use_kl false \
    --kl_coef 0.04 \
    --logging_steps 1 \
    --save_steps 30 \
    --report_to wandb \
    --run_name "${WANDB_RUN_NAME}" \
    "$@"

# --shard_ref_model true