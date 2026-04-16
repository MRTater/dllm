#!/bin/bash
#SBATCH -A cis260045-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=0:30:00
#SBATCH -J grpo_smoke
#SBATCH -o /anvil/projects/x-cis260045/iCoder/dllm/log/grpo_smoke_%j.out
#SBATCH -e /anvil/projects/x-cis260045/iCoder/dllm/log/grpo_smoke_%j.err
#SBATCH --exclude=h012

# ===========================================================================
# GRPO smoke test — minimal end-to-end run to verify the RL pipeline.
#
# Verifies:
#   1. Model + ref_model load, embeddings resize correctly
#   2. Tokenizer mask_token is set
#   3. DreamSampler generates rollouts without OOM
#   4. combined_reward subprocess execution works
#   5. MDLM noising + log-prob computation produces finite values
#   6. Microbatched forward/backward updates weights
#   7. Checkpoint save/load round-trip
#
# Shrinks all the expensive knobs so the full loop runs in ~10 minutes on 1 GPU.
# Use this BEFORE submitting a real run to catch integration issues cheaply.
# ===========================================================================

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
MODEL=${MODEL:-.ckpts/dream_7b_icoder_20260408_152322/checkpoint-final}
TOKENIZER=${TOKENIZER:-tokenizers/icoder_dream}
DATASET=${DATASET:-humaneval}   # small dataset for quick iteration
RUN_TS=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR=${OUTPUT_DIR:-.ckpts/grpo_smoke_${RUN_TS}}

echo "===== Smoke Test Config ====="
echo "MODEL=${MODEL}"
echo "TOKENIZER=${TOKENIZER}"
echo "DATASET=${DATASET}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "============================="

nvidia-smi

# ===== Launch — 2 GPUs with FSDP2 (same sharding as prod) =====
# We need FSDP2 even for the smoke test because the 7B model + ref_model +
# AdamW state cannot fit on a single H100 (~98 GB without sharding). Two GPUs
# with FSDP2 brings it down to ~56 GB per GPU, which fits with headroom.
#
# Tiny values across the board for fast iteration:
#   - max_steps 2            : just prove the loop runs
#   - num_generations 4      : smallest non-trivial GRPO group
#   - rollout_microbatch 2   : tiny sampler batches
#   - forward_microbatch 2   : tiny forward batches
#   - steps 64               : fast diffusion sampling (vs 512 in prod)
#   - max_new_tokens 256     : short completions
#   - save_steps 2           : confirm checkpoint save works
#   - report_to none         : no wandb noise
accelerate launch \
  --config_file scripts/accelerate_configs/fsdp2.yaml \
  --num_processes 2 \
  rl/train_grpo.py \
    --model_name_or_path "${MODEL}" \
    --tokenizer_name_or_path "${TOKENIZER}" \
    --dataset_name "${DATASET}" \
    --output_dir "${OUTPUT_DIR}" \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --max_steps 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_generations 4 \
    --forward_microbatch_size 2 \
    --rollout_microbatch_size 2 \
    --gradient_checkpointing true \
    --max_new_tokens 256 \
    --steps 64 \
    --temperature 0.9 \
    --top_p 0.95 \
    --kl_coef 0.04 \
    --logging_steps 1 \
    --save_steps 2 \
    --report_to none \
    "$@"

echo ""
echo "===== Smoke Test Complete ====="
echo "Final checkpoint: ${OUTPUT_DIR}/checkpoint-final"
ls -lh "${OUTPUT_DIR}/checkpoint-final" || echo "No final checkpoint found"
echo "==============================="
