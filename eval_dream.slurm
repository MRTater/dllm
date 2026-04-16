#!/bin/bash
#SBATCH -A cis260045-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH -J eval_dream_humaneval
#SBATCH -o log/eval_dream_humaneval_%j.out
#SBATCH -e log/eval_dream_humaneval_%j.err
#SBATCH --mail-type=ALL
#SBATCH --exclude=h012

set -euo pipefail
mkdir -p log
cd "$SLURM_SUBMIT_DIR"

# ===== Environment =====
source .venv/bin/activate
export PYTHONPATH=.
export HF_HOME=${HF_HOME:-/anvil/projects/x-cis260045/iCoder/.hf-cache}
export UV_CACHE_DIR=/anvil/projects/x-cis260045/iCoder/.uv-cache
export TRITON_HOME=${TRITON_HOME:-/anvil/projects/x-cis260045/iCoder}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Required for code execution tasks (HumanEval, MBPP)
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=True

# ===== Defaults =====
MODEL=${MODEL:-.ckpts/dream_7b_icoder_20260408_152322/checkpoint-final}
TOKENIZER=${TOKENIZER:-tokenizers/icoder_dream}
NUM_GPU=$(echo "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi -L | wc -l)}" | tr ',' '\n' | wc -l)
RUN_TS=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR=${OUTPUT_DIR:-eval_results/dream_humaneval_${RUN_TS}}

mkdir -p "${OUTPUT_DIR}"

nvidia-smi

echo "===== Evaluation Config ====="
echo "MODEL=${MODEL}"
echo "TOKENIZER=${TOKENIZER}"
echo "NUM_GPU=${NUM_GPU}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "============================="

# ===== HumanEval Evaluation =====
accelerate launch --num_processes "${NUM_GPU}" dllm/pipelines/dream/eval.py \
    --tasks humaneval_instruct_icoder_dream \
    --model dream \
    --apply_chat_template \
    --num_fewshot 0 \
    --model_args "pretrained=${MODEL},tokenizer=${TOKENIZER},max_new_tokens=2048,steps=768,temperature=0.1,top_p=0.9,alg=entropy,dtype=bfloat16,add_bos_token=False" \
    --output_path "${OUTPUT_DIR}" \
    --log_samples \
    --confirm_run_unsafe_code
