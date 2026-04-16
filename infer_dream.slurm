#!/bin/bash
#SBATCH -A cis260045-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1:00:00
#SBATCH -J infer_dream
#SBATCH -o log/infer_dream_%j.out
#SBATCH -e log/infer_dream_%j.err
#SBATCH --mail-type=ALL
#SBATCH --exclude=h012

set -euo pipefail
mkdir -p log
cd "$SLURM_SUBMIT_DIR"

# ===== Environment =====
source .venv/bin/activate
export PYTHONPATH=.
export HF_HOME=${HF_HOME:-/anvil/projects/x-cis260045/iCoder/.hf-cache}
export TRITON_HOME=${TRITON_HOME:-/anvil/projects/x-cis260045/iCoder}

nvidia-smi

# ===== Run =====
python -u examples/dream/sample.py \
    --model_name_or_path "${MODEL:-.ckpts/dream_7b_icoder_20260408_152322/checkpoint-final}" \
    --steps 256 \
    --max_new_tokens 512 \
    --temperature 0.2 \
    --top_p 0.95 \
    --alg entropy \
    --visualize false
