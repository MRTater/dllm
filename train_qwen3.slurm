#!/bin/bash
#SBATCH -A cis260045-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH -J qwen3_bd3lm_icoder
#SBATCH -o log/qwen3_bd3lm_icoder_%j.out
#SBATCH -e log/qwen3_bd3lm_icoder_%j.err
#SBATCH --mail-user=lawrence.luoyy@gmail.com,leonard.keilin@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --exclude=h012

set -euo pipefail
mkdir -p log
cd "$SLURM_SUBMIT_DIR"

# ===== Cluster variables =====
NUM_NODES=${SLURM_NNODES}
GPUS_PER_NODE=$(echo "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi -L | wc -l)}" | tr ',' '\n' | wc -l)
WORLD_SIZE=$((NUM_NODES * GPUS_PER_NODE))
NODELIST=($(scontrol show hostnames "${SLURM_JOB_NODELIST}"))
MASTER_ADDR=${NODELIST[0]}
MASTER_PORT=$((20000 + SLURM_JOB_ID % 10000))

echo "===== System Variables ====="
{
  echo "NUM_NODES=$NUM_NODES"
  echo "GPUS_PER_NODE=$GPUS_PER_NODE"
  echo "WORLD_SIZE=$WORLD_SIZE"
  echo "MASTER_ADDR=$MASTER_ADDR"
  echo "MASTER_PORT=$MASTER_PORT"
} | column -t -s=
echo "Nodes allocated:"
for node in "${NODELIST[@]}"; do echo "  - $node"; done
echo "============================"

# ===== Environment =====
source .venv/bin/activate
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONPATH=.
export UV_CACHE_DIR=/anvil/projects/x-cis260045/iCoder/.uv-cache
export HF_HOME=${HF_HOME:-/anvil/projects/x-cis260045/iCoder/.hf-cache}
export TRITON_HOME=${TRITON_HOME:-/anvil/projects/x-cis260045/iCoder}

# ===== Default options =====
accelerate_config="zero2"
script_path="examples/a2d/bd3lm/sft.py"

MODEL=${MODEL:-dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1}
TOKENIZER=${TOKENIZER:-tokenizers/icoder}
DATA=${DATA:-/anvil/projects/x-cis260045/iCoder/data/transformed_202604}
RUN_TS=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR=${OUTPUT_DIR:-.ckpts/qwen3_0p6b_bd3lm_icoder_${RUN_TS}}

# ===== Parse arguments (mirror scripts/train.slurm.sh) =====
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --accelerate_config) accelerate_config="$2"; shift 2 ;;
    --script_path)       script_path="$2"; shift 2 ;;
    *) FORWARD_ARGS=("$@"); break ;;
  esac
done

echo "===== Script Variables ====="
echo "--accelerate_config ${accelerate_config}"
echo "--script_path ${script_path}"
echo "--forwarded script args: ${FORWARD_ARGS[*]}"
echo "============================"

export WANDB_API_KEY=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
export WANDB_ENTITY=icoder-dev
export WANDB_PROJECT=${WANDB_PROJECT:-qwen3-bd3lm-icoder}
export WANDB_RUN_NAME=${WANDB_RUN_NAME:-qwen3_0p6b_bd3lm_icoder_${RUN_TS}}
export WANDB_DIR=${WANDB_DIR:-/anvil/projects/x-cis260045/iCoder/.wandb}
mkdir -p "$WANDB_DIR"

nvidia-smi

# ===== Launch =====
srun --nodes="${NUM_NODES}" --ntasks="${NUM_NODES}" --nodelist="${SLURM_JOB_NODELIST}" \
  accelerate launch \
    --config_file "scripts/accelerate_configs/${accelerate_config}.yaml" \
    --num_machines "${NUM_NODES}" \
    --num_processes "${WORLD_SIZE}" \
    --main_process_ip "${MASTER_ADDR}" \
    --main_process_port "${MASTER_PORT}" \
    --machine_rank "${SLURM_PROCID}" \
    --rdzv_backend c10d \
    "${script_path}" \
    --model_name_or_path "${MODEL}" \
    --tokenizer_name_or_path "${TOKENIZER}" \
    --dataset_args "${DATA}" \
    --num_proc 24 \
    --max_length 2048 \
    --block_size 32 \
    --num_train_epochs 3 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    --weight_decay 0.1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --attn_implementation sdpa \
    --output_dir "${OUTPUT_DIR}" \
    --logging_steps 10 \
    --save_strategy steps \
    --save_steps 1000 \
    --save_total_limit 3 \
    --eval_strategy no \
    --report_to wandb \
    --run_name "${WANDB_RUN_NAME}" \
    --bf16 true \
    --wandb_sample_every_n_steps 200 \
    --wandb_num_samples 1 \
    "${FORWARD_ARGS[@]}"

    