#!/usr/bin/env bash
# Full SFT of Qwen3-0.6B BD3LM on iCoder data with the iCoder tokenizer.
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH=".:${PYTHONPATH:-}"

NPROC=${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[[ "$NPROC" -lt 1 ]] && NPROC=1

MODEL=${MODEL:-dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1}
TOKENIZER=${TOKENIZER:-tokenizers/icoder}
DATA=${DATA:-/anvil/projects/x-cis260045/iCoder/data/transformed_202604/epicoder}
OUTPUT_DIR=${OUTPUT_DIR:-.ckpts/qwen3_0p6b_bd3lm_icoder}

accelerate launch \
    --config_file scripts/accelerate_configs/zero2.yaml \
    --num_processes "$NPROC" \
    examples/a2d/bd3lm/sft.py \
    --model_name_or_path "$MODEL" \
    --tokenizer_name_or_path "$TOKENIZER" \
    --dataset_args "$DATA" \
    --max_length 2048 \
    --block_size 32 \
    --num_train_epochs 3 \
    --learning_rate 1e-5 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --output_dir "$OUTPUT_DIR" \
    --logging_steps 10 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --eval_strategy no \
    --bf16 true \
    "$@"
