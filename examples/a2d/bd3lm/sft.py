"""
Local users
------------
- 1 GPU:
    accelerate launch \
        --config_file scripts/accelerate_configs/ddp.yaml --num_processes 1 \
        examples/a2d/bd3lm/sft.py

- 8 GPUs (ZeRO-2):
    accelerate launch \
        --config_file scripts/accelerate_configs/zero2.yaml \
        examples/a2d/bd3lm/sft.py

Slurm users
# Note: run `mkdir .logs` before running sbatch; and adjust
#       `partition` and `quotatype` in `scripts/train.slurm.sh` for your cluster.
------------
- 1 Node, 8 GPUs (ZeRO-2):
    sbatch --gres=gpu:8 scripts/train.slurm.sh \
        --accelerate_config "zero2" \
        --script_path "examples/a2d/bd3lm/sft.py"

- 2 Nodes, 16 GPUs (ZeRO-2):
    sbatch --nodes=2 --gres=gpu:8 scripts/train.slurm.sh \
        --accelerate_config "zero2" \
        --script_path "examples/a2d/bd3lm/sft.py"
"""

import os
import random
from dataclasses import dataclass, field
from functools import partial

import accelerate
import transformers

import dllm


class WandbSampleLoggerCallback(transformers.TrainerCallback):
    """Periodically log a few decoded training examples to W&B as a Table."""

    def __init__(self, train_dataset, tokenizer, every_n_steps: int = 100, num_samples: int = 4):
        self.train_dataset = train_dataset
        self.tokenizer = tokenizer
        self.every_n_steps = every_n_steps
        self.num_samples = num_samples

    def on_step_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        if self.every_n_steps <= 0 or state.global_step % self.every_n_steps != 0:
            return
        try:
            import wandb
        except ImportError:
            return
        if wandb.run is None:
            return
        idxs = random.sample(range(len(self.train_dataset)), min(self.num_samples, len(self.train_dataset)))
        rows = []
        for i in idxs:
            ex = self.train_dataset[i]
            ids = ex["input_ids"]
            labels = ex.get("labels", ids)
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            response_ids = [t for t, l in zip(ids, labels) if l != -100]
            response = self.tokenizer.decode(response_ids, skip_special_tokens=False)
            rows.append([i, len(ids), text, response])
        table = wandb.Table(columns=["index", "length", "full_text", "response_only"], data=rows)
        wandb.log({"train_examples": table}, step=state.global_step)

logger = dllm.utils.get_default_logger(__name__)


@dataclass
class ModelArguments(dllm.utils.ModelArguments):
    model_name_or_path: str = ".models/a2d/Qwen3-0.6B"
    tokenizer_name_or_path: str = field(
        default=None,
        metadata={"help": "Optional separate tokenizer path. If set, overrides model_name_or_path for tokenizer loading and resizes model embeddings to match."},
    )


@dataclass
class DataArguments(dllm.utils.DataArguments):
    dataset_args: str = "tatsu-lab/alpaca"
    max_length: int = 512
    load_preprocessed_data: bool = False
    mask_prompt_loss: bool = field(
        default=True,
        metadata={"help": "Whether to mask the loss on the prompt tokens"},
    )
    wandb_sample_every_n_steps: int = field(
        default=0,
        metadata={"help": "If > 0, log this many decoded training examples to W&B every N steps."},
    )
    wandb_num_samples: int = field(
        default=4,
        metadata={"help": "Number of training examples to log per W&B sample-logging step."},
    )


@dataclass
class TrainingArguments(dllm.core.trainers.BD3LMConfig):
    output_dir: str = ".models/a2d/Qwen3-0.6B/bd3lm/alpaca"
    group_by_length: bool = True
    num_train_epochs: int = 20
    learning_rate: float = 1e-4
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    # bd3lm
    block_size: int = 32


def train():
    # ----- Argument parsing -------------------------------------------------------
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    dllm.utils.print_args_main(model_args, data_args, training_args)
    dllm.utils.initial_training_setup(model_args, data_args, training_args)

    # ----- Model ------------------------------------------------------------------
    model = dllm.utils.get_model(model_args=model_args)
    # ----- Tokenizer --------------------------------------------------------------
    if model_args.tokenizer_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.tokenizer_name_or_path, padding_side="right"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if len(tokenizer) >= model.get_input_embeddings().weight.shape[0]:
            logger.info(
                f"Resizing token embeddings from {model.get_input_embeddings().weight.shape[0]} to {len(tokenizer)}"
            )
            model.resize_token_embeddings(len(tokenizer))
    else:
        tokenizer = dllm.utils.get_tokenizer(model_args=model_args)

    # ----- Dataset ----------------------------------------------------------------
    with accelerate.PartialState().local_main_process_first():
        dataset = dllm.data.load_sft_dataset(
            data_args.dataset_args,
            load_preprocessed_data=data_args.load_preprocessed_data,
        )
        if not data_args.load_preprocessed_data:
            map_fn = partial(
                dllm.utils.default_sft_map_fn,
                tokenizer=tokenizer,
                mask_prompt_loss=data_args.mask_prompt_loss,
            )
            dataset = dataset.map(
                map_fn,
                num_proc=data_args.num_proc,
                desc="Mapping dataset to SFT format",
            )
        # truncate / filter long sequences if needed
        dataset = dllm.utils.post_process_dataset(dataset, data_args)

    # ----- Training --------------------------------------------------------------
    accelerate.PartialState().wait_for_everyone()
    logger.info("Start training...")
    trainer = dllm.core.trainers.BD3LMTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("test", None),
        args=training_args,
        data_collator=(
            dllm.core.trainers.bd3lm.AppendEOSBlockWrapper(
                transformers.DataCollatorForSeq2Seq(
                    tokenizer,
                    return_tensors="pt",
                    padding=True,
                ),
                block_size=training_args.block_size,
            )
        ),
    )
    if data_args.wandb_sample_every_n_steps > 0:
        trainer.add_callback(
            WandbSampleLoggerCallback(
                train_dataset=dataset["train"],
                tokenizer=tokenizer,
                every_n_steps=data_args.wandb_sample_every_n_steps,
                num_samples=data_args.wandb_num_samples,
            )
        )
    trainer.train()
    trainer.save_model(os.path.join(training_args.output_dir, "checkpoint-final"))
    trainer.processing_class.save_pretrained(
        os.path.join(training_args.output_dir, "checkpoint-final")
    )


if __name__ == "__main__":
    train()
