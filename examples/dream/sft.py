"""
Local users
------------
- 1 GPU (4bit quant & LoRA, useful for testing):
    accelerate launch \
        --config_file scripts/accelerate_configs/ddp.yaml --num_processes 1 \
        examples/dream/sft.py \
        --load_in_4bit True --lora True

- 8 GPUs (FSDP):
    accelerate launch \
        --config_file scripts/accelerate_configs/fsdp.yaml \
        examples/dream/sft.py

Slurm users
# Note: run `mkdir .logs` before running sbatch; and adjust
#       `partition` and `quotatype` in `scripts/train.slurm.sh` for your cluster.
------------
- 1 Node, 8 GPUs (FSDP):
    sbatch --gres=gpu:1 scripts/train.slurm.sh \
        --accelerate_config "fsdp" \
        --script_path "examples/dream/sft.py"

- 2 Nodes, 16 GPUs (FSDP):
    sbatch --nodes=2 --gres=gpu:8 scripts/train.slurm.sh \
        --accelerate_config "fsdp" \
        --script_path "examples/dream/sft.py"
"""

import os
import random
from dataclasses import dataclass, field
from functools import partial

import accelerate
import transformers

import dllm
from dllm.pipelines import dream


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
    model_name_or_path: str = "Dream-org/Dream-v0-Base-7B"
    tokenizer_name_or_path: str = field(
        default=None,
        metadata={"help": "Optional separate tokenizer path. If set, overrides model_name_or_path for tokenizer loading and resizes model embeddings to match."},
    )


@dataclass
class DataArguments(dllm.utils.DataArguments):
    dataset_args: str = "allenai/tulu-3-sft-mixture[train:10000,test:1000]"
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
    # Dream SFT specific args
    perbatch_cutoff: bool = field(
        default=True,
        metadata={
            "help": (
                "Randomly pick a response length from batch and trim other responses. "
                "See https://github.com/DreamLM/Dream/blob/main/src/trainer/config/sft_trainer.yaml."
            )
        },
    )
    resp_cutoff_ratio: float = field(
        default=0.0,
        metadata={
            "help": (
                "The probability of randomly cutting sequences during training. "
                "See https://github.com/DreamLM/Dream/blob/main/src/trainer/config/sft_trainer.yaml."
            )
        },
    )


@dataclass
class TrainingArguments(dllm.pipelines.dream.DreamTrainer.DreamConfig):
    output_dir: str = (
        ".models/Dream-v0-Base-7B/tulu-3-sft-mixture[train:10000,test:1000]"
    )
    group_by_length: bool = True
    num_train_epochs: float = 5
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    # Dream SFT specific args
    loss_weight_type: str = field(
        default="cart[geo_p:0.3]",
        metadata={
            "help": (
                "The loss weight type. "
                "See https://github.com/DreamLM/Dream/blob/main/src/trainer/config/sft_trainer.yaml."
            )
        },
    )


def train():
    # ----- Argument parsing -------------------------------------------------------
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # necessary when batch contains customized fields
    training_args.remove_unused_columns = False
    dllm.utils.print_args_main(model_args, data_args, training_args)
    dllm.utils.initial_training_setup(model_args, data_args, training_args)

    # ----- Model ------------------------------------------------------------------
    model = dllm.utils.get_model(model_args=model_args)
    # Patch Dream's vendored DreamGenerationConfig.validate() to accept the
    # `strict` kwarg added in newer transformers.
    _gen_cfg = type(model.generation_config)
    if "strict" not in getattr(_gen_cfg.validate, "__code__", type("", (), {"co_varnames": ()})()).co_varnames:
        _orig_validate = _gen_cfg.validate
        def _patched_validate(self, is_init=False, strict=False, **kwargs):
            return _orig_validate(self, is_init=is_init)
        _gen_cfg.validate = _patched_validate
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
    trainer = dream.DreamTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("test", None),
        args=training_args,
        data_collator=dream.utils.DreamSFTCollator(
            tokenizer,
            return_tensors="pt",
            padding=True,
            perbatch_cutoff=data_args.perbatch_cutoff,
            resp_cutoff_ratio=data_args.resp_cutoff_ratio,
            label_pad_token_id=tokenizer.pad_token_id,  # finetune on padded <eos_token>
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
