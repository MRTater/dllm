"""GRPO training for Dream (diffusion LM) with code-correctness rewards.

Why not trl.GRPOTrainer directly?
    TRL's GRPOTrainer is built around autoregressive `model.generate()`. Dream is a
    diffusion LM with its own `DreamSampler`, so we implement a minimal GRPO-style
    loop that uses the sampler for rollouts and trl's loss utilities for the
    policy update.

Usage:
    PYTHONPATH=. accelerate launch --config_file scripts/accelerate_configs/fsdp2.yaml \\
        rl/train_grpo.py \\
        --model_name_or_path .ckpts/dream_7b_icoder_20260408_152322/checkpoint-final \\
        --tokenizer_name_or_path tokenizers/icoder_dream \\
        --dataset_name mbpp \\
        --output_dir .ckpts/dream_7b_icoder_grpo
"""

import contextlib
import copy
import os
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from torch.utils.data import DataLoader

# IMPORTANT: Initialize Accelerator BEFORE importing dllm.
# dllm.__init__ triggers accelerate.PartialState() via get_default_logger().
# With DeepSpeed (zero2), PartialState must be created after Accelerator() sets
# up the DeepSpeed plugin, otherwise AcceleratorState rejects the inconsistent state.
# We create it here at module level so it runs before `import dllm`.
_accelerator = Accelerator()

import dllm  # noqa: E402 — must be after Accelerator()
from dllm.core.schedulers import LinearAlphaScheduler  # noqa: E402
from dllm.pipelines import dream  # noqa: E402
from rl.dataset import build_humaneval_rl_dataset, build_mbpp_rl_dataset  # noqa: E402
from rl.rewards import combined_reward  # noqa: E402


# ── CLI arguments ───────────────────────────────────────────────────
@dataclass
class ScriptArguments:
    model_name_or_path: str = ".ckpts/dream_7b_icoder_20260408_152322/checkpoint-final"
    tokenizer_name_or_path: str = "tokenizers/icoder_dream"
    dataset_name: str = "mbpp"  # "mbpp" or "humaneval"
    dataset_split: str = "train"
    output_dir: str = ".ckpts/dream_7b_icoder_grpo"

    # Training hyperparams
    learning_rate: float = 1e-6
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 1  # MUST be 1: one prompt per step
    gradient_accumulation_steps: int = 1  # MUST be 1: one prompt per step
    forward_microbatch_size: int = 4  # rollouts per forward/backward pass
    rollout_microbatch_size: int = 8  # rollouts per sampler call
    max_steps: int = -1
    logging_steps: int = 1
    save_steps: int = 50
    seed: int = 42
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0  # 0 disables gradient clipping
    skip_zero_std: bool = True  # skip optimizer step when all rollouts tie
    # NOTE: bitsandbytes 8-bit optimizers are INCOMPATIBLE with FSDP2's DTensor
    # sharding (they take raw torch.Tensor and fail on mixed DTensor/Tensor
    # dispatch). Use "adamw" (fp32, foreach=False) when running under FSDP2.
    # The 8-bit variants are kept as opt-ins for DDP or FSDP1 setups.
    optim: str = "adamw"  # "adamw" | "paged_adamw_8bit" | "adamw_8bit"
    # Whether to FSDP-shard the reference model. Saves ~9 GB per GPU but
    # adds ~30-60s of all-gather overhead per optimizer step. Default off
    # because the memory savings rarely justify the speed hit on a 3-GPU
    # FSDP1 + 8-bit Adam setup. Flip on if you're memory-constrained.
    shard_ref_model: bool = False

    # GRPO hyperparams
    num_generations: int = 64  # rollouts per prompt
    max_prompt_length: int = 768
    max_new_tokens: int = 1024
    kl_coef: float = 0.04
    clip_range: float = 0.2
    # When False, skip the KL penalty AND skip allocating the reference model
    # entirely. Saves ~14 GB per GPU and cuts ~30-50% of the grpo_step compute
    # (no ref forward per microbatch). The only regularization is then PPO
    # clipping. Useful when the KL term is noisy or actively harmful — e.g.
    # when rewards are sparse and KL-only updates accumulate drift.
    use_kl: bool = False

    # Diffusion sampler hyperparams
    steps: int = 256
    temperature: float = 0.9
    top_p: float = 0.95
    alg: str = "entropy"

    # W&B
    report_to: str = "wandb"
    run_name: str | None = None


def sample_mdlm_noising(
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    mask_token_id: int,
    scheduler: LinearAlphaScheduler,
    time_epsilon: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply MDLM-style stochastic masking to completion positions only.

    Mirrors :meth:`MDLMTrainer.compute_loss` exactly — same timestep distribution,
    same scheduler, same masking rule. The result can be fed to both the policy
    model and the reference model so that their log-probs share a Monte Carlo sample.

    Args:
        input_ids: [B, L] clean sequence (prompt + completion).
        completion_mask: [B, L] bool — True at completion positions we want to score.
        mask_token_id: special <mask> token id.
        scheduler: alpha scheduler (α(t) = 1 means clean, 0 means fully masked).

    Returns:
        noised_input_ids: [B, L] with masked positions replaced by mask_token_id.
        masked_mask: [B, L] which positions were masked (subset of completion_mask).
        t: [B] sampled timesteps (kept for optional loss weighting).
    """
    b, l = input_ids.shape
    device = input_ids.device

    t = time_epsilon + (1 - time_epsilon) * torch.rand(b, device=device)  # [B]
    p_mask = 1.0 - scheduler(t).unsqueeze(1).expand(b, l)  # [B, L]
    masked_mask = (
        torch.rand((b, l), device=device) < p_mask
    ) & completion_mask
    noised_input_ids = torch.where(masked_mask, mask_token_id, input_ids)
    return noised_input_ids, masked_mask, t


def get_mdlm_per_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    noised_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    masked_mask: torch.Tensor,
) -> torch.Tensor:
    """MDLM log-probability: run the diffusion model on the pre-noised sequence
    and read off log p(x_i) at the positions that were masked.

    Only the logits at masked positions matter — at unmasked positions we already
    know the ground truth (the model sees the clean token) and those contribute
    nothing to the ELBO used as log π(y|x).

    Returns:
        per_token_logps: [B, L] — nonzero only at masked positions.
    """
    b, l = input_ids.shape
    if attention_mask is not None and attention_mask.dim() == 2:
        key_mask = attention_mask.to(torch.bool)
        attention_mask = key_mask[:, None, None, :].expand(b, 1, l, l)

    outputs = model(input_ids=noised_input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # [B, L, V]

    # Gather the original token's log-prob at every position, but we'll zero out
    # the unmasked ones below. Use the gather + logsumexp trick to avoid
    # materializing log_softmax over the full 157k vocab.
    logits_f32 = logits.float()
    selected = logits_f32.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)  # [B, L]
    lse = logits_f32.logsumexp(dim=-1)  # [B, L]
    per_token_logps = selected - lse  # [B, L]
    # Zero out positions that were not masked (they are not part of the ELBO).
    # IMPORTANT: use torch.where, NOT multiplication. SDPA produces NaN at
    # padding positions (all-False attention row → softmax divides by zero).
    # IEEE 754: NaN * 0 = NaN, but torch.where(False, NaN, 0) = 0.
    zero = torch.zeros_like(per_token_logps)
    per_token_logps = torch.where(masked_mask, per_token_logps, zero)
    return per_token_logps


def generate_rollouts(
    sampler: dream.DreamSampler,
    sampler_config: dream.DreamSamplerConfig,
    tokenizer,
    prompt_text: str,
    num_generations: int,
    rollout_microbatch_size: int,
    device,
) -> tuple[list[str], list[torch.Tensor], int]:
    """Roll out `num_generations` completions of a single prompt using DreamSampler,
    chunked into batches of at most `rollout_microbatch_size` to control peak
    sampler memory (which is batch × seq_len × N_diffusion_steps).

    Returns:
        completions: list of decoded completion strings (length num_generations)
        full_sequences: list of full (prompt + completion) id tensors
        prompt_len: scalar — same for every rollout since they share one prompt
    """
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]

    completions: list[str] = []
    full_sequences: list[torch.Tensor] = []

    remaining = num_generations
    while remaining > 0:
        chunk = min(rollout_microbatch_size, remaining)
        prompt_ids_rep = prompt_ids.repeat(chunk, 1)
        with torch.no_grad():
            output = sampler.sample(
                prompt_ids_rep.tolist(), sampler_config, return_dict=True
            )
        seqs = output.sequences  # [chunk, total_len]
        for i in range(chunk):
            full_seq = seqs[i]
            comp_ids = full_seq[prompt_len:]
            completions.append(tokenizer.decode(comp_ids, skip_special_tokens=False))
            full_sequences.append(full_seq)
        remaining -= chunk

    return completions, full_sequences, prompt_len


def grpo_step(
    model,
    ref_model,
    full_sequences: list[torch.Tensor],
    prompt_len: int,
    advantages: torch.Tensor,
    pad_token_id: int,
    mask_token_id: int,
    scheduler: LinearAlphaScheduler,
    kl_coef: float,
    clip_range: float,
    time_epsilon: float = 1e-3,
) -> dict[str, torch.Tensor]:
    """Single GRPO policy update step for a masked-diffusion LM.

    Unlike a standard autoregressive GRPO, we score rollouts using the MDLM ELBO:
    mask a random subset of completion tokens (same MC sample for policy and ref),
    run one bidirectional forward, and read log p_theta(y_i | x, y_unmasked) at
    each masked position. This matches exactly how the model was trained.

    Pass `ref_model=None` to skip the KL penalty entirely — the ref forward is
    skipped and the KL term is set to zero, leaving only the PPO policy
    gradient as the learning signal.

    advantages: [N] normalized per-group advantages (one per rollout).
    """
    # 1. Pad all sequences to the same length.
    max_len = max(s.shape[0] for s in full_sequences)
    device = full_sequences[0].device
    input_ids = torch.full(
        (len(full_sequences), max_len), pad_token_id, dtype=torch.long, device=device
    )
    attn_mask = torch.zeros_like(input_ids)
    for i, s in enumerate(full_sequences):
        input_ids[i, : s.shape[0]] = s
        attn_mask[i, : s.shape[0]] = 1

    # 2. Build the completion mask: True at positions belonging to the completion
    #    region AND not padding. All rollouts in the microbatch come from the
    #    same prompt (we enforce per_device_train_batch_size == 1), so we can
    #    use a single scalar prompt_len.
    position_ids = torch.arange(max_len, device=device).unsqueeze(0)  # [1, L]
    comp_mask = (position_ids >= prompt_len) & (attn_mask.bool())  # [B, L]

    # 3. Sample one MDLM noising pattern (shared between policy and ref model).
    noised_input_ids, masked_mask, _ = sample_mdlm_noising(
        input_ids, comp_mask, mask_token_id, scheduler, time_epsilon
    )

    # 4. Log-probs from the policy (gradients flow here).
    new_logps = get_mdlm_per_token_logps(
        model, input_ids, noised_input_ids, attn_mask, masked_mask
    )

    # Normalizer: number of actually-masked tokens per sequence (ELBO denominator).
    masked_count = masked_mask.sum(dim=-1).float().clamp(min=1)  # [B]
    mask_f = masked_mask.to(new_logps.dtype)

    # 5/6. Log-probs from the frozen reference policy + KL (Schulman's k3).
    # Skipped entirely when ref_model is None.
    if ref_model is not None:
        with torch.no_grad():
            ref_logps = get_mdlm_per_token_logps(
                ref_model, input_ids, noised_input_ids, attn_mask, masked_mask
            )
        kl_per_tok = torch.exp(ref_logps - new_logps) - (ref_logps - new_logps) - 1
        kl_per_tok = torch.where(masked_mask, kl_per_tok, torch.zeros_like(kl_per_tok))
        kl = kl_per_tok.sum(dim=-1) / masked_count
    else:
        kl = torch.zeros(new_logps.shape[0], device=new_logps.device)

    # 7. PPO-clipped policy gradient. With a single-step update the old policy
    #    equals the new policy at the start of the step, so the ratio is 1 —
    #    but we keep the formulation for future multi-epoch GRPO variants.
    old_logps = new_logps.detach()
    ratio = torch.exp(new_logps - old_logps)
    adv_expanded = advantages.unsqueeze(-1)
    unclipped = ratio * adv_expanded
    clipped = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * adv_expanded
    pg_loss_per_tok = -torch.min(unclipped, clipped)
    pg_loss_per_tok = torch.where(masked_mask, pg_loss_per_tok, torch.zeros_like(pg_loss_per_tok))
    pg_loss = pg_loss_per_tok.sum(dim=-1) / masked_count

    loss = pg_loss.mean() + kl_coef * kl.mean()

    return {
        "loss": loss,
        "pg_loss": pg_loss.mean().detach(),
        "kl": kl.mean().detach(),
        "mean_masked_tokens": masked_count.mean().detach(),
    }


def train():
    parser = transformers.HfArgumentParser(ScriptArguments)
    (args,) = parser.parse_args_into_dataclasses()
    transformers.set_seed(args.seed)

    # Reuse the module-level Accelerator (created before `import dllm` to avoid
    # DeepSpeed init-order issues). We manage gradient accumulation manually.
    accelerator = _accelerator
    device = accelerator.device

    # Diffusion noise scheduler — must match the one used during SFT.
    scheduler = LinearAlphaScheduler()

    # ── wandb ────────────────────────────────────────────────────
    if accelerator.is_main_process and args.report_to == "wandb":
        import wandb

        wandb.init(project=os.environ.get("WANDB_PROJECT", "dllm-grpo"), name=args.run_name)

    # ── model + ref_model + tokenizer ────────────────────────────
    model_args = transformers.HfArgumentParser(dllm.utils.ModelArguments).parse_dict(
        {"model_name_or_path": args.model_name_or_path}, allow_extra_keys=True
    )[0]
    model = dllm.utils.get_model(model_args).train()
    if args.gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model, "config"):
            model.config.use_cache = False
    if args.use_kl:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        # Ref model does not need checkpointing (no gradient saving anyway).
        if hasattr(ref_model, "gradient_checkpointing_disable"):
            try:
                ref_model.gradient_checkpointing_disable()
            except Exception:
                pass
    else:
        print(
            "[RL] KL disabled: skipping reference-model allocation "
            "(saves ~14 GB per GPU and ~30-50% of grpo_step compute)."
        )
        ref_model = None

    # Load the custom iCoder tokenizer directly (it only contains tokenizer files,
    # no config.json, so dllm.utils.get_tokenizer cannot be used).
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.tokenizer_name_or_path, padding_side="right", trust_remote_code=True
    )
    print(f"[RL] mask_token={tokenizer.mask_token} mask_token_id={tokenizer.mask_token_id}")

    # Resize model embeddings if the tokenizer adds tokens beyond the base vocab.
    base_embed_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > base_embed_size:
        print(
            f"Resizing token embeddings from {base_embed_size} to {len(tokenizer)}"
        )
        model.resize_token_embeddings(len(tokenizer))
        ref_model.resize_token_embeddings(len(tokenizer))

    sampler_config = dream.DreamSamplerConfig(
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        alg=args.alg,
        alg_temp=0.6,
    )
    # Sampler is constructed AFTER accelerator.prepare() below — otherwise
    # it would hold a reference to the pre-wrap model, and after FSDP shards
    # the model in-place, the sampler's forward path would see raw sharded
    # FlatParameter views instead of the gathered full params.

    # ── dataset + dataloader ─────────────────────────────────────
    if args.dataset_name == "mbpp":
        ds = build_mbpp_rl_dataset(tokenizer, split=args.dataset_split)
    elif args.dataset_name == "humaneval":
        ds = build_humaneval_rl_dataset(tokenizer)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset_name}")

    def collate(batch):
        return {
            "prompts": [ex["prompt"] for ex in batch],
            "raw_prompts": [ex["raw_prompt"] for ex in batch],
            "tests": [ex["tests"] for ex in batch],
            "entry_points": [ex["entry_point"] for ex in batch],
        }

    loader = DataLoader(
        ds,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate,
    )

    # ── optimizer ────────────────────────────────────────────────
    # Dream-7B Adam state in fp32 is ~56 GB total (m + v), or ~28 GB per GPU
    # with 2-way FSDP2 sharding — the dominant source of OOM at optimizer.step().
    # bitsandbytes' paged_adamw_8bit quantizes m and v to 8 bits each (≈7 GB
    # total, ~3.5 GB per GPU with sharding) AND pages idle state blocks to
    # pinned CPU memory under pressure. Quality cost is negligible (<1% in
    # practice); memory savings are huge.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.optim in ("paged_adamw_8bit", "adamw_8bit"):
        import bitsandbytes as bnb
        print(
            "[RL] WARNING: bitsandbytes 8-bit optimizers do NOT work with "
            "FSDP2 (DTensor). If your accelerate config uses FSDP2, expect "
            "a RuntimeError at optimizer.step(). Use --optim adamw instead."
        )
        if args.optim == "paged_adamw_8bit":
            optimizer = bnb.optim.PagedAdamW8bit(
                trainable_params, lr=args.learning_rate
            )
            print("[RL] Using bitsandbytes PagedAdamW8bit optimizer")
        else:
            optimizer = bnb.optim.AdamW8bit(
                trainable_params, lr=args.learning_rate
            )
            print("[RL] Using bitsandbytes AdamW8bit optimizer")
    elif args.optim == "adamw":
        # Reference fp32 AdamW. Use foreach=False to avoid the _foreach_sqrt
        # temporary buffer (which is ~14 GB per GPU for Dream-7B on 2 GPUs).
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.learning_rate, foreach=False
        )
        print("[RL] Using torch AdamW (fp32, foreach=False)")
    else:
        raise ValueError(f"Unknown optim: {args.optim}")

    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    # Reference model: shard via FSDP or keep full unsharded copy on each GPU?
    #   - Sharded:   saves ~9 GB per GPU; adds ~30-60s of all-gather overhead
    #                per optimizer step. Use when memory-constrained.
    #   - Unsharded: ref forwards run at full speed (no all-gather), at the
    #                cost of an extra full bf16 copy per GPU.
    #
    # Under DeepSpeed (ZeRO-2/3) the accelerator cannot prepare a second
    # model — there's one DeepSpeed engine per process — so we silently
    # downgrade the shard flag to a plain .to(device) and warn.
    is_deepspeed = str(accelerator.distributed_type).lower().startswith("deepspeed")
    if ref_model is None:
        pass  # KL disabled; nothing to do
    else:
        if args.shard_ref_model and is_deepspeed:
            print(
                "[RL] WARNING: --shard_ref_model true is unsupported under "
                "DeepSpeed; keeping reference model unsharded."
            )
        if args.shard_ref_model and not is_deepspeed:
            print("[RL] Sharding reference model via FSDP (slower forwards, less memory)")
            ref_model = accelerator.prepare_model(ref_model, evaluation_mode=True)
        else:
            print("[RL] Keeping reference model UNSHARDED (faster forwards, +9 GB/GPU)")
            ref_model = ref_model.to(device)

    # Construct the sampler AFTER FSDP wrapping so it uses the wrapped
    # model and benefits from FSDP's all-gather/resharding hooks on every
    # forward pass.
    sampler = dream.DreamSampler(model=model, tokenizer=tokenizer)

    # ── training loop ────────────────────────────────────────────
    #
    # Each loader batch is ONE prompt (per_device_train_batch_size must be 1);
    # each prompt gets num_generations rollouts sampled in chunks of
    # rollout_microbatch_size; forward/backward is microbatched at
    # forward_microbatch_size rollouts. Gradients from multiple prompts are
    # accumulated via gradient_accumulation_steps before each optimizer.step().
    #
    # Effective samples per optimizer step (per GPU):
    #     gradient_accumulation_steps × num_generations rollouts
    # Advantages are still computed per prompt (the GRPO invariant) — the
    # accumulation just lets the gradient see multiple prompts' updates before
    # the weights move.
    #
    assert args.per_device_train_batch_size == 1, (
        "per_device_train_batch_size must be 1 — one prompt at a time."
    )

    global_step = 0
    loader_iter = iter(loader)
    epoch = 0
    last_rollout_count = 0
    last_mb_count = 0
    last_rewards: torch.Tensor | None = None
    accumulated = defaultdict(float)

    while epoch < args.num_train_epochs:
        if 0 < args.max_steps <= global_step:
            break

        # One outer step fires gradient_accumulation_steps prompts before
        # stepping the optimizer. We clear the per-step accumulators up front.
        accumulated.clear()
        total_mbs_this_step = 0

        for accum_idx in range(args.gradient_accumulation_steps):
            # ── 1. Pull one prompt ───────────────────────────────────
            try:
                batch = next(loader_iter)
            except StopIteration:
                epoch += 1
                if epoch >= args.num_train_epochs:
                    break
                loader_iter = iter(loader)
                batch = next(loader_iter)

            prompt_text = batch["prompts"][0]
            raw_prompt = batch["raw_prompts"][0]
            tests = batch["tests"][0]
            entry_point = batch["entry_points"][0]

            # ── 2. Generate rollouts of this prompt ──────────────────
            # Switch to eval mode so dropout is disabled during sampling.
            # Rollouts must reflect the deterministic policy at this step;
            # dropout noise would bias the reward signal and break GRPO's
            # assumption that each rollout comes from π_θ.
            model.eval()
            completions, full_sequences, prompt_len = generate_rollouts(
                sampler,
                sampler_config,
                tokenizer,
                prompt_text,
                args.num_generations,
                args.rollout_microbatch_size,
                device,
            )
            model.train()

            # ── 3. Rewards ───────────────────────────────────────────
            rewards = torch.tensor(
                combined_reward(
                    completions,
                    [raw_prompt] * args.num_generations,
                    [tests] * args.num_generations,
                    [entry_point] * args.num_generations,
                ),
                device=device,
                dtype=torch.float32,
            )

            # ── 4. Group-normalized advantages (single group / prompt) ─
            rw_mean = rewards.mean()
            rw_std = rewards.std()
            has_signal = rw_std > 1e-6
            if has_signal:
                advantages = (rewards - rw_mean) / rw_std
            else:
                advantages = torch.zeros_like(rewards)

            # GRPO has nothing to learn when every rollout gets the same
            # reward: the policy-gradient term is zero, and only the KL
            # penalty drives the update — which slowly pulls the policy
            # toward the reference and, over many steps, accumulates
            # numerical drift that can push logits to NaN. Skip the whole
            # microbatch loop in that case.
            if args.skip_zero_std and not has_signal:
                if accelerator.is_main_process:
                    print(
                        f"[RL] step {global_step + 1}: all {len(rewards)} "
                        f"rollouts tied at reward={rewards[0].item():.3f}; "
                        "skipping optimizer update (no learning signal)."
                    )
                last_rewards = rewards
                last_rollout_count = len(full_sequences)
                continue

            # ── 5. Microbatched forward/backward ─────────────────────
            total_rollouts = len(full_sequences)
            mb_size = args.forward_microbatch_size
            num_mbs = (total_rollouts + mb_size - 1) // mb_size
            total_mbs_this_step += num_mbs

            for mb_idx in range(num_mbs):
                lo = mb_idx * mb_size
                hi = min(lo + mb_size, total_rollouts)
                mb_sequences = full_sequences[lo:hi]
                mb_advantages = advantages[lo:hi]

                # NOTE: DeepSpeed ZeRO-2 does not support model.no_sync()
                # (gradient partitioning is incompatible with deferred sync).
                # We let every microbatch sync normally — the overhead is small
                # relative to diffusion rollout cost.
                if True:
                    mb_metrics = grpo_step(
                        model,
                        ref_model,
                        mb_sequences,
                        prompt_len,
                        mb_advantages,
                        pad_token_id=tokenizer.pad_token_id,
                        mask_token_id=tokenizer.mask_token_id,
                        scheduler=scheduler,
                        kl_coef=args.kl_coef,
                        clip_range=args.clip_range,
                    )
                    # NaN/Inf guard: if any microbatch produces a bad loss,
                    # skip its backward — better to lose one microbatch's
                    # contribution than to poison the gradients.
                    if not torch.isfinite(mb_metrics["loss"]):
                        if accelerator.is_main_process:
                            print(
                                f"[RL] step {global_step + 1} mb {mb_idx}: "
                                "non-finite loss, skipping backward."
                            )
                        continue
                    # Divide by the total number of microbatches across the
                    # full accumulation window so the gradient averages over
                    # (grad_accum_steps × num_mbs) microbatches — equivalent
                    # to taking the mean loss across all prompts this step.
                    denom = num_mbs * args.gradient_accumulation_steps
                    loss = mb_metrics["loss"] / denom
                    accelerator.backward(loss)

                for k, v in mb_metrics.items():
                    if torch.is_tensor(v):
                        accumulated[k] += v.item() / (
                            num_mbs * args.gradient_accumulation_steps
                        )

            # Remember the most recent rewards for logging (per-prompt view).
            last_rewards = rewards
            last_rollout_count = total_rollouts

        # ── 6. Single optimizer step for the whole accumulated batch ─
        # Gradient clipping as a safety net against exploding updates that
        # could push logits into NaN territory on the next rollout.
        if args.max_grad_norm > 0:
            accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        last_mb_count = total_mbs_this_step
        # Fallback: if all microbatches were skipped (e.g. non-finite loss),
        # accumulated is empty. Provide zero defaults so logging doesn't crash.
        default_keys = ("loss", "pg_loss", "kl", "mean_masked_tokens")
        for dk in default_keys:
            accumulated.setdefault(dk, 0.0)
        metrics = {k: torch.tensor(v) for k, v in accumulated.items()}
        global_step += 1

        # ── 7. Logging ───────────────────────────────────────────────
        if (
            global_step % args.logging_steps == 0
            and accelerator.is_main_process
            and last_rewards is not None
        ):
            log = {
                "train/loss": metrics["loss"].item(),
                "train/pg_loss": metrics["pg_loss"].item(),
                "train/kl": metrics["kl"].item(),
                "train/mean_masked_tokens": metrics["mean_masked_tokens"].item(),
                # Note: reward stats reflect the last prompt in the accumulation
                # window; they're a noisy proxy for the whole step but adequate
                # for monitoring. If you want true step-level aggregation, track
                # all rewards across the inner loop.
                "train/reward_mean": last_rewards.mean().item(),
                "train/reward_std": last_rewards.std().item(),
                "train/pass_rate": (last_rewards > 1.5).float().mean().item(),
                "train/num_rollouts_per_prompt": float(last_rollout_count),
                "train/total_microbatches": float(last_mb_count),
                "train/prompts_per_step": float(args.gradient_accumulation_steps),
                "train/step": global_step,
                "train/epoch": float(epoch),
            }
            print(log)
            if args.report_to == "wandb":
                import wandb

                wandb.log(log, step=global_step)

        # ── 8. Checkpointing ─────────────────────────────────────────
        if global_step > 0 and global_step % args.save_steps == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                ckpt_dir = os.path.join(
                    args.output_dir, f"checkpoint-{global_step}"
                )
                os.makedirs(ckpt_dir, exist_ok=True)
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)

    # Final save
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = os.path.join(args.output_dir, "checkpoint-final")
        os.makedirs(final_dir, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)


if __name__ == "__main__":
    train()
