"""Dataset builders for code-generation RL training.

Loads a coding dataset (e.g. MBPP, HumanEval) and produces prompts in the
instruct-chat format expected by the Dream iCoder model.
"""

from typing import Any

import datasets


def _format_prompt(tokenizer, problem_prompt: str) -> str:
    """Apply the chat template to turn a HumanEval-style prompt into the model's input."""
    user_msg = (
        "Write a solution to the following problem and make sure that it passes the tests:\n"
        f"```{problem_prompt}"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, interleaved=True,
    )


def build_mbpp_rl_dataset(tokenizer, split: str = "train") -> datasets.Dataset:
    """MBPP sanitized split → {prompt, tests, entry_point}.

    MBPP has ~974 sanitized problems; `train` has 374, `test` has 500.
    """
    ds = datasets.load_dataset("mbpp", "sanitized", split=split)

    def _map(ex: dict[str, Any]) -> dict[str, Any]:
        # MBPP "sanitized" has fields: source_file, task_id, prompt, code, test_imports, test_list
        # Build a HumanEval-like prompt with a function signature inferred from the reference code.
        text_prompt = ex["prompt"]
        # Tests are python assertions; wrap them so the reward's check() helper can call them.
        test_block = "\n".join(ex.get("test_imports", []) + ex["test_list"])
        test_fn = f"def check(candidate):\n    " + "\n    ".join(ex["test_list"])
        # Best-effort extract entry point from the reference code
        import re
        m = re.search(r"def\s+(\w+)\s*\(", ex["code"])
        entry_point = m.group(1) if m else "solution"

        return {
            "prompt": _format_prompt(tokenizer, text_prompt),
            "raw_prompt": text_prompt,
            "tests": test_fn,
            "entry_point": entry_point,
        }

    return ds.map(_map, remove_columns=ds.column_names)


def build_humaneval_rl_dataset(tokenizer) -> datasets.Dataset:
    """HumanEval test split → {prompt, tests, entry_point}.

    NOTE: HumanEval only has 164 problems and no official train split.
    Only use this for smoke-testing the RL pipeline, not actual training.
    """
    ds = datasets.load_dataset("openai_humaneval", split="test")

    def _map(ex: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": _format_prompt(tokenizer, ex["prompt"]),
            "raw_prompt": ex["prompt"],
            "tests": ex["test"],
            "entry_point": ex["entry_point"],
        }

    return ds.map(_map, remove_columns=ds.column_names)
