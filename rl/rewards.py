"""Reward functions for code-generation RL training."""

import multiprocessing as mp
import re
import signal
from typing import Callable


# ── iCoder output extraction ────────────────────────────────────────
def extract_icoder_code(text: str) -> str:
    """Extract final code from iCoder interleaved-reasoning output.

    iCoder wraps reasoning in <iconv><ithink>...</ithink><ioutput>...</ioutput></iconv>.
    Concatenates all <ioutput> blocks. Falls back to the raw text if no tags found.
    """
    outputs = re.findall(r"<ioutput>(.*?)</ioutput>", text, flags=re.DOTALL)
    if outputs:
        return "\n".join(block.strip("\n") for block in outputs)

    cleaned = re.sub(r"</?(?:iconv|ithink|ioutput)>", "", text)
    return cleaned.strip() or text


def extract_markdown_code(text: str) -> str:
    """Extract code from a markdown ```python block."""
    if "```python" in text:
        return text.split("```python\n", 1)[-1].split("```")[0]
    if "```" in text:
        return text.split("```", 1)[-1].split("```")[0]
    return text


# ── Sandboxed execution ─────────────────────────────────────────────
def _run_in_subprocess(code: str, conn):
    try:
        exec_globals: dict = {}
        exec(code, exec_globals)
        conn.send((True, None))
    except Exception as e:
        conn.send((False, f"{type(e).__name__}: {str(e)[:200]}"))
    finally:
        conn.close()


def run_code_with_tests(
    code: str, tests: str, entry_point: str, timeout: float = 5.0
) -> tuple[bool, str | None]:
    """Execute generated code + tests in a subprocess, return (passed, error)."""
    full_code = f"{code}\n{tests}\ncheck({entry_point})"

    parent_conn, child_conn = mp.Pipe()
    p = mp.Process(target=_run_in_subprocess, args=(full_code, child_conn))
    p.start()
    p.join(timeout=timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        return False, "TimeoutError"

    if parent_conn.poll():
        passed, err = parent_conn.recv()
        return passed, err
    return False, "NoOutput"


# ── Reward functions ────────────────────────────────────────────────
def code_correctness_reward(
    completions: list[str],
    prompts: list[str],
    tests: list[str],
    entry_points: list[str],
    **kwargs,
) -> list[float]:
    """Tiered reward:
        2.0 — code compiles AND passes all tests
        1.0 — code compiles but fails tests (wrong answer)
        0.0 — code does not compile (SyntaxError / empty / missing function)

    Handles both iCoder (<ioutput>) and markdown (```python```) output formats.
    """
    rewards = []
    for completion, prompt, test, entry in zip(
        completions, prompts, tests, entry_points
    ):
        # Extract the code block from whichever format the model used
        if "<ioutput>" in completion:
            code_body = extract_icoder_code(completion)
        else:
            code_body = extract_markdown_code(completion)

        # HumanEval prompts already contain the function signature; prepend them
        full_code = prompt + "\n" + code_body

        # Tier 1: does the generated code even compile?
        try:
            compile(full_code, "<generated>", "exec")
        except Exception:
            rewards.append(0.0)
            continue

        # Tier 2: did the tests pass?
        passed, _ = run_code_with_tests(full_code, test, entry)
        rewards.append(2.0 if passed else 1.0)
    return rewards


def format_reward(completions: list[str], **kwargs) -> list[float]:
    """Small shaping reward for using the expected output format.

    Encourages the model to wrap code in markdown or iCoder <ioutput> blocks.
    """
    rewards = []
    for c in completions:
        r = 0.0
        if "<ioutput>" in c and "</ioutput>" in c:
            r += 0.5
        if "```python" in c:
            r += 0.5
        rewards.append(r)
    return rewards


def combined_reward(
    completions: list[str],
    prompts: list[str],
    tests: list[str],
    entry_points: list[str],
    **kwargs,
) -> list[float]:
    """Main correctness reward + small format shaping term."""
    correctness = code_correctness_reward(
        completions, prompts, tests, entry_points, **kwargs
    )
    shaping = format_reward(completions, **kwargs)
    return [c + s for c, s in zip(correctness, shaping)]
