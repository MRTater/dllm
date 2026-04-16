#!/usr/bin/env python3
"""
Analyze HumanEval evaluation results from lm-eval JSONL samples file.

Usage:
    python scripts/analyze_humaneval.py <samples_jsonl_path>
    python scripts/analyze_humaneval.py eval_results/dream_humaneval_*/*/samples_humaneval_*.jsonl

Outputs:
    - Overall pass@1 rate
    - Error type breakdown (SyntaxError, NameError, TypeError, etc.)
    - Passed vs failed task IDs
    - Sample generations for failed cases
"""

import argparse
import json
import sys
import traceback
from collections import Counter
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr


def execute_code(code: str, test: str, entry_point: str, timeout: float = 5.0):
    """Execute generated code + test, return (passed: bool, error_type: str, error_msg: str)."""
    import signal

    class TimeoutError(Exception):
        pass

    def handler(signum, frame):
        raise TimeoutError("Execution timed out")

    full_code = code + "\n" + test + f"\ncheck({entry_point})"

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(timeout))
    try:
        exec_globals = {}
        exec(full_code, exec_globals)
        signal.alarm(0)
        return True, None, None
    except TimeoutError:
        return False, "TimeoutError", "Execution timed out"
    except Exception as e:
        signal.alarm(0)
        return False, type(e).__name__, str(e)[:200]


def analyze(samples_path: str, rerun: bool = False, show_failures: int = 5):
    with open(samples_path) as f:
        samples = [json.loads(line) for line in f]

    total = len(samples)
    passed = sum(1 for s in samples if s["pass@1"] == 1.0)
    failed_samples = [s for s in samples if s["pass@1"] == 0.0]

    print("=" * 70)
    print(f"  HumanEval Results Analysis")
    print(f"  Source: {samples_path}")
    print("=" * 70)
    print(f"\n  Total tasks:  {total}")
    print(f"  Passed:       {passed} ({passed/total*100:.1f}%)")
    print(f"  Failed:       {len(failed_samples)} ({len(failed_samples)/total*100:.1f}%)")
    print()

    # --- Error type analysis ---
    if rerun:
        print("Re-executing failed samples to classify errors...")
        error_types = Counter()
        error_details = {}

        for s in failed_samples:
            task_id = s["doc"]["task_id"]
            code = s["filtered_resps"][0][0] if s["filtered_resps"] else ""
            test = s["doc"]["test"]
            entry_point = s["doc"]["entry_point"]

            _, err_type, err_msg = execute_code(code, test, entry_point)
            err_type = err_type or "UnknownError"
            error_types[err_type] += 1
            error_details[task_id] = (err_type, err_msg)
    else:
        # Heuristic: try to classify from the generated code without executing
        error_types = Counter()
        error_details = {}

        for s in failed_samples:
            task_id = s["doc"]["task_id"]
            code = s["filtered_resps"][0][0] if s["filtered_resps"] else ""
            prompt = s["doc"]["prompt"]
            entry_point = s["doc"]["entry_point"]

            if not code or not code.strip():
                err_type = "EmptyGeneration"
            elif f"def {entry_point}" not in code:
                err_type = "MissingFunction"
            else:
                try:
                    compile(code, "<string>", "exec")
                    err_type = "WrongAnswer"  # Syntactically valid but failed tests
                except SyntaxError:
                    err_type = "SyntaxError"
                except Exception as e:
                    err_type = type(e).__name__

            error_types[err_type] += 1
            error_details[task_id] = (err_type, code[:300] if code else "<empty>")

    print("-" * 70)
    print("  Error Type Breakdown (failed cases)")
    print("-" * 70)
    for err_type, count in error_types.most_common():
        pct = count / len(failed_samples) * 100 if failed_samples else 0
        bar = "█" * int(pct / 2)
        print(f"  {err_type:<25s} {count:>4d}  ({pct:5.1f}%)  {bar}")
    print()

    # --- Passed task IDs ---
    passed_ids = sorted([s["doc"]["task_id"] for s in samples if s["pass@1"] == 1.0])
    failed_ids = sorted([s["doc"]["task_id"] for s in failed_samples])

    print("-" * 70)
    print(f"  Passed tasks ({len(passed_ids)}):")
    print("-" * 70)
    for i in range(0, len(passed_ids), 5):
        print("  " + "  ".join(passed_ids[i:i+5]))
    print()

    # --- Show some failed examples ---
    print("-" * 70)
    print(f"  Failed examples (showing {min(show_failures, len(failed_samples))} of {len(failed_samples)}):")
    print("-" * 70)
    for s in failed_samples[:show_failures]:
        task_id = s["doc"]["task_id"]
        prompt = s["doc"]["prompt"]
        code = s["filtered_resps"][0][0] if s["filtered_resps"] else "<empty>"
        err_type, detail = error_details.get(task_id, ("Unknown", ""))

        print(f"\n  [{task_id}] Error: {err_type}")
        print(f"  Prompt (last 3 lines):")
        for line in prompt.strip().split("\n")[-3:]:
            print(f"    {line}")
        print(f"  Generated (first 15 lines):")
        gen_lines = code.strip().split("\n")[:15]
        for line in gen_lines:
            print(f"    {line}")
        if len(code.strip().split("\n")) > 15:
            print(f"    ... ({len(code.strip().split(chr(10)))} lines total)")
        print()

    # --- Difficulty analysis by task number ---
    print("-" * 70)
    print("  Pass rate by task range:")
    print("-" * 70)
    ranges = [(0, 40), (40, 80), (80, 120), (120, 164)]
    for lo, hi in ranges:
        in_range = [s for s in samples if lo <= s["doc_id"] < hi]
        p = sum(1 for s in in_range if s["pass@1"] == 1.0)
        t = len(in_range)
        pct = p / t * 100 if t else 0
        bar = "█" * int(pct / 2)
        print(f"  {lo:>3d}-{hi-1:<3d}:  {p:>3d}/{t:<3d}  ({pct:5.1f}%)  {bar}")
    print()

    # --- Summary JSON ---
    summary = {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total * 100, 2),
        "error_breakdown": dict(error_types.most_common()),
        "passed_task_ids": passed_ids,
        "failed_task_ids": failed_ids,
    }
    out_path = samples_path.replace(".jsonl", "_analysis.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to: {out_path}")
    print("=" * 70)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze HumanEval JSONL results")
    parser.add_argument("samples_path", help="Path to samples_humaneval_*.jsonl")
    parser.add_argument("--rerun", action="store_true",
                        help="Re-execute failed code to get exact error types (slower, needs safe env)")
    parser.add_argument("--show-failures", type=int, default=5,
                        help="Number of failed examples to display (default: 5)")
    args = parser.parse_args()

    analyze(args.samples_path, rerun=args.rerun, show_failures=args.show_failures)
