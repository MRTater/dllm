#!/usr/bin/env python3
"""
Export HumanEval JSONL samples to individual .py files.

Usage:
    python scripts/export_humaneval_samples.py <samples_jsonl_path> [--outdir <dir>]

Each file contains:
    - Task ID and pass/fail status
    - The original prompt
    - The model's generated code
    - The expected test cases
"""

import argparse
import json
import os
import re


def sanitize_filename(task_id: str) -> str:
    """HumanEval/123 -> HumanEval_123"""
    return task_id.replace("/", "_")


def export(samples_path: str, outdir: str):
    with open(samples_path) as f:
        samples = [json.loads(line) for line in f]

    os.makedirs(os.path.join(outdir, "passed"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "failed"), exist_ok=True)

    for s in samples:
        task_id = s["doc"]["task_id"]
        doc_id = s["doc_id"]
        prompt = s["doc"]["prompt"]
        canonical = s["doc"]["canonical_solution"]
        test = s["doc"]["test"]
        entry_point = s["doc"]["entry_point"]
        passed = s["pass@1"] == 1.0

        # Get generated code
        if s["filtered_resps"] and s["filtered_resps"][0]:
            generated = s["filtered_resps"][0][0]
        else:
            generated = ""

        # Get raw model output (before post-processing)
        if s["resps"] and s["resps"][0]:
            raw_output = s["resps"][0][0]
        else:
            raw_output = ""

        status = "PASSED" if passed else "FAILED"
        subdir = "passed" if passed else "failed"
        filename = f"{sanitize_filename(task_id)}.py"
        filepath = os.path.join(outdir, subdir, filename)

        content = f'''\
# {task_id} ({status})
# Entry point: {entry_point}
# {"=" * 60}

# ── Prompt ──────────────────────────────────────────────────
{prompt}
# ── Generated Code (post-processed) ────────────────────────

{generated}

# ── Canonical Solution ─────────────────────────────────────
# (for reference)

{canonical}
# ── Test Cases ─────────────────────────────────────────────

{test}

# ── Raw Model Output ──────────────────────────────────────
# (before stop-token filtering and post-processing)
"""
{raw_output}
"""
'''
        with open(filepath, "w") as f:
            f.write(content)

    passed_count = sum(1 for s in samples if s["pass@1"] == 1.0)
    failed_count = len(samples) - passed_count
    print(f"Exported {len(samples)} samples to {outdir}/")
    print(f"  passed/  ({passed_count} files)")
    print(f"  failed/  ({failed_count} files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export HumanEval samples to .py files")
    parser.add_argument("samples_path", help="Path to samples_humaneval_*.jsonl")
    parser.add_argument("--outdir", default=None,
                        help="Output directory (default: <samples_dir>/exported/)")
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = os.path.join(os.path.dirname(args.samples_path), "exported")

    export(args.samples_path, args.outdir)
