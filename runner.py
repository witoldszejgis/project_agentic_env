#!/usr/bin/env python3
"""
Harness runner for RL training environments.

Usage:
    python runner.py envs/nan_debug.py --dry-run
    python runner.py envs/lora.py -s /path/to/submission/
    python runner.py envs/model_pruning.py -s ./my_submission/
"""

import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path


def load_env_module(env_path: str):
    """Dynamically load an env.py as a Python module."""
    abs_path = os.path.abspath(env_path)
    spec = importlib.util.spec_from_file_location("rl_env", abs_path)
    module = importlib.util.module_from_spec(spec)
    # Add env's directory to path so it can do local imports
    env_dir = os.path.dirname(abs_path)
    sys.path.insert(0, env_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if env_dir in sys.path:
            sys.path.remove(env_dir)
    return module


def print_section(title: str, width: int = 60) -> None:
    print(f"\n{'=' * width}")
    print(title)
    print("=" * width)


def run_env(
    env_path: str,
    submission_dir: str | None = None,
    dry_run: bool = False,
) -> bool:
    """
    Run an RL environment:
      1. Load the env.py module
      2. Call setup_environment() to create data fixtures
      3. Print the PROMPT
      4. Optionally copy submission files into place
      5. Call judge() and report PASS/FAIL

    Returns True on PASS, False on FAIL.
    """
    if not os.path.exists(env_path):
        print(f"Error: {env_path!r} not found", file=sys.stderr)
        sys.exit(1)

    print(f"Loading environment: {env_path}")
    module = load_env_module(env_path)

    # ------------------------------------------------------------------ setup
    base_dir = tempfile.mkdtemp(prefix="rl_run_")
    print(f"Working directory: {base_dir}")

    try:
        returned = module.setup_environment(base_dir)
        if returned:
            base_dir = returned
        print(f"Environment set up at: {base_dir}")
    except Exception as e:
        print(f"Error during setup_environment(): {e}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------ prompt
    if hasattr(module, "PROMPT"):
        print_section("PROMPT (what the LLM sees)")
        print(module.PROMPT)
    else:
        print("(No PROMPT attribute found in env.py)")

    # ------------------------------------------------------------------ submission
    submission_dest = os.path.join(base_dir, "submission")
    os.makedirs(submission_dest, exist_ok=True)

    if dry_run:
        print_section("DRY RUN — judging empty submission (expect FAIL)")
    elif submission_dir:
        src = os.path.abspath(submission_dir)
        if not os.path.isdir(src):
            print(f"Error: submission directory {src!r} not found", file=sys.stderr)
            sys.exit(1)
        # Copy all files from submission_dir into base_dir/submission/
        for item in os.listdir(src):
            s = os.path.join(src, item)
            d = os.path.join(submission_dest, item)
            if os.path.isfile(s):
                shutil.copy2(s, d)
            elif os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
        print(f"\nCopied submission from: {src}")
        print(f"  Files: {os.listdir(submission_dest)}")
        print_section("RUNNING JUDGE")
    else:
        print_section("RUNNING JUDGE — no submission provided (expect FAIL)")

    # ------------------------------------------------------------------ judge
    try:
        result = module.judge(base_dir)
    except Exception as e:
        print(f"\nJudge raised an exception: {e}", file=sys.stderr)
        result = False

    verdict = "PASS ✓" if result else "FAIL ✗"
    print(f"\nResult: {verdict}\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an RL environment harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Dry run (verify the harness works, expect FAIL on empty submission):
  python runner.py envs/nan_debug.py --dry-run

  # Grade a real submission:
  python runner.py envs/lora.py -s ./my_submission/

  # Run all environments dry:
  for f in envs/*.py; do python runner.py "$f" --dry-run; done
""",
    )
    parser.add_argument("env", help="Path to env.py file")
    parser.add_argument(
        "-s", "--submission",
        metavar="DIR",
        help="Path to submission directory (files will be copied to /submission/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test the harness on an empty submission (expect FAIL)",
    )

    args = parser.parse_args()

    result = run_env(args.env, args.submission, args.dry_run)
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    main()
