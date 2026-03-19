#!/usr/bin/env python3
"""
CLI tool: Generate RL training environment scaffolds using Claude.

Usage:
    python gen_env.py "implement LoRA from scratch"
    python gen_env.py "debug NaN loss" -o envs/my_env.py
    python gen_env.py "hyperparameter sweep" -o envs/hp_sweep.py --verbose
"""

import argparse
import os
import re
import sys
from pathlib import Path

import anthropic

SKILL_PATH = Path(__file__).parent / "skill.md"


def load_skill_prompt() -> str:
    """Load skill.md as system prompt, stripping the YAML frontmatter."""
    with open(SKILL_PATH) as f:
        content = f.read()
    if content.startswith("---"):
        end_idx = content.index("---", 3) + 3
        content = content[end_idx:].strip()
    return content


def extract_env_py(response_text: str) -> str | None:
    """
    Extract the env.py scaffold from Claude's response.
    Looks for a ```python block that contains setup_environment or PROMPT.
    Falls back to the largest Python block.
    """
    pattern = r"```python\n(.*?)```"
    matches = re.findall(pattern, response_text, re.DOTALL)
    if not matches:
        return None

    # Prefer blocks that look like env.py scaffolds
    for block in matches:
        if "setup_environment" in block and "judge" in block and "PROMPT" in block:
            return block

    # Fall back to largest block
    return max(matches, key=len)


def generate_env(topic: str, output: str | None = None, verbose: bool = False) -> str:
    """
    Generate a complete RL environment for the given AI/ML topic.

    Returns the full Claude response text.
    """
    client = anthropic.Anthropic()
    system_prompt = load_skill_prompt()

    user_message = f"""Design a complete RL training environment for the following AI/ML task:

**Topic:** {topic}

Follow all steps in the workflow:
1. Clarify what the LLM must produce and how correctness is verified
2. Write a precise, unambiguous prompt (all file paths, function signatures, output formats)
3. Design the judge (Python function, binary pass/fail, no false positives)
4. Specify minimal tools
5. Specify data fixtures
6. Output the full environment spec in the required format
7. Generate the complete, runnable `env.py` scaffold

Make the env.py complete and runnable with `python env.py`.
Challenge frontier models — add secondary evaluation if the primary is too easy.
"""

    print(f"[gen_env] Generating environment: {topic!r}", file=sys.stderr)

    full_response = ""

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=8192,
        thinking={"type": "adaptive"},
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            if verbose:
                print(text, end="", flush=True)
            full_response += text

    if verbose:
        print("\n", file=sys.stderr)

    env_code = extract_env_py(full_response)

    if env_code is None:
        print(
            "[gen_env] Warning: no env.py scaffold found in response. "
            "Writing full response instead.",
            file=sys.stderr,
        )
        env_code = full_response

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(env_code)
        print(f"[gen_env] Written to: {out_path}", file=sys.stderr)
    else:
        print(env_code)

    return full_response


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate RL training environments for LLM fine-tuning via Claude",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python gen_env.py "implement LoRA from scratch"
  python gen_env.py "debug NaN gradient explosion" -o envs/nan_debug2.py
  python gen_env.py "convert PyTorch model to TorchScript" -o envs/torchscript.py -v
""",
    )
    parser.add_argument("topic", help="AI/ML task topic for the environment")
    parser.add_argument(
        "-o", "--output",
        metavar="FILE",
        help="Output file path for env.py (default: print to stdout)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Stream Claude's full response to stderr while generating",
    )

    args = parser.parse_args()

    if not SKILL_PATH.exists():
        print(f"Error: skill.md not found at {SKILL_PATH}", file=sys.stderr)
        sys.exit(1)

    generate_env(args.topic, args.output, args.verbose)


if __name__ == "__main__":
    main()
