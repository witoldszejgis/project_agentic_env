"""
design_environment() — programmatic interface to the rl-env-designer skill.

Calls Claude with the full skill prompt and parses the structured response
into a dict with keys: title, difficulty, prompt, tools, fixtures, judge,
env_py, reward_hacking_note, raw_response.

Usage:
    from skill import design_environment
    env = design_environment("implement gradient checkpointing")
    print(env["prompt"])
    with open("my_env.py", "w") as f:
        f.write(env["env_py"])
"""

import re
import sys
from pathlib import Path
from typing import Any

import anthropic

SKILL_PATH = Path(__file__).parent / "skill.md"


def _load_skill_prompt() -> str:
    with open(SKILL_PATH) as f:
        content = f.read()
    if content.startswith("---"):
        end_idx = content.index("---", 3) + 3
        content = content[end_idx:].strip()
    return content


def _extract_section(text: str, header: str) -> str:
    """
    Extract the content following a markdown bold header like **Prompt** (what the LLM sees):.
    Returns the text up to the next **Section** marker or end of string.
    """
    # Match header with optional parenthetical
    pattern = rf"\*\*{re.escape(header)}[^*]*\*\*[:\s]*\n?(.*?)(?=\n\*\*|\Z)"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _extract_code_block(text: str, language: str = "python") -> str:
    """Extract the largest code block of the given language."""
    pattern = rf"```{language}\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if not matches:
        return ""
    return max(matches, key=len)


def _extract_env_py(text: str) -> str:
    """Find the env.py scaffold (largest Python block with setup_environment + judge)."""
    pattern = r"```python\n(.*?)```"
    blocks = re.findall(pattern, text, re.DOTALL)
    if not blocks:
        return ""
    # Prefer blocks that look like full env.py scaffolds
    for block in blocks:
        if "setup_environment" in block and "judge" in block and "PROMPT" in block:
            return block
    return max(blocks, key=len)


def _extract_title(text: str) -> str:
    match = re.search(r"\*\*ENVIRONMENT:\s*([^*]+)\*\*", text)
    if match:
        return match.group(1).strip()
    return ""


def _extract_difficulty(text: str) -> str:
    match = re.search(
        r"\*\*Difficulty\*\*[:\s]*(Easy|Medium|Hard|Expert)", text, re.IGNORECASE
    )
    if match:
        return match.group(1)
    return ""


def _extract_tools(text: str) -> list[str]:
    tools_section = _extract_section(text, "Tools")
    if not tools_section:
        return []
    # Extract backtick-quoted tool names
    return re.findall(r"`([^`]+)`", tools_section)


def _extract_reward_hacking_note(text: str) -> str:
    match = re.search(
        r"\*\*Reward hacking note\*\*[:\s]*(.*?)(?=\n---|\n\*\*|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return ""


def design_environment(topic: str, verbose: bool = False) -> dict[str, Any]:
    """
    Use Claude (claude-opus-4-6) to design a complete RL training environment
    for the given AI/ML topic.

    Returns a dict with keys:
        title              — environment name
        difficulty         — Easy / Medium / Hard / Expert
        prompt             — the prompt the LLM sees inside the VM
        tools              — list of required tool names
        fixtures           — description of data files
        judge              — the judge() Python source code
        env_py             — the complete runnable env.py scaffold
        reward_hacking_note — one-sentence risk note
        raw_response       — Claude's complete response text
    """
    client = anthropic.Anthropic()
    system_prompt = _load_skill_prompt()

    user_message = f"""Design a complete RL training environment for this AI/ML task:

**Topic:** {topic}

Follow all steps in the workflow and produce the full environment spec
plus the complete runnable env.py scaffold.
"""

    if verbose:
        print(f"[skill] Calling Claude for topic: {topic!r}", file=sys.stderr)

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

    return {
        "title": _extract_title(full_response),
        "difficulty": _extract_difficulty(full_response),
        "prompt": _extract_section(full_response, "Prompt"),
        "tools": _extract_tools(full_response),
        "fixtures": _extract_section(full_response, "Data fixtures"),
        "judge": _extract_code_block(full_response, "python"),
        "env_py": _extract_env_py(full_response),
        "reward_hacking_note": _extract_reward_hacking_note(full_response),
        "raw_response": full_response,
    }


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Design an RL environment via the Claude skill API"
    )
    parser.add_argument("topic", help="AI/ML task topic")
    parser.add_argument("-o", "--output", help="Write env.py to this file")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    result = design_environment(args.topic, verbose=args.verbose)

    print(f"\n{'=' * 60}")
    print(f"ENVIRONMENT: {result['title']}")
    print(f"Difficulty:  {result['difficulty']}")
    print(f"Tools:       {result['tools']}")
    print(f"{'=' * 60}")

    if result["env_py"]:
        if args.output:
            Path(args.output).write_text(result["env_py"])
            print(f"env.py written to: {args.output}")
        else:
            print("\n--- env.py scaffold ---")
            print(result["env_py"])
    else:
        print("Warning: could not extract env.py from response")
