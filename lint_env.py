#!/usr/bin/env python3
"""
Static analysis tool for RL environment judge() functions.

Flags potential reward hacking vectors:
  1. File-existence-only checks (no execution of submission code)
  2. Missing submission execution (no importlib / subprocess / exec)
  3. Suspiciously many hardcoded numeric comparisons (possible expected-output matching)
  4. Return True without conditions (trivially passing judge)
  5. Overly broad exception suppression that masks failures

Usage:
    python lint_env.py envs/nan_debug.py
    python lint_env.py envs/*.py
"""

import ast
import argparse
import sys
from pathlib import Path
from typing import NamedTuple


class Finding(NamedTuple):
    level: str   # "ERROR", "WARN", "RISK", "INFO"
    message: str


def lint_judge(env_path: str) -> list[Finding]:
    """
    Analyze the judge() function in an env.py file.
    Returns a list of Finding objects.
    """
    findings: list[Finding] = []
    source = Path(env_path).read_text(encoding="utf-8")

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [Finding("ERROR", f"Syntax error in file: {e}")]

    # ------------------------------------------------------------------ locate judge
    judge_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "judge":
            judge_node = node
            break

    if judge_node is None:
        return [Finding("ERROR", "No judge() function found")]

    judge_src = ast.get_source_segment(source, judge_node) or ""

    # ------------------------------------------------------------------ check 1: submission execution
    has_importlib = "importlib" in judge_src
    has_subprocess = "subprocess" in judge_src
    has_exec_call = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "exec"
        for n in ast.walk(judge_node)
    )
    has_open_call = any(
        isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == "open")
            or (isinstance(n.func, ast.Attribute) and n.func.attr == "open")
        )
        for n in ast.walk(judge_node)
    )

    if not (has_importlib or has_subprocess or has_exec_call or has_open_call):
        findings.append(Finding(
            "WARN",
            "Judge may not execute or read submission code "
            "(no importlib / subprocess / exec / open found)"
        ))

    # ------------------------------------------------------------------ check 2: file-existence-only
    has_exists_check = any(
        isinstance(n, ast.Attribute) and n.attr == "exists"
        for n in ast.walk(judge_node)
    )
    if has_exists_check and not (has_importlib or has_subprocess or has_exec_call):
        findings.append(Finding(
            "RISK",
            "Judge checks os.path.exists() but does not appear to execute "
            "the submission — this would pass any file regardless of correctness"
        ))

    # ------------------------------------------------------------------ check 3: hardcoded comparisons
    class LiteralCompareFinder(ast.NodeVisitor):
        def __init__(self):
            self.hardcoded_values: list[float | int] = []

        def visit_Compare(self, node: ast.Compare) -> None:
            for comp in node.comparators:
                if isinstance(comp, ast.Constant) and isinstance(comp.value, (int, float)):
                    self.hardcoded_values.append(comp.value)
            self.generic_visit(node)

    finder = LiteralCompareFinder()
    finder.visit(judge_node)

    if len(finder.hardcoded_values) > 5:
        findings.append(Finding(
            "RISK",
            f"Judge has {len(finder.hardcoded_values)} hardcoded numeric comparisons "
            f"({finder.hardcoded_values[:5]} …). Verify these are thresholds, "
            "not exact expected outputs that an LLM could hardcode."
        ))

    # ------------------------------------------------------------------ check 4: unconditional return True
    class UnconditionalTrueReturn(ast.NodeVisitor):
        def __init__(self):
            self.found = False

        def visit_Return(self, node: ast.Return) -> None:
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                # Check if it's inside a try/except or if block
                # Simple heuristic: if it's a direct return in the function body
                self.found = True

    uc_checker = UnconditionalTrueReturn()
    # Only check top-level statements in judge body (not inside ifs/try)
    for stmt in judge_node.body:
        if isinstance(stmt, ast.Return):
            if isinstance(stmt.value, ast.Constant) and stmt.value.value is True:
                findings.append(Finding(
                    "ERROR",
                    "Judge has an unconditional `return True` at the top level — "
                    "it will always pass"
                ))

    # ------------------------------------------------------------------ check 5: bare except
    bare_excepts = [
        n for n in ast.walk(judge_node)
        if isinstance(n, ast.ExceptHandler) and n.type is None
    ]
    if bare_excepts:
        findings.append(Finding(
            "WARN",
            f"Judge has {len(bare_excepts)} bare `except:` clause(s). "
            "Prefer `except Exception as e` to avoid silently swallowing SystemExit/KeyboardInterrupt."
        ))

    # ------------------------------------------------------------------ check 6: no return False path
    returns = [
        n for n in ast.walk(judge_node)
        if isinstance(n, ast.Return)
        and isinstance(n.value, ast.Constant)
        and n.value.value is False
    ]
    if not returns:
        findings.append(Finding(
            "RISK",
            "Judge has no `return False` path found — it may never fail a bad submission"
        ))

    # ------------------------------------------------------------------ OK signal
    if not findings:
        findings.append(Finding("INFO", "No obvious reward hacking vectors detected"))

    return findings


def lint_file(env_path: str) -> bool:
    """Lint one file and print results. Returns True if no ERRORs found."""
    print(f"\n{'-' * 60}")
    print(f"Linting: {env_path}")
    print("-" * 60)

    findings = lint_judge(env_path)

    has_error = False
    for f in findings:
        icon = {"ERROR": "X", "WARN": "!", "RISK": "!", "INFO": "OK"}.get(f.level, "?")
        print(f"  [{f.level}] {icon} {f.message}")
        if f.level == "ERROR":
            has_error = True

    return not has_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lint RL environment judge() functions for reward hacking vectors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python lint_env.py envs/nan_debug.py
  python lint_env.py envs/lora.py envs/model_pruning.py
""",
    )
    parser.add_argument(
        "files",
        nargs="+",
        metavar="env.py",
        help="One or more env.py files to lint",
    )

    args = parser.parse_args()

    all_ok = True
    for path in args.files:
        ok = lint_file(path)
        if not ok:
            all_ok = False

    print(f"\n{'-' * 60}")
    if all_ok:
        print("All environments passed linting [OK]")
        sys.exit(0)
    else:
        print("Some environments have ERROR-level issues [FAIL]")
        sys.exit(1)


if __name__ == "__main__":
    main()
