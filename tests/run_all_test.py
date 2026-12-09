"""
Run every test category under ``tests/`` and print how many passed vs failed.

- **unit**: ``pytest tests/unit`` (single run; summary line shows pass/fail counts).
- **integration**: ``pytest tests/integration`` if that directory exists; otherwise skipped.

The scripts in ``tests/regression`` are not run here: they are started by hand (the CIFAR-10 growth
check takes hours; see its docstring).

Usage (from repo root)::

    python tests/run_all_test.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS = REPO_ROOT / "tests"
UNIT_DIR = TESTS / "unit"
INTEGRATION_DIR = TESTS / "integration"


def _agg_env() -> dict[str, str]:
    """Non-interactive matplotlib; no GUI ``plt.show`` blocking."""
    return {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    }


def run_pytest(target: Path, label: str) -> tuple[int, str, list[str]]:
    """Run pytest on ``target`` (file or dir).

    Returns ``(exit_code, summary_line, failed_test_ids)``.

    ``failed_test_ids`` is parsed from pytest's short summary section
    (lines starting with ``FAILED``/``ERROR``) so callers can list the
    individual failing tests by name.
    """
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(target.relative_to(REPO_ROOT)),
        "-q",
        "--tb=line",
        "-rfE",
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=_agg_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )

    stdout_lines = proc.stdout.splitlines() if proc.stdout else []

    failed_tests: list[str] = []
    for raw in stdout_lines:
        line = raw.strip()
        m = re.match(r"^(?:FAILED|ERROR)\s+(\S+)", line)
        if m:
            failed_tests.append(m.group(1))

    tail = ""
    for raw in reversed(stdout_lines):
        candidate = raw.strip()
        if re.search(r"\b(passed|failed|error|skipped|deselected|no tests ran)\b", candidate, re.I):
            tail = candidate
            break
    if not tail and stdout_lines:
        tail = stdout_lines[-1].strip()
    if proc.returncode != 0 and proc.stderr:
        tail = (tail + "\n" + proc.stderr.strip()).strip()

    return proc.returncode, tail or f"exit {proc.returncode}", failed_tests


def parse_pytest_summary_line(line: str) -> str:
    """Keep pytest's own short summary if it looks like a result line."""
    line = line.strip()
    if re.search(r"\b(passed|failed|error|skipped|deselected)\b", line, re.I):
        return line
    return line


def main() -> int:
    print(f"Repo root: {REPO_ROOT}\n")

    overall_fail = 0

    # --- Unit ---
    print("=== UNIT (pytest tests/unit) ===")
    if not UNIT_DIR.is_dir():
        print("  [skip] tests/unit not found")
    else:
        code, tail, failed = run_pytest(UNIT_DIR, "unit")
        print(" ", parse_pytest_summary_line(tail))
        if code != 0:
            overall_fail += 1
            print(f"  [FAIL] pytest exit code {code}")
            if failed:
                print("  Failed tests:")
                for node_id in failed:
                    print(f"    - {node_id}")

    # --- Integration ---
    print("\n=== INTEGRATION (pytest tests/integration) ===")
    if not INTEGRATION_DIR.is_dir():
        print("  [skip] tests/integration not present")
    else:
        code, tail, failed = run_pytest(INTEGRATION_DIR, "integration")
        print(" ", parse_pytest_summary_line(tail))
        if code != 0:
            overall_fail += 1
            print(f"  [FAIL] pytest exit code {code}")
            if failed:
                print("  Failed tests:")
                for node_id in failed:
                    print(f"    - {node_id}")

    print("\n=== DONE ===")
    if overall_fail:
        print(f"Overall: {overall_fail} group(s) failed (see above).")
        return 1
    print("Overall: all executed groups passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
