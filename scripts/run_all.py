"""Run every lesson one after another (used by CI, also handy for you).

Usage:  uv run python scripts/run_all.py
It uses the FAKE offline model unless you set LLM_PROVIDER yourself.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    env = {
        **os.environ,
        "LLM_PROVIDER": os.environ.get("LLM_PROVIDER", "fake"),
        "AUTO_ANSWER": "yes",  # lesson 12 asks for approval; answer automatically
        "LEARN_PAUSE": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    failed = []
    for lesson in sorted((ROOT / "lessons").glob("[0-9]*.py")):
        print(f"\n##### Running {lesson.name} #####", flush=True)
        result = subprocess.run(
            [sys.executable, str(lesson)], env=env, cwd=ROOT, stdin=subprocess.DEVNULL, timeout=300
        )
        if result.returncode != 0:
            failed.append(lesson.name)

    print("\n##### Summary #####")
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("All lessons ran successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
