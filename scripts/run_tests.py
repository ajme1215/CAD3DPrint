"""Run every test, several processes at once, and check that none was left out.

    python scripts/run_tests.py            all tests (a few minutes; plain ``pytest -v`` in one process takes about 45)
    python scripts/run_tests.py --jobs 4   fewer at once, for a computer with little memory

Start it with the Python of ``.venv``. The exit code is 0 only if every collected test passed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTEST = [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider"]
CHUNK = 60  # tests in one process: windows that tests leave open slow the next ones
ALONE = "test_sketch_solver_core"  # measures time, so nothing may run beside it


def _pytest(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([*PYTEST, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _collect() -> dict[str, list[str]]:
    """The tests of each file."""
    result = _pytest("--collect-only", "-q")
    files: dict[str, list[str]] = {}
    for line in result.stdout.splitlines():
        if line.startswith("tests/") and "::" in line:
            files.setdefault(line.split("::")[0], []).append(line)
    if result.returncode or not files:
        sys.exit("The tests could not be collected:\n" + (result.stdout + result.stderr)[-4000:])
    return files


def _run(tests: list[str], folder: str) -> tuple[int, str]:
    """(how many passed, the output if something else happened). The names go through a file: a Windows command line is too short for them."""
    with tempfile.NamedTemporaryFile("w", dir=folder, suffix=".txt", delete=False, encoding="utf-8", newline="\n") as names:
        names.write("\n".join(tests))
    result = _pytest("--tb=short", "@" + names.name)
    found = re.search(r"(\d+) passed", result.stdout)
    passed = int(found[1]) if found else 0
    return passed, "" if passed == len(tests) and not result.returncode else (result.stdout + result.stderr)[-6000:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run every test, several processes at once.")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    jobs = max(1, parser.parse_args().jobs)
    start = time.time()
    files = _collect()
    wanted = sum(len(tests) for tests in files.values())
    print(f"{wanted} tests in {len(files)} files, {jobs} at once ...", flush=True)
    chunks, alone = [], []
    for file, tests in files.items():
        parts = -(-len(tests) // CHUNK)
        (alone if ALONE in file else chunks).extend(tests[i::parts] for i in range(parts))
    with tempfile.TemporaryDirectory() as folder:
        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(lambda tests: _run(tests, folder), sorted(chunks, key=len, reverse=True)))
        results += [_run(tests, folder) for tests in alone]
    for _, problem in results:
        if problem:
            print("=" * 80 + "\n" + problem)
    passed = sum(count for count, _ in results)
    print(f"{passed} of {wanted} tests passed in {(time.time() - start) / 60:.1f} minutes.")
    return 0 if passed == wanted and not any(problem for _, problem in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
