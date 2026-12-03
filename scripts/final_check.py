import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    details: str = ""


def parse_requirements(path: Path) -> List[Tuple[str, str | None]]:
    reqs: List[Tuple[str, str | None]] = []
    if not path.exists():
        return reqs
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:>=\s*([0-9.]+))?", line)
        if match:
            reqs.append((match.group(1), match.group(2)))
    return reqs


def child_environment() -> dict:
    env = os.environ.copy()
    env["GROQ_API_KEY"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    return env


def run(command: List[str], timeout: int = 240) -> Tuple[int, str, float]:
    start = time.monotonic()
    proc = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=child_environment(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = round(time.monotonic() - start, 2)
    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return proc.returncode, combined.strip(), elapsed


def check_python() -> CheckResult:
    ok = sys.version_info >= (3, 11)
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return CheckResult(
        name="Python version",
        passed=ok,
        summary=f"Python {ver} ({'OK' if ok else 'requires 3.11+'})",
    )


def check_dependencies() -> CheckResult:
    req_path = PROJECT_ROOT / "requirements.txt"
    reqs = parse_requirements(req_path)
    missing: List[str] = []
    for pkg_name, _min_ver in reqs:
        import_name = pkg_name.replace("-", "_").lower()
        aliases = {
            "python_dotenv": "dotenv",
            "pypdf": "pypdf",
            "sentence_transformers": "sentence_transformers",
        }
        mod_name = aliases.get(import_name, import_name)
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pkg_name)

    if missing:
        return CheckResult(
            name="Dependencies",
            passed=False,
            summary=f"Missing packages: {', '.join(missing)}",
        )
    return CheckResult(
        name="Dependencies",
        passed=True,
        summary=f"{len(reqs)} requirement entries importable",
    )


def check_unit_tests() -> CheckResult:
    code, out, dur = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"])
    return CheckResult(
        name="Unit tests",
        passed=(code == 0),
        summary=f"exit={code} in {dur}s",
        details=out,
    )


def check_evaluation() -> CheckResult:
    code, out, dur = run([sys.executable, "scripts/run_evaluation.py", "--no-json"])
    return CheckResult(
        name="Offline evaluation",
        passed=(code == 0),
        summary=f"exit={code} in {dur}s",
        details=out,
    )


def check_end_to_end() -> CheckResult:
    code, out, dur = run([sys.executable, "-m", "unittest", "tests.test_end_to_end", "-v"])
    return CheckResult(
        name="End-to-end test",
        passed=(code == 0),
        summary=f"exit={code} in {dur}s",
        details=out,
    )


CHECKS: List[Tuple[str, Callable[[], CheckResult], bool]] = [
    ("Python version", check_python, False),
    ("Dependencies", check_dependencies, False),
    ("Unit tests", check_unit_tests, True),
    ("Offline evaluation", check_evaluation, True),
    ("End-to-end test", check_end_to_end, True),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 offline verification checks.")
    parser.add_argument("--verbose", action="store_true", help="Show detailed command outputs.")
    args = parser.parse_args(argv)

    deps_ok = True
    results: List[CheckResult] = []
    for name, fn, needs_deps in CHECKS:
        if needs_deps and not deps_ok:
            results.append(CheckResult(name=name, passed=False, summary="Skipped (missing dependencies)"))
            continue
        res = fn()
        results.append(res)
        if name == "Dependencies" and not res.passed:
            deps_ok = False

    print("=== Mini ClassBuild Stage 3 Final Check ===")
    all_passed = True
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.name}: {r.summary}")
        if not r.passed:
            all_passed = False
        if args.verbose and r.details:
            print(r.details)

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
