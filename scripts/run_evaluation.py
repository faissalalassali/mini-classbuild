import argparse
import json
import socket
import sys
import unittest
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation_scenarios import SCENARIOS  # noqa: E402


@contextmanager
def block_network():
    orig_connect = socket.socket.connect
    orig_create_conn = socket.create_connection

    def _blocked_connect(self, *args, **kwargs):
        raise OSError("Network access is blocked during offline evaluation.")

    def _blocked_create_conn(*args, **kwargs):
        raise OSError("Network access is blocked during offline evaluation.")

    socket.socket.connect = _blocked_connect
    socket.create_connection = _blocked_create_conn
    try:
        yield
    finally:
        socket.socket.connect = orig_connect
        socket.create_connection = orig_create_conn


class RecordingResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.outcomes: Dict[str, tuple[str, str]] = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes[test.id()] = ("passed", "")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test.id()] = ("failed", str(err[1]))

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes[test.id()] = ("error", str(err[1]))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes[test.id()] = ("skipped", str(reason))


@dataclass
class ScenarioReport:
    number: int
    name: str
    category: str
    checks: str
    tests_passed: int
    tests_total: int
    passed: bool
    failures: List[str]


def short(test_id: str) -> str:
    return test_id.split(".")[-1]


def load_tests(test_ids: List[str]) -> tuple[unittest.TestSuite, List[str]]:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    missing: List[str] = []
    for tid in test_ids:
        try:
            loaded = loader.loadTestsFromName(tid)
            if loaded.countTestCases() == 0:
                missing.append(f"Missing test case: {tid}")
            else:
                suite.addTest(loaded)
        except Exception as exc:
            missing.append(f"Load error for {tid}: {exc}")
    return suite, missing


def evaluate() -> dict:
    all_ids: List[str] = []
    for sc in SCENARIOS:
        for tid in sc.tests:
            if tid not in all_ids:
                all_ids.append(tid)

    loader = unittest.TestLoader()
    suites_by_id: Dict[str, unittest.TestSuite] = {}
    missing_errors: List[str] = []
    for tid in all_ids:
        try:
            loaded = loader.loadTestsFromName(tid)
            if loaded.countTestCases() == 0:
                missing_errors.append(f"Missing test case: {tid}")
            else:
                suites_by_id[tid] = loaded
        except Exception as exc:
            missing_errors.append(f"Load error for {tid}: {exc}")

    result = RecordingResult()
    with block_network():
        for loaded_suite in suites_by_id.values():
            loaded_suite.run(result)

    scenario_reports: List[ScenarioReport] = []
    passed_scenarios = 0
    for sc in SCENARIOS:
        passed_count = 0
        fails: List[str] = []
        for tid in sc.tests:
            status, reason = result.outcomes.get(tid, ("missing", "Test did not execute"))
            if status == "passed":
                passed_count += 1
            else:
                fails.append(f"{short(tid)} ({status}): {reason}")
        is_passed = (passed_count == len(sc.tests)) and (len(sc.tests) > 0)
        if is_passed:
            passed_scenarios += 1
        scenario_reports.append(
            ScenarioReport(
                number=sc.number,
                name=sc.name,
                category=sc.category,
                checks=sc.checks,
                tests_passed=passed_count,
                tests_total=len(sc.tests),
                passed=is_passed,
                failures=fails,
            )
        )

    total_scenarios = len(scenario_reports)
    pass_percentage = round((passed_scenarios / total_scenarios) * 100, 2) if total_scenarios else 0.0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": total_scenarios,
        "passed_scenarios": passed_scenarios,
        "failed_scenarios": total_scenarios - passed_scenarios,
        "pass_percentage": pass_percentage,
        "load_errors": missing_errors,
        "scenarios": [asdict(r) for r in scenario_reports],
    }


def print_report(report: dict) -> None:
    print(
        f"Evaluation Summary: {report['passed_scenarios']}/{report['total_scenarios']} "
        f"scenarios passed ({report['pass_percentage']}%)"
    )
    for sc in report["scenarios"]:
        mark = "PASS" if sc["passed"] else "FAIL"
        print(
            f"  [{mark}] #{sc['number']} [{sc['category']}] {sc['name']} "
            f"({sc['tests_passed']}/{sc['tests_total']})"
        )
        for err in sc["failures"]:
            print(f"       - {err}")
    for err in report.get("load_errors", []):
        print(f"  [LOAD ERR] {err}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run offline evaluation scenarios.")
    parser.add_argument("--no-json", action="store_true", help="Do not write JSON report files.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "evaluation_results"),
        help="Directory for JSON report output.",
    )
    args = parser.parse_args(argv)

    report = evaluate()
    print_report(report)

    if not args.no_json:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ts_path = out_dir / f"evaluation-{stamp}.json"
        latest_path = out_dir / "latest.json"
        serialized = json.dumps(report, indent=2)
        ts_path.write_text(serialized, encoding="utf-8")
        latest_path.write_text(serialized, encoding="utf-8")

    return 0 if report["failed_scenarios"] == 0 and not report["load_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
