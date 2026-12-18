"""Run pytest for the Frames Engine CI.

Some GitHub runners report CPU instructions (AVX-512 bf16) that their virtual machine does not allow, and oneDNN,
which PyTorch uses for bfloat16 math on the CPU, then crashes the whole run with an illegal instruction
(seen in tests-unit/comfy_quant/test_mixed_precision.py on windows-2022). FramesUI never runs that math on the CPU.
Only that crash is retried, once, with oneDNN held to AVX2: a failing test fails the run as before.

The run is also checked against pytest's JUnit XML report, and its counts and failed tests (with the first line
of each reason) are printed here. Test files that import main.py in the pytest process
(tests-unit/app_test/test_db_assets_off.py, test_db_startup_failures.py) make the rest of pytest's own output
disappear: from then on a failing test shows only as an F, with no name, reason or summary, locally and on the
runners (the exit code stays right). And a run that exits 0 with failures in the report, an empty report or no
report at all fails.

Usage: python tools/frames/ci_pytest.py [pytest arguments...]
"""

import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree

# How an illegal instruction ends a child process: STATUS_ILLEGAL_INSTRUCTION on Windows, SIGILL elsewhere.
ILLEGAL_INSTRUCTION = {0xC000001D, 0xC000001D - (1 << 32), -signal.SIGILL, 128 + signal.SIGILL}
SHOW_FAILED = 50


def crashed_on_cpu(code):
    return code in ILLEGAL_INSTRUCTION


def run(args, env=None):
    return subprocess.run([sys.executable, "-m", "pytest", *args], env=env).returncode


def read_report(path):
    """Counts and failed test ids from a JUnit XML report, or None when there is no readable report."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        return None
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    failed = []
    for suite in suites:
        for case in suite.iter("testcase"):
            problem = case.find("failure") if case.find("failure") is not None else case.find("error")
            if problem is not None:
                reason = (problem.get("message") or problem.text or "").strip().splitlines()
                name = f"{case.get('classname', '')}::{case.get('name', '')}"
                failed.append(f"{name}: {reason[0][:200]}" if reason else name)
    return {**counts, "failed": failed}


def check(code, report):
    """The exit code the CI step should end with, and the lines to print about the run."""
    if report is None:
        return (code or 1), [f"pytest exited with {code} and wrote no readable JUnit report."]
    lines = [f"pytest exited with {code}: {report['tests']} tests, {report['failures']} failed, {report['errors']} errors, {report['skipped']} skipped."]
    lines += [f"  failed: {name}" for name in report["failed"][:SHOW_FAILED]]
    if len(report["failed"]) > SHOW_FAILED:
        lines.append(f"  ... and {len(report['failed']) - SHOW_FAILED} more")
    if code == 0 and (report["failures"] or report["errors"] or report["failed"]):
        lines.append("pytest exited with 0 but the report has failures: failing the run.")
        return 1, lines
    if code == 0 and report["tests"] == 0:
        lines.append("pytest exited with 0 but the report has no tests: failing the run.")
        return 1, lines
    return code, lines


def main(args):
    folder = tempfile.mkdtemp(prefix="frames-ci-")
    report = os.path.join(folder, "report.xml")
    args = [*args, f"--junitxml={report}"]
    try:
        code = run(args)
        if crashed_on_cpu(code):
            print(f"\n::warning::pytest crashed with an illegal CPU instruction on {platform.processor() or 'this CPU'}; running again with ONEDNN_MAX_CPU_ISA=AVX2.", flush=True)
            if os.path.exists(report):
                os.remove(report)
            code = run(args, {**os.environ, "ONEDNN_MAX_CPU_ISA": "AVX2"})
            if crashed_on_cpu(code):
                print("pytest crashed again with an illegal CPU instruction.", flush=True)
                return 1
        code, lines = check(code, read_report(report))
        print("\n" + "\n".join(lines), flush=True)
        return code
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
