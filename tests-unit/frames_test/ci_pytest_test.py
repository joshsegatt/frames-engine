"""Frames Engine: tools/frames/ci_pytest.py retries only a crash on an illegal CPU instruction, and checks pytest's JUnit report."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "frames"))
import ci_pytest  # noqa: E402


def child_code(source, env=None):
    """The exit code a real child process gets when it runs source."""
    return subprocess.run([sys.executable, "-c", source], env=env).returncode


# A real illegal instruction (ud2) in a native thread, so the process dies the way the CI run did.
# On Windows ctypes would turn a crash inside its own call into an OSError, hence the thread.
ILLEGAL = """
import ctypes, os, signal, sys, time
if sys.platform != "win32":
    os.kill(os.getpid(), signal.SIGILL)
k = ctypes.windll.kernel32
k.VirtualAlloc.restype = ctypes.c_void_p
k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k.CreateThread.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
code = k.VirtualAlloc(None, 4096, 0x3000, 0x40)
ctypes.memmove(code, b"\\x0f\\x0b", 2)
k.CreateThread(None, 0, code, None, 0, None)
time.sleep(10)
"""


def test_a_real_illegal_instruction_crash_is_recognised():
    assert ci_pytest.crashed_on_cpu(child_code(ILLEGAL))


@pytest.mark.parametrize("code", [0, 1, 2, 4, 5, -signal.SIGSEGV, 0xC0000005])
def test_test_failures_and_other_crashes_are_not(code):
    assert not ci_pytest.crashed_on_cpu(code)


def write_report(path, tests=1, failures=0, errors=0, skipped=0, failed=()):
    cases = "".join(f'<testcase classname="t" name="{name}"><failure message="x"/></testcase>' for name in failed)
    Path(path).write_text(f'<testsuites><testsuite name="pytest" tests="{tests}" failures="{failures}" errors="{errors}" skipped="{skipped}">{cases}</testsuite></testsuites>', encoding="utf-8")


def report_path(args):
    return next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))


def fake_runs(monkeypatch, codes, report=None):
    """pytest stand-ins: each returns the next code and, unless it crashed, writes the report pytest would."""
    calls = []

    def run(args, env=None):
        calls.append((env or {}).get("ONEDNN_MAX_CPU_ISA"))
        code = codes[len(calls) - 1]
        if not ci_pytest.crashed_on_cpu(code):
            write_report(report_path(args), **(report or {"failures": 1 if code == 1 else 0, "failed": ["bad"] if code == 1 else ()}))
        return code

    monkeypatch.setattr(ci_pytest, "run", run)
    return calls


def test_a_failing_test_is_not_run_again(monkeypatch):
    calls = fake_runs(monkeypatch, [1])
    assert ci_pytest.main(["tests-unit"]) == 1
    assert calls == [None]


def test_the_crash_runs_again_held_to_avx2(monkeypatch):
    calls = fake_runs(monkeypatch, [0xC000001D, 0])
    assert ci_pytest.main(["tests-unit"]) == 0
    assert calls == [None, "AVX2"]


def test_a_test_failing_on_the_second_run_still_fails(monkeypatch):
    fake_runs(monkeypatch, [0xC000001D, 1])
    assert ci_pytest.main(["tests-unit"]) == 1


def test_crashing_again_fails_with_a_plain_error(monkeypatch):
    calls = fake_runs(monkeypatch, [0xC000001D, 0xC000001D])
    assert ci_pytest.main(["tests-unit"]) == 1
    assert len(calls) == 2, "only one retry"


def test_the_real_runner_passes_pytest_arguments_and_exit_code(tmp_path):
    (tmp_path / "test_one.py").write_text("def test_ok():\n    assert True\n\ndef test_bad():\n    assert False\n", encoding="utf-8")
    script = Path(ci_pytest.__file__)
    ok = subprocess.run([sys.executable, str(script), str(tmp_path / "test_one.py"), "-k", "ok", "-q", "-p", "no:cacheprovider"], env={**os.environ}, capture_output=True, text=True)
    bad = subprocess.run([sys.executable, str(script), str(tmp_path / "test_one.py"), "-q", "-p", "no:cacheprovider"], env={**os.environ}, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout
    assert bad.returncode == 1, bad.stdout


def test_end_to_end_a_run_that_crashes_like_onednn_passes_on_the_second_run(tmp_path):
    # Like the CI run: the crash happens only while oneDNN may use AVX-512 bf16.
    body = "import os\n\ndef test_bf16_matmul():\n    if os.environ.get('ONEDNN_MAX_CPU_ISA') != 'AVX2':\n        exec(" + repr(ILLEGAL) + ")\n"
    (tmp_path / "test_crash.py").write_text(body, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "ONEDNN_MAX_CPU_ISA"}
    result = subprocess.run([sys.executable, ci_pytest.__file__, str(tmp_path / "test_crash.py"), "-q", "-p", "no:cacheprovider"], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "illegal CPU instruction" in result.stdout
    assert "1 passed" in result.stdout


def test_exit_0_with_failures_in_the_report_fails(monkeypatch, capsys):
    fake_runs(monkeypatch, [0], {"tests": 3, "failures": 1, "failed": ["test_x"]})
    assert ci_pytest.main(["tests-unit"]) == 1
    out = capsys.readouterr().out
    assert "failed: t::test_x: x" in out and "has failures" in out


def test_exit_0_with_errors_in_the_report_fails(monkeypatch):
    fake_runs(monkeypatch, [0], {"tests": 3, "errors": 1})
    assert ci_pytest.main(["tests-unit"]) == 1


def test_exit_0_without_a_report_fails(monkeypatch, capsys):
    monkeypatch.setattr(ci_pytest, "run", lambda args, env=None: 0)
    assert ci_pytest.main(["tests-unit"]) == 1
    assert "no readable JUnit report" in capsys.readouterr().out


def test_exit_0_with_a_broken_report_fails(monkeypatch):
    def run(args, env=None):
        Path(report_path(args)).write_text("<testsuites><testsuite", encoding="utf-8")
        return 0

    monkeypatch.setattr(ci_pytest, "run", run)
    assert ci_pytest.main(["tests-unit"]) == 1


def test_exit_0_with_no_tests_in_the_report_fails(monkeypatch):
    fake_runs(monkeypatch, [0], {"tests": 0})
    assert ci_pytest.main(["tests-unit"]) == 1


def test_a_clean_report_passes_and_prints_the_counts(monkeypatch, capsys):
    fake_runs(monkeypatch, [0], {"tests": 4032, "skipped": 101})
    assert ci_pytest.main(["tests-unit"]) == 0
    assert "4032 tests, 0 failed, 0 errors, 101 skipped" in capsys.readouterr().out


def test_other_exit_codes_pass_through_even_without_a_report(monkeypatch):
    monkeypatch.setattr(ci_pytest, "run", lambda args, env=None: 4)
    assert ci_pytest.main(["tests-unit"]) == 4


def test_the_report_of_the_crashed_run_is_not_used(monkeypatch):
    # The crashed run left a report with a failure; the second run writes a clean one.
    reports = iter([{"tests": 2, "failures": 1, "failed": ["half"]}, {"tests": 2}])

    def run(args, env=None):
        write_report(report_path(args), **next(reports))
        return 0xC000001D if env is None else 0

    monkeypatch.setattr(ci_pytest, "run", run)
    assert ci_pytest.main(["tests-unit"]) == 0


def test_a_long_list_of_failures_is_cut(monkeypatch, capsys):
    names = [f"t{i}" for i in range(ci_pytest.SHOW_FAILED + 5)]
    fake_runs(monkeypatch, [1], {"tests": len(names), "failures": len(names), "failed": names})
    assert ci_pytest.main(["tests-unit"]) == 1
    out = capsys.readouterr().out
    assert out.count("  failed: ") == ci_pytest.SHOW_FAILED and "and 5 more" in out


def test_end_to_end_failures_swallowed_into_exit_0_fail_the_run(tmp_path):
    # The danger the report guards against: a test fails, then something ends pytest with 0 before its summary.
    (tmp_path / "conftest.py").write_text("import os\n\ndef pytest_unconfigure(config):\n    os._exit(0)\n", encoding="utf-8")
    (tmp_path / "test_two.py").write_text("def test_ok():\n    pass\n\ndef test_bad():\n    assert False\n", encoding="utf-8")
    plain = subprocess.run([sys.executable, "-m", "pytest", str(tmp_path), "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, timeout=120)
    assert plain.returncode == 0, "pytest alone reports success here: " + plain.stdout
    result = subprocess.run([sys.executable, ci_pytest.__file__, str(tmp_path), "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "2 tests, 1 failed" in result.stdout and "test_two::test_bad: assert False" in result.stdout


def test_a_clean_report_left_by_the_crashed_run_does_not_count(monkeypatch):
    # The crashed run wrote a clean report before dying; the second run exits 0 and writes none.
    def run(args, env=None):
        if env is None:
            write_report(report_path(args), tests=10)
            return 0xC000001D
        return 0

    monkeypatch.setattr(ci_pytest, "run", run)
    assert ci_pytest.main(["tests-unit"]) == 1
