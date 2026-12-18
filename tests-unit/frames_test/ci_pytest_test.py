"""Frames Engine: tools/frames/ci_pytest.py retries only a crash on an illegal CPU instruction."""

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


def fake_runs(monkeypatch, codes):
    calls = []

    def run(args, env=None):
        calls.append((env or {}).get("ONEDNN_MAX_CPU_ISA"))
        return codes[len(calls) - 1]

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
