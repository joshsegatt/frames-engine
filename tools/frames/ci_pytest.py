"""Run pytest for the Frames Engine CI.

Some GitHub runners report CPU instructions (AVX-512 bf16) that their virtual machine does not allow, and oneDNN,
which PyTorch uses for bfloat16 math on the CPU, then crashes the whole run with an illegal instruction
(seen in tests-unit/comfy_quant/test_mixed_precision.py on windows-2022). FramesUI never runs that math on the CPU.
Only that crash is retried, once, with oneDNN held to AVX2: a failing test fails the run as before.

Usage: python tools/frames/ci_pytest.py [pytest arguments...]
"""

import os
import platform
import signal
import subprocess
import sys

# How an illegal instruction ends a child process: STATUS_ILLEGAL_INSTRUCTION on Windows, SIGILL elsewhere.
ILLEGAL_INSTRUCTION = {0xC000001D, 0xC000001D - (1 << 32), -signal.SIGILL, 128 + signal.SIGILL}


def crashed_on_cpu(code):
    return code in ILLEGAL_INSTRUCTION


def run(args, env=None):
    return subprocess.run([sys.executable, "-m", "pytest", *args], env=env).returncode


def main(args):
    code = run(args)
    if not crashed_on_cpu(code):
        return code
    print(f"\n::warning::pytest crashed with an illegal CPU instruction on {platform.processor() or 'this CPU'}; running again with ONEDNN_MAX_CPU_ISA=AVX2.", flush=True)
    code = run(args, {**os.environ, "ONEDNN_MAX_CPU_ISA": "AVX2"})
    return 1 if crashed_on_cpu(code) else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
