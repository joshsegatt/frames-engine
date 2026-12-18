"""Frames Engine equality test: the same requests, with the same seeds, on upstream ComfyUI and on Frames Engine at the same base.

Each engine is started fresh for each run (ComfyUI caches identical requests, which would hide real differences), runs every case in
`cases/`, and the results (images, video frames, text) are decoded and compared. Upstream runs twice first: GPUs are not always
bit-exact, so the difference between two upstream runs is the noise floor. Frames Engine may not differ from upstream by more than
that.

Run it with the Python environment that has the engine requirements (the one FramesUI installs), on a computer with a GPU and the
models the cases use:

    python tools/frames/equality.py --base C:/Frames/engine --candidate . --data C:/Frames/data

Exit code: 0 when every case matches, 1 otherwise. The report goes to tools/frames/out/report.json.
"""

import argparse
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
VIDEO = (".mp4", ".webm", ".mov", ".mkv")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


class Engine:
    """One engine process, started from a code folder with the given data folder, outputs in a throwaway folder."""

    def __init__(self, label, code, python, data, inputs, extra, block=()):
        self.label = label
        self.code = Path(code).resolve()
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.out = Path(tempfile.mkdtemp(prefix=f"frames-equality-{label}-"))
        self.log = open(self.out / "engine.log", "w", encoding="utf-8")
        args = [python, "main.py", "--port", str(self.port), "--base-directory", str(data), "--output-directory", str(self.out / "output"),
                "--temp-directory", str(self.out), "--input-directory", str(inputs), "--disable-auto-launch", "--disable-all-custom-nodes", "--preview-method", "none", *extra]
        if block:
            # Start as if these packages were not installed (the way Frames Engine ships), in the same Python environment.
            starter = "import runpy, sys\nfor name in %r:\n    sys.modules[name] = None\nsys.argv = %r\nrunpy.run_path('main.py', run_name='__main__')" % (tuple(block), args[1:])
            args = [python, "-c", starter]
        self.proc = subprocess.Popen(args, cwd=self.code, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError(f"{label}: the engine stopped while starting; see {self.out / 'engine.log'}")
            try:
                get(f"{self.url}/system_stats")
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError(f"{label}: the engine did not start in 5 minutes")

    def run(self, graph, timeout=1800):
        prompt_id = post(f"{self.url}/prompt", {"prompt": graph, "client_id": str(uuid.uuid4())})["prompt_id"]
        end = time.time() + timeout
        while time.time() < end:
            history = json.loads(get(f"{self.url}/history/{prompt_id}"))
            if prompt_id in history:
                item = history[prompt_id]
                status = item.get("status", {})
                if status.get("status_str") == "error":
                    messages = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                    raise RuntimeError(messages[0][1].get("exception_message", "execution error") if messages else "execution error")
                if status.get("completed", True):
                    return item.get("outputs", {})
            time.sleep(1)
        raise RuntimeError("timed out")

    def results(self, outputs):
        """Every output, decoded and in a stable order: images and video frames as arrays, text as strings."""
        found = []
        for node in sorted(outputs, key=str):
            for key, items in sorted(outputs[node].items()):
                if key == "text":
                    found += [(f"{node}/text/{i}", str(t)) for i, t in enumerate(items)]
                    continue
                if not isinstance(items, list):
                    continue
                for i, f in enumerate(items):
                    if not isinstance(f, dict) or "filename" not in f:
                        continue
                    query = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
                    found.append((f"{node}/{key}/{i}", decode(f["filename"], get(f"{self.url}/view?{query}"))))
        return found

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()
        shutil.rmtree(self.out, ignore_errors=True)


def decode(name, data):
    if name.lower().endswith(VIDEO):
        import av

        with av.open(io.BytesIO(data)) as box:
            return np.stack([frame.to_ndarray(format="rgb24") for frame in box.decode(video=0)])
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))


def difference(a, b):
    """(mean, max) absolute difference in 0-255 steps; inf when the shapes or the text differ."""
    if isinstance(a, str) or isinstance(b, str):
        return (0.0, 0.0) if a == b else (float("inf"), float("inf"))
    if a.shape != b.shape:
        return (float("inf"), float("inf"))
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return (float(d.mean()), float(d.max()))


def run_all(label, code, args, cases, block=()):
    engine = Engine(label, code, args.python, args.data, args.inputs, args.engine_args, block)
    got = {}
    try:
        if block:
            # Proof that the engine really runs without them: the Frames Engine page answers instead of the ComfyUI interface.
            page = get(f"{engine.url}/").decode("utf-8", "replace")
            if "Frames Engine is running" not in page:
                raise RuntimeError(f"{label}: started with {', '.join(block)} blocked, but the Frames Engine page did not answer")
            print(f"  {label:<10} started without {', '.join(block)}: the Frames Engine page answers", flush=True)
        for name, graph in cases.items():
            started = time.time()
            try:
                got[name] = engine.results(engine.run(graph))
                print(f"  {label:<10} {name:<28} {time.time() - started:6.1f} s, {len(got[name])} outputs", flush=True)
            except Exception as err:  # noqa: BLE001 - the report keeps the reason
                got[name] = f"error: {err}"
                print(f"  {label:<10} {name:<28} FAILED: {err}", flush=True)
    finally:
        engine.stop()
    return got


def compare(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return None if a == b else (float("inf"), float("inf"))
    if [k for k, _ in a] != [k for k, _ in b]:
        return (float("inf"), float("inf"))
    pairs = [difference(x, y) for (_, x), (_, y) in zip(a, b)]
    return (max(p[0] for p in pairs), max(p[1] for p in pairs)) if pairs else (0.0, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, help="upstream ComfyUI code folder (same release as the candidate's base)")
    parser.add_argument("--candidate", default=str(HERE.parents[1]), help="Frames Engine code folder (default: this repository)")
    parser.add_argument("--data", required=True, help="the data folder with the models (FramesUI: <FRAMES_HOME>/data)")
    parser.add_argument("--python", default=sys.executable, help="Python with the engine requirements (default: this one)")
    parser.add_argument("--cases", default=str(HERE / "cases"))
    parser.add_argument("--inputs", default=str(HERE / "inputs"), help="input images of the cases (default: tools/frames/inputs, all made by FramesUI)")
    parser.add_argument("--only", nargs="*", help="run only these cases")
    parser.add_argument("--candidate-without", nargs="*", default=[], metavar="MODULE",
                        help="start Frames Engine as if these Python modules were not installed (the shipped configuration: comfyui_frontend_package comfyui_embedded_docs)")
    parser.add_argument("engine_args", nargs="*", help="extra engine arguments, after --")
    args = parser.parse_args()

    cases = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.cases).glob("*.json"))}
    if args.only:
        cases = {k: v for k, v in cases.items() if k in args.only}
    if not cases:
        sys.exit("No cases.")
    print(f"{len(cases)} cases: upstream twice (noise floor), then Frames Engine", flush=True)
    base1 = run_all("upstream-1", args.base, args, cases)
    base2 = run_all("upstream-2", args.base, args, cases)
    cand = run_all("frames", args.candidate, args, cases, args.candidate_without)

    report = []
    failed = False
    print(f"\n{'case':<28} {'noise (mean/max)':>18} {'frames (mean/max)':>19}  result")
    for name in cases:
        if isinstance(base1[name], str) and base1[name].startswith("error"):
            report.append({"case": name, "result": "upstream failed", "error": base1[name]})
            print(f"{name:<28} {'-':>18} {'-':>19}  upstream failed: {base1[name][:80]}")
            failed = True
            continue
        noise = compare(base1[name], base2[name]) or (0.0, 0.0)
        diff = compare(base1[name], cand[name]) or (0.0, 0.0)
        # Text that changes between upstream runs: Frames Engine must give one of the upstream answers.
        if isinstance(base1[name], list) and any(isinstance(v, str) for _, v in base1[name]):
            ok = diff[0] == 0.0 or compare(base2[name], cand[name]) in (None, (0.0, 0.0))
        else:
            ok = diff[0] <= noise[0] + 1e-6 and diff[1] <= noise[1]
        failed |= not ok
        report.append({"case": name, "noise": noise, "frames": diff, "result": "same" if ok else "DIFFERENT"})
        print(f"{name:<28} {noise[0]:9.4f}/{noise[1]:<8.0f} {diff[0]:9.4f}/{diff[1]:<9.0f}  {'same' if ok else 'DIFFERENT'}")

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nequality: {'FAILED' if failed else 'ok'} ({out / 'report.json'})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
