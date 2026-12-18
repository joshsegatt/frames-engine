"""Route check: every GET route of the server, on upstream ComfyUI and on Frames Engine, compared by status code.

Frames Engine leaves out the ComfyUI web interface and node docs, and any route could depend on them. This reads every
`@routes.get(...)` route from the server code (routes with path parameters are skipped), calls each one on both engines on the
CPU, and fails if a route breaks on Frames Engine (a 5xx error, or a status that upstream does not give). The expected
differences are listed in EXPECTED with the reason.

    python tools/frames/routes.py --base C:/Frames/engine --candidate . --python C:/Frames/engine/.venv/Scripts/python.exe \
        --candidate-without comfyui_frontend_package comfyui_embedded_docs
"""

import argparse
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equality import Engine  # noqa: E402

HERE = Path(__file__).resolve().parent
# Route -> why Frames Engine answers differently on purpose.
EXPECTED = {
    "/docs/": "no embedded node docs (comfyui-embedded-docs is left out)",
    "/extensions/core/": "the 37 JavaScript files of the ComfyUI web interface, which only that interface loads",
}
# Mounted with web.static or add_get in server.py, not found by the decorator search: checked by hand.
STATIC = ["/", "/docs/", "/templates/index.json", "/user.css", "/extensions/core/", "/index.html", "/favicon.ico", "/internal/files/input"]
# The POST routes FramesUI calls, with a body each one accepts.
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000" "1f15c4890000000d49444154789c6360000002000105fe02fea70000000049454e44ae426082")


def routes(code):
    """Every GET path without parameters: the decorated routes, their /api copies (server.py adds one for each), the internal
    ones under /internal, and the static mounts above."""
    found = set(STATIC)
    for path in [Path(code) / "server.py", *Path(code).glob("app/**/*.py"), *Path(code).glob("api_server/**/*.py")]:
        internal = "routes/internal" in path.as_posix()
        for m in re.finditer(r"""routes\.get\(\s*["']([^"']+)["']""", path.read_text(encoding="utf-8")):
            route = m.group(1)
            if "{" in route:
                continue
            if internal:
                found.add("/internal" + route)
            else:
                found.update({route, "/api" + route})
    return sorted(found)


def post(url, body, content_type):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read(1 << 16)
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def posts(url):
    boundary = "framesroutes"
    upload = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"frames_routes.png\"\r\nContent-Type: image/png\r\n\r\n").encode() + PNG + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
    return {
        "POST /upload/image": post(f"{url}/upload/image", upload, f"multipart/form-data; boundary={boundary}"),
        "POST /api/upload/image": post(f"{url}/api/upload/image", upload, f"multipart/form-data; boundary={boundary}"),
        "POST /interrupt": post(f"{url}/interrupt", b"{}", "application/json"),
        "POST /free": post(f"{url}/free", b'{"unload_models": true}', "application/json"),
        "POST /queue": post(f"{url}/queue", b'{"clear": true}', "application/json"),
        "POST /prompt (invalid)": post(f"{url}/prompt", b'{"prompt": {}}', "application/json"),
    }


def status(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            r.read(1 << 16)
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # noqa: BLE001 - the report keeps the reason
        return f"error: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", default=str(HERE.parents[1]))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--candidate-without", nargs="*", default=[], metavar="MODULE")
    args = parser.parse_args()

    names = sorted(set(routes(args.base)) | set(routes(args.candidate)))
    data = Path(tempfile.mkdtemp(prefix="frames-routes-"))
    got = {}
    try:
        for label, code, block in (("upstream", args.base, ()), ("frames", args.candidate, tuple(args.candidate_without))):
            engine = Engine(label, code, args.python, data, data / "input", ["--cpu"], block)
            try:
                got[label] = {name: status(f"{engine.url}{name}") for name in names} | posts(engine.url)
            finally:
                engine.stop()
    finally:
        shutil.rmtree(data, ignore_errors=True)

    failed = False
    names = list(got["upstream"])
    print(f"{len(names)} routes")
    for name in names:
        a, b = got["upstream"][name], got["frames"][name]
        broken = not isinstance(b, int) or b >= 500 or (a != b and name not in EXPECTED)
        failed |= broken
        if a != b or broken:
            note = EXPECTED.get(name, "")
            print(f"  {name:<40} upstream {a}  frames {b}  {'BROKEN' if broken else 'expected: ' + note}")
    same = [n for n in names if got["upstream"][n] == got["frames"][n]]
    print(f"same on both ({len(same)}): " + ", ".join(f"{n} {got['frames'][n]}" for n in same))
    print(f"routes: {'FAILED' if failed else 'ok'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
