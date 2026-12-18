# Changes to the ComfyUI base

Every change Frames Engine makes on top of the ComfyUI release it is based on, and why. The goal is to keep this list short: the fewer lines of upstream code we touch, the easier it is to bring in each ComfyUI release.

Base: **ComfyUI v0.48.0** (`upstream` branch).

## Repository only (no engine code)

| Change | Why |
|---|---|
| Removed `.github/` (the upstream workflows, scripts and issue and PR templates) and `CODEOWNERS` | They publish releases, run bots and check a CLA with secrets that only exist in Comfy-Org, point people to ComfyUI channels and request reviews from its maintainers. Our own CI is `.github/workflows/frames-ci.yml`: unlike upstream, a failing unit test fails the run. Our templates come with the community files. |
| `README.md` is the Frames Engine README; the upstream one is kept as `README.ComfyUI.md` | Say what this repository is, and keep the upstream text. |
| Added `NOTICE.md`, `PATCHES.md`, `tools/frames/` and `tests-unit/frames_test/` | Credits, this list, our tools (the equality test `equality.py`, the route check `routes.py`, `sync.py`, which brings in a ComfyUI release, and `ci_pytest.py`, which runs the CI tests again held to AVX2 only when a runner's CPU crashes oneDNN with an illegal instruction, and checks each run against pytest's JUnit report, printing the failed tests itself because importing `main.py` in the pytest process hides the rest of pytest's output) and the tests of our changes, which the CI runs on their own before the upstream tests. |

## Engine code

Every change here must keep the equality test passing: the same requests give the same pixels as upstream at the same base.

| File | Change | Why |
|---|---|---|
| `requirements.txt` | Removed `comfyui-frontend-package` (138 MB) and `comfyui-embedded-docs` (86 MB) | FramesUI has its own interface and never shows the ComfyUI web interface or its node docs. Both were already optional in the code: the docs are skipped when missing, and the interface is replaced by the page below. Install either one again to get it back. |
| `app/frontend_management.py` (`default_frontend_path`) | Without `comfyui-frontend-package`, serve `frames_web/` instead of exiting | Upstream stops the server when the web interface is missing. Frames Engine serves a short page that says what is running and how to get the ComfyUI interface. |
| `main.py` | Logs "Frames Engine version: X (base ComfyUI Y)" at start, before the ComfyUI version line | Say what is running. The ComfyUI line stays, for anyone debugging against upstream. |
| `server.py` (`/system_stats`) | Adds `frames_engine_version` | Tools can tell Frames Engine apart. `comfyui_version` stays as it is: FramesUI and community tools read it. |
| New: `frames_engine_version.py`, `frames_web/` | The Frames Engine version and the page above | |

Not changed on purpose: module names (`comfy`, `comfy_extras`), the API, the node format and `comfyui_version`. Custom nodes and workflows import and read them; renaming them would break the ecosystem and every upstream merge.

Not a code change: the partner (paid cloud) nodes are turned off with the upstream flag `--offline`, which FramesUI passes when it starts the engine.
