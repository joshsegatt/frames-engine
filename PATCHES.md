# Changes to the ComfyUI base

Every change Frames Engine makes on top of the ComfyUI release it is based on, and why. The goal is to keep this list short: the fewer lines of upstream code we touch, the easier it is to bring in each ComfyUI release.

Base: **ComfyUI v0.48.0** (`upstream` branch).

## Repository only (no engine code)

| Change | Why |
|---|---|
| Removed `.github/` (the upstream workflows, scripts and issue and PR templates) and `CODEOWNERS` | They publish releases, run bots and check a CLA with secrets that only exist in Comfy-Org, point people to ComfyUI channels and request reviews from its maintainers. Our own CI is `.github/workflows/frames-ci.yml`, and our templates come with the community files. |
| `README.md` is the Frames Engine README; the upstream one is kept as `README.ComfyUI.md` | Say what this repository is, and keep the upstream text. |
| Added `NOTICE.md`, `PATCHES.md` and `tools/frames/` | Credits, this list, and our tools (the equality test). |

## Engine code

None yet. Phase 1 keeps the code identical to the base.
