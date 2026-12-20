# Contributing to Frames Engine

Thank you for helping. Frames Engine is the engine of [FramesUI](https://github.com/joshsegatt/FramesUI): a fork of ComfyUI kept as close to upstream as we can, with our own changes in small, listed layers on top. Most rules below come from that one goal: every ComfyUI release has to keep coming in cleanly.

## Where to go

| You have | Go to |
|---|---|
| A question or an idea | [Discussions](https://github.com/joshsegatt/frames-engine/discussions) |
| A bug in Frames Engine | [An issue here](https://github.com/joshsegatt/frames-engine/issues/new/choose) |
| A bug in the FramesUI app (screens, buttons, downloads, installer) | [FramesUI issues](https://github.com/joshsegatt/FramesUI/issues) |
| A bug that also happens in upstream ComfyUI | [ComfyUI](https://github.com/Comfy-Org/ComfyUI/issues). It reaches us with their next release |
| A security problem | [Report it privately](https://github.com/joshsegatt/frames-engine/security/advisories/new), not in an issue |

Not sure whether a bug is ours or upstream's? Run the same workflow on upstream ComfyUI at the same base (see `NOTICE.md`). If it fails there too, it is upstream's.

## Run it

Python 3.12 and PyTorch for your card, then:

```
pip install -r requirements.txt
python main.py
```

Frames Engine has no web interface of its own: the address shows a short page that says what is running. Use it through FramesUI or through the API. To get the ComfyUI interface back, `pip install comfyui-frontend-package`.

## Test it

| Test | Command | Needs |
|---|---|---|
| Our changes | `python -m pytest tests-unit/frames_test -v` | CPU is enough |
| Upstream unit tests | `python tools/frames/ci_pytest.py tests-unit --ignore=tests-unit/frames_test` | CPU is enough |
| Equality with upstream | `python tools/frames/equality.py --base <upstream ComfyUI folder> --data <data folder with the models>` | A GPU and the models of the cases in `tools/frames/cases` |
| Every route still answers | `python tools/frames/routes.py --base <upstream ComfyUI folder>` | CPU is enough; it starts both engines |

The CI runs the first two on Linux and Windows, and starts the server to check that every built-in node loads. A change to engine code also needs the equality test: the same requests with the same seeds must give the same results as upstream, within the noise two upstream runs have between themselves. Put its result in the pull request.

## What we take

- **Fixes to our own code** (`frames_nodes/`, `frames_web/`, `tools/frames/`, the lines listed in `PATCHES.md`): yes.
- **A new Frames node:** open a discussion first. A node belongs here when FramesUI needs it and doing it inside the engine gains something real (speed, memory, a result that stays stable). It lives in `frames_nodes/nodes_*.py`, in the "Frames" category, changes no upstream file, and comes with a test in `tests-unit/frames_test/nodes_test.py` that compares it with what it replaces.
- **Changes to upstream code:** only when there is no other way, and each one gets a line in `PATCHES.md` saying what and why. Every line we change there is a possible conflict on every future ComfyUI release.
- **New features for ComfyUI in general:** send them to ComfyUI. They will reach Frames Engine with the next release we bring in.

Not changed on purpose: module names (`comfy`, `comfy_extras`), the API, the node format and `comfyui_version`. Custom nodes and workflows depend on them.

## Pull requests

- Small and about one thing, with the reason in the description.
- Tests for what changes. A test should fail without your change: undo it and check.
- `PATCHES.md` updated when you touch upstream code.
- Code that reads as written for this repository. The engineering style in `AGENTS.md` applies to people too.

By sending a pull request you agree that your contribution is licensed under GPL-3.0, the license of this repository. There is no CLA.

## Bringing in a ComfyUI release

Maintainers do this, about every two weeks or when a model that matters comes out, and at once for security fixes: `python tools/frames/sync.py <tag>`, the tests, the equality test, a new Frames Engine release, and then FramesUI moves to it in its own pull request.
