# Frames Engine

The engine of [FramesUI](https://github.com/joshsegatt/FramesUI), the open-source desktop app for making images and video on your own computer.

Frames Engine is a fork of [ComfyUI](https://github.com/Comfy-Org/ComfyUI) that follows it closely. The base is ComfyUI, kept as close to upstream as possible so that its updates (new models, fixes, speed) keep coming in; what belongs to FramesUI lives in small, listed layers on top. Workflows and custom nodes made for ComfyUI keep working.

> **Frames Engine 1.1.1**, based on ComfyUI **v0.48.0**, is the engine of FramesUI since FramesUI 0.12.0. The changes on top of ComfyUI are listed in [`PATCHES.md`](PATCHES.md): no bundled web interface or node docs (about 220 MB less to install), the Frames Engine version in the log and in `/system_stats`, and our own nodes in `frames_nodes/`. The equality test gives the same pixels as upstream.

You do not install Frames Engine by hand: FramesUI installs it and starts it only on your own computer. People who update FramesUI from a version before 0.12.0 get Frames Engine installed next to their previous engine, which stays as a fallback in case Frames Engine does not start on their computer.

## How the repository is organized

- **`upstream`**: a mirror of the ComfyUI release the engine is based on, with no changes.
- **`main`**: `upstream` plus the Frames Engine changes, each one listed with its reason in [`PATCHES.md`](PATCHES.md).
- Every Frames Engine release says which ComfyUI release it is based on.
- `python tools/frames/sync.py v0.49.0` brings in a ComfyUI release: it moves `upstream` to the tag and merges it into `main`, stopping on conflicts.

## Frames nodes

`frames_nodes/` holds the nodes FramesUI used to build out of several nodes or outside the engine, in the "Frames" category. Each one gives exactly what it replaces and gains something by living in the engine:

- **Save GIF** (`FramesSaveGIF`): an animated GIF that loops forever, with one palette for the whole clip, ordered dithering and still pixels left transparent. It is FramesUI's own encoder, byte for byte, without sending every frame out as a PNG.
- **Layer on Every Frame** (`FramesLayerOnFrames`): a picture with transparency over every frame of a video, stretched to the frame size. The same numbers as `ImageCompositeMasked`, without copying the whole video several times.
- **Crop by Numbers** (`FramesCrop`): a crop by width, height, x and y that stays as it is (upstream marked its `ImageCrop` as deprecated).

## Identical, with proof

- `tools/frames/equality.py` runs a fixed set of requests (image, edit, upscale, cutout, text, video) with fixed seeds on upstream ComfyUI and on Frames Engine at the same base, and compares the decoded results. It first measures how much upstream differs from itself between two runs (GPUs are not always bit-exact), and Frames Engine may not differ from upstream by more than that. `--candidate-without comfyui_frontend_package comfyui_embedded_docs` starts Frames Engine the way it ships, without those packages. Checked against a deliberate change: making the decoded image 0.1% darker is caught.
- `tools/frames/routes.py` calls every GET route (and the POST routes FramesUI uses) on both engines and fails if one breaks on Frames Engine; the expected differences are listed with the reason.
- `tests-unit/frames_test/` tests our changes (the fallback page, the requirements, the version, and each Frames node against what it replaces) and `sync.py` on throwaway repositories, failure paths included. Each test was checked by undoing the change it covers and seeing it fail.

## Get involved

- **Questions and ideas:** [Discussions](https://github.com/joshsegatt/frames-engine/discussions).
- **Bugs and proposals:** [issues](https://github.com/joshsegatt/frames-engine/issues). A problem with the app itself (screens, buttons, downloads) goes to [FramesUI](https://github.com/joshsegatt/FramesUI/issues).
- **Code:** [`CONTRIBUTING`](.github/CONTRIBUTING.md) says how to run it, test it and propose a node.
- **What comes next:** [`ROADMAP.md`](ROADMAP.md).

## License and credits

GPL-3.0, the license of ComfyUI. Frames Engine is not affiliated with or endorsed by Comfy Org; "ComfyUI" is their name and is used here only to say where the code comes from. See [`NOTICE.md`](NOTICE.md). The original ComfyUI README is kept in [`README.ComfyUI.md`](README.ComfyUI.md).
