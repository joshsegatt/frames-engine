# Roadmap

What Frames Engine is doing now and what comes next. Dates are not promises: each step ships when its tests pass. Ideas and questions go to [Discussions](https://github.com/joshsegatt/frames-engine/discussions).

## Done

- **1.0.0** (2026-12-18): ComfyUI v0.48.0 without the bundled web interface and node docs, about 220 MB less to install, with the same pixels as upstream.
- **1.1.0** (2026-12-19): the first Frames nodes: Save GIF, Layer on Every Frame and Crop by Numbers.
- **1.1.1** (2026-12-19): Save GIF about 15 times faster, with the same bytes.
- **FramesUI 0.12.0**: Frames Engine is the engine of FramesUI. Updating from an older version installs it next to the previous engine, which stays as a fallback.

## Now

- **Keeping up with ComfyUI.** A new ComfyUI release comes in about every two weeks, or sooner when a model that matters comes out, and at once for security fixes. Each one goes through `tools/frames/sync.py`, the tests and the equality test before a Frames Engine release.

## Next

- **Removing the fallback engine.** Once Frames Engine has run well across FramesUI users' computers, a later FramesUI version stops keeping the previous engine and frees its disk space.

## Being decided

- **Paid cloud nodes.** Upstream ComfyUI ships nodes for paid cloud services. Today they stay loaded and FramesUI hides the paid ready-made workflows. Turning them off (`--offline`) needs another way to tell those workflows apart first.

## How something gets on this list

A Frames node or an engine change starts as a discussion. It goes here when it has a reason FramesUI users would notice (speed, memory, a result that stays stable) and a way to test it against what it replaces.
