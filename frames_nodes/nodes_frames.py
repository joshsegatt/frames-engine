"""Frames Engine nodes: what FramesUI used to build out of several nodes, or outside the engine, as one node.

Each one gives exactly what the way it replaces gave (the tests in tests-unit/frames_test/nodes_test.py compare them), and
each one gains something by living here: no frames sent out and encoded again, less memory, or a node that does not
change without notice.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from typing_extensions import override

import folder_paths
import node_helpers
import nodes
from comfy_api.latest import ComfyExtension, IO, UI

from frames_nodes import gif

CATEGORY = "Frames"


class FramesCrop(IO.ComfyNode):
    """A crop by numbers that stays as it is. Upstream marked its ImageCrop as deprecated (the new one takes a box)."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FramesCrop",
            display_name="Crop by Numbers",
            category=CATEGORY,
            description="Crop an image to a width and height from x, y (a point past the edge moves to the last pixel).",
            inputs=[
                IO.Image.Input("image"),
                IO.Int.Input("width", default=512, min=1, max=nodes.MAX_RESOLUTION, step=1),
                IO.Int.Input("height", default=512, min=1, max=nodes.MAX_RESOLUTION, step=1),
                IO.Int.Input("x", default=0, min=0, max=nodes.MAX_RESOLUTION, step=1),
                IO.Int.Input("y", default=0, min=0, max=nodes.MAX_RESOLUTION, step=1),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(cls, image, width, height, x, y) -> IO.NodeOutput:
        x = min(x, image.shape[2] - 1)
        y = min(y, image.shape[1] - 1)
        return IO.NodeOutput(image[:, y : y + height, x : x + width, :])


class FramesLayerOnFrames(IO.ComfyNode):
    """One picture with transparency over every frame of a video (FramesUI's carousel text over a slide video).

    The same numbers as LoadImage -> InvertMask -> ImageCompositeMasked (resize_source), without copying the whole video
    several times: the layer and its mask are resized once and blended a few frames at a time."""

    CHUNK = 16

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FramesLayerOnFrames",
            display_name="Layer on Every Frame",
            category=CATEGORY,
            description="Put a picture over every frame, stretched to the frame size. The mask is the one Load Image gives: where the picture is see-through.",
            inputs=[
                IO.Image.Input("images"),
                IO.Image.Input("layer"),
                IO.Mask.Input("mask", optional=True),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(cls, images, layer, mask=None) -> IO.NodeOutput:
        destination, source = node_helpers.image_alpha_fix(images, layer)
        frames, height, width = destination.shape[0], destination.shape[1], destination.shape[2]
        source = torch.nn.functional.interpolate(source.movedim(-1, 1).to(destination.device), size=(height, width), mode="bilinear").movedim(1, -1)
        if mask is None:
            alpha = torch.ones_like(source[..., :1])
        else:
            alpha = 1.0 - mask
            alpha = torch.nn.functional.interpolate(alpha.to(destination.device).reshape((-1, 1, alpha.shape[-2], alpha.shape[-1])), size=(height, width), mode="bilinear")
            alpha = alpha.movedim(1, -1)
        inverse = torch.ones_like(alpha) - alpha
        out = torch.empty_like(destination)
        # Frame i gets layer i and mask i, repeated from the start when there are fewer (as repeat_to_batch_size does).
        for start in range(0, frames, cls.CHUNK):
            index = torch.arange(start, min(frames, start + cls.CHUNK)) % source.shape[0]
            pick = torch.arange(start, min(frames, start + cls.CHUNK)) % alpha.shape[0]
            out[start : start + cls.CHUNK] = alpha[pick] * source[index] + inverse[pick] * destination[start : start + cls.CHUNK]
        return IO.NodeOutput(out)


class FramesSaveGIF(IO.ComfyNode):
    """An animated GIF that loops forever, in the output folder. The engine had no GIF node: FramesUI took every frame out
    as a PNG and built the GIF itself. Same palette, dithering and timing, now without the frames leaving the engine."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FramesSaveGIF",
            display_name="Save GIF",
            category=CATEGORY,
            description="Save the frames as an animated GIF that loops forever. Above 15 frames per second, frames are skipped.",
            inputs=[
                IO.Image.Input("images"),
                IO.String.Input("filename_prefix", default="Frames"),
                IO.Float.Input("fps", default=24.0, min=0.01, max=1000.0, step=0.01),
                IO.Float.Input("seconds", default=0.0, min=0.0, max=86400.0, step=0.01, tooltip="The clip length. When above 0, the frame timing follows it instead of fps."),
            ],
            is_output_node=True,
            outputs=[],
        )

    @classmethod
    def execute(cls, images, filename_prefix, fps, seconds=0.0) -> IO.NodeOutput:
        count = images.shape[0]
        picks, delays = gif.gif_timing(count, count / seconds if seconds > 0 else fps)
        # The same 8-bit pixels as a saved PNG frame.
        frames = [np.clip(255.0 * images[i].cpu().numpy(), 0, 255).astype(np.uint8)[..., :3] for i in picks]
        data = gif.encode_gif(frames, delays)
        height, width = frames[0].shape[:2]
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), width, height)
        file = f"{filename}_{counter:05}_.gif"
        with open(os.path.join(folder, file), "wb") as f:
            f.write(data)
        return IO.NodeOutput(ui=UI.SavedImages([UI.SavedResult(file, subfolder, IO.FolderType.output)], is_animated=True))


class FramesExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [FramesCrop, FramesLayerOnFrames, FramesSaveGIF]


async def comfy_entrypoint() -> FramesExtension:
    return FramesExtension()
