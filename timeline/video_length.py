import math

from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import FPS


class MiniMaxVideoLength(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsVideoLength",
            display_name="Minimax Video Length",
            category="MiniMax H3 Experiments/continuation",
            description="Linked frames and seconds at 24 fps. Snap to the nearest H3 length: 5 + 17*n frames. Outputs describe one video window, not the accumulated continuation duration.",
            inputs=[io.Int.Input("frames", default=107, min=5, max=2147483644, step=17,
                tooltip="5, 22, 39, 56, 73, 90, 107, 124, ... frames. Edit frames or the linked seconds field; arrows visit adjacent valid lengths. Ties choose the longer length.")],
            outputs=[io.Int.Output(display_name="frames"), io.Float.Output(display_name="seconds")],
        )

    @classmethod
    def execute(cls, frames):
        frames = 5 + 17 * max(0, math.floor((frames - 5) / 17 + .5))
        seconds = frames / FPS
        return io.NodeOutput(frames, seconds, ui={"h3_video_length": [frames, seconds]})
