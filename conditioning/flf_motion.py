from comfy_api.latest import io

from .prompt_schedule import SCHEDULE_KEY


class H3FLFMotionContinuity(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsFLFMotionContinuity",
            display_name="H3 FLF Motion Continuity (Beta)",
            category="MiniMax H3 Experiments/continuation",
            description="Experimental endpoint timing for an FLF continuation schedule. Keeps image/text encodings and duration unchanged; moves the VAE anchor positions inside or beyond each generation window.",
            inputs=[io.Conditioning.Input("conditioning"),
                    io.Int.Input("endpoint_inset_frames", default=0, min=-9999, max=9999,
                        tooltip="Positive places each destination image this many frames BEFORE the window ends, leaving room to move past it. Negative places it beyond the window. 0 retains original timing. Shared junction anchors move with their original endpoint.")],
            outputs=[io.Conditioning.Output(display_name="positive")])

    @classmethod
    def execute(cls, conditioning, endpoint_inset_frames):
        result = []
        for embedding, metadata in conditioning:
            schedule = metadata.get(SCHEDULE_KEY)
            if not schedule or not schedule.get("frame_chain"):
                raise ValueError("Connect H3 FLF Continuation Schedule before H3 FLF Motion Continuity.")
            result.append([embedding, {**metadata, SCHEDULE_KEY: {
                **schedule, "endpoint_inset_frames": endpoint_inset_frames}}])
        return io.NodeOutput(result)
