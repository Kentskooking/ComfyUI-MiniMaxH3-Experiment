from comfy_api.latest import io

from .prompt_schedule import SCHEDULE_KEY


class H3FLFMotionContinuity(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsFLFMotionContinuity",
            display_name="H3 FLF Motion Continuity (Beta)",
            category="MiniMax H3 Experiments/continuation",
            description="Experimental endpoint timing for FLF schedules or bound first/last-frame conditioning. Direct conditioning moves only the destination still guide; carried video/audio context keeps its timing.",
            inputs=[io.Conditioning.Input("conditioning"),
                    io.Int.Input("endpoint_inset_frames", default=0, min=-9999, max=9999,
                        tooltip="Negative moves destination still guides later; positive moves them earlier. -17 shifts them 17 frames later. FLF schedules also move shared junction anchors; bridge conditioning moves only B's still guide and requires Bind frames on. Latent context, duration and image/text encodings stay unchanged. Arrows snap to 17-frame groups; connected/API offsets remain unrestricted."),
                    io.Boolean.Input("skip_every_fourth_image", default=False, optional=True,
                        display_name="Skip every 4th image",
                        tooltip="FLF continuation schedules only: use zero inset for input images 4, 8, 12, etc. Both neighboring passes use the same timing for that image. Other images retain endpoint_inset_frames. This changes guide timing, not carried context or denoise.")],
            outputs=[io.Conditioning.Output(display_name="positive")])

    @classmethod
    def execute(cls, conditioning, endpoint_inset_frames, skip_every_fourth_image=False):
        result = []
        for embedding, metadata in conditioning:
            schedule = metadata.get(SCHEDULE_KEY)
            if schedule and schedule.get("frame_chain"):
                settings = {**schedule, "endpoint_inset_frames": endpoint_inset_frames}
                if skip_every_fourth_image:
                    settings["skip_every_fourth_image"] = True
                else:
                    settings.pop("skip_every_fourth_image", None)
                result.append([embedding, {**metadata, SCHEDULE_KEY: settings}])
            else:
                anchors = metadata.get("minimax_keyframes", [])
                if len(anchors) != 2 or any(anchor.get("latent") is None for anchor in anchors):
                    raise ValueError("Connect an FLF continuation schedule or two bound H3 image guides. For AV Bridge, enable Bind frames.")
                destination = max(range(len(anchors)), key=lambda i: anchors[i]["resolved_frame_index"])
                shifted = [{**anchor, "resolved_frame_index": anchor["resolved_frame_index"] - endpoint_inset_frames}
                           if i == destination else anchor for i, anchor in enumerate(anchors)]
                result.append([embedding, {**metadata, "minimax_keyframes": shifted}])
        return io.NodeOutput(result)
