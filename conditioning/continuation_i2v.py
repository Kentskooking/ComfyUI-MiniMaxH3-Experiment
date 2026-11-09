from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, _resize

from .prompt_schedule import SCHEDULE_KEY


class H3ContinuationI2VSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = []
        for count in range(1, 11):
            fields = []
            for cycle in range(1, count + 1):
                fields.extend([
                    io.String.Input(f"prompt_{cycle}", display_name=f"Cycle {cycle} prompt", default="",
                        multiline=True, dynamic_prompts=True,
                        tooltip="A blank later prompt reuses the previous prompt. No separators needed."),
                    io.Image.Input(f"first_frame_{cycle}", display_name=f"Cycle {cycle} first frame", optional=True,
                        tooltip="Cycle 1: normal first-frame VAE anchor and Qwen context. Later cycles: Qwen visual context only, without a new frame anchor."),
                    io.Image.Input(f"last_frame_{cycle}", display_name=f"Cycle {cycle} last frame", optional=True,
                        tooltip="Cycle 1: normal last-frame VAE anchor and Qwen context. Later cycles: second Qwen context image, without a new frame anchor. Both image inputs empty reuse the previous pair."),
                ])
            options.append(io.DynamicCombo.Option(str(count), fields))
        return io.Schema(
            node_id="H3ExperimentsContinuationI2VSchedule",
            display_name="H3 Continuation I2V Schedule (Beta)",
            category="MiniMax H3 Experiments/continuation",
            description="Replaces H3 Image to Video plus the text schedule. Cycle 1 creates native image anchors and an empty AV latent. Later cycles optionally change Qwen image/text context while keeping those anchors and carried video. Connect cycles to the continuation sampler; each branch can have its own schedule.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Required when cycle 1 has images. Later cycle images use Qwen only."),
                io.Int.Input("width", default=1024, min=32, max=16384, step=32),
                io.Int.Input("height", default=1024, min=32, max=16384, step=32),
                io.Int.Input("length", default=107, min=5, max=3600, step=17,
                    tooltip="Frames per continuation window at 24 fps, using the native H3 17k+5 alignment."),
                io.Combo.Input("distribution", options=["per_cycle", "spread"], default="per_cycle",
                    tooltip="per_cycle selects one entry per cycle, then holds the last. spread + cycle_blend gradually interpolates text across the sampler's cycle count; other blend modes retain held-entry scheduling."),
                io.Combo.Input("blend_mode", options=["none", "token_overlap", "cycle_blend"], default="none",
                    tooltip="cycle_blend + spread interpolates whole text embeddings across sampler cycles, including slightly mixed endpoints. token_overlap keeps the earlier tail/head splice. Image blending has separate controls."),
                io.Float.Input("blend_strength", default=1., min=0., max=1., step=.01,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="1 uses the full chosen text blend; lower values mix back toward the selected entry. Zero bypasses text blending; image context still follows the schedule."),
                io.DynamicCombo.Input("cycles", display_name="number of cycles", options=options,
                    tooltip="Shows 1-10 prompt/image entries. Connect the cycles output to the continuation sampler to use the same count."),
                io.Boolean.Input("image_blend", default=False, optional=True,
                    tooltip="Linearly blend Qwen visual context before sampling. Use spread for gradual travel; contributing entries need matching image counts/token layouts. VAE anchors and carried AV latents stay unchanged."),
                io.Float.Input("image_blend_strength", default=1., min=0., max=1., step=.01, optional=True,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="1 follows the same cycle timing as the text cycle blend; lower values mix back toward the selected image context. Zero bypasses image blending. Independent of text blend strength."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.Int.Output(display_name="cycles", tooltip="Number of scheduled entries. Connect to the continuation sampler's cycles input.")],
        )

    @classmethod
    def execute(cls, clip, width, height, length, distribution, blend_mode, blend_strength, cycles, vae=None,
                image_blend=False, image_blend_strength=1.):
        count = int(cycles["cycles"])
        prompt = cycles.get("prompt_1", "").strip()
        first, last = cycles.get("first_frame_1"), cycles.get("last_frame_1")
        if vae is None and (first is not None or last is not None):
            raise ValueError("Connect the H3 video VAE for cycle 1 image anchors.")
        conditioning, latent = MiniMaxH3ImageToVideo.execute(
            clip, vae, prompt, width, height, length, first_frame=first, last_frame=last).result
        if len(conditioning) != 1:
            raise ValueError("H3 continuation needs one encoding per cycle, without CLIP timestep hooks.")
        context, metadata = conditioning[0]
        first_entry = [context, {"minimax_token_tags": metadata["minimax_token_tags"],
                                 "pooled_output": metadata.get("pooled_output")}]
        entries = [first_entry]
        encoded = {(prompt, id(first), id(last)): first_entry}
        resized = {}
        for cycle in range(2, count + 1):
            prompt = cycles.get(f"prompt_{cycle}", "").strip() or prompt
            new_first, new_last = cycles.get(f"first_frame_{cycle}"), cycles.get(f"last_frame_{cycle}")
            if new_first is not None or new_last is not None:
                first, last = new_first, new_last
            key = (prompt, id(first), id(last))
            if key not in encoded:
                images = []
                for image, crop in ((first, "disabled"), (last, "center")):
                    if image is not None:
                        image_key = (id(image), crop)
                        if image_key not in resized:
                            resized[image_key] = _resize(image[:1], width, height, crop)
                        images.append(resized[image_key])
                result = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images))
                if len(result) != 1:
                    raise ValueError("H3 continuation needs one encoding per cycle, without CLIP timestep hooks.")
                embedding, extra = result[0]
                encoded[key] = [embedding, {"minimax_token_tags": extra["minimax_token_tags"],
                                            "pooled_output": extra.get("pooled_output")}]
            entries.append(encoded[key])
        metadata = {**metadata, SCHEDULE_KEY: {"distribution": distribution, "entries": entries,
                    "blend_mode": blend_mode, "blend_strength": blend_strength}}
        if image_blend:
            metadata[SCHEDULE_KEY].update(image_blend=True, image_blend_strength=image_blend_strength)
        return io.NodeOutput([[context, metadata]], latent, len(entries))
