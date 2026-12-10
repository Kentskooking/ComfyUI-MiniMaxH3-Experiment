from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

from .prompt_schedule import SCHEDULE_KEY


class H3FLFContinuationSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = []
        # Autogrow supports at most 100 named inputs.
        for count in range(2, 101):
            fields = [io.Autogrow.Input("images", template=io.Autogrow.TemplateNames(
                io.Image.Input("image"), names=[f"image_{i}" for i in range(1, count + 1)], min=count))]
            fields.extend(io.String.Input(f"prompt_{i}", display_name=f"Image {i} to {i + 1}",
                default="", multiline=True, dynamic_prompts=True,
                tooltip=f"Motion from image {i} to image {i + 1}. Empty means an empty prompt.")
                for i in range(1, count))
            fields.append(io.Boolean.Input("reanchor_junction", default=False, optional=True,
                display_name="re-anchor junction",
                tooltip="On keeps the original shared-image VAE anchor. Off uses carried latents plus only the next endpoint anchor from cycle 2 onward. Qwen image/text context and the protected AV overlap stay unchanged."))
            options.append(io.DynamicCombo.Option(str(count), fields))
        return io.Schema(
            node_id="H3ExperimentsFLFContinuationSchedule",
            display_name="H3 FLF Continuation Schedule (Beta)",
            category="MiniMax H3 Experiments/continuation",
            description="N images and N-1 motion prompts. Loop all adds a last-to-first prompt and a closing cycle using generated AV context. Normal transitions use consecutive VAE image anchors and Qwen context. Connect cycles to H3 Continuation Sampler.",
            inputs=[
                io.Clip.Input("clip"), io.Vae.Input("vae"),
                io.Int.Input("width", default=1024, min=32, max=16384, step=32),
                io.Int.Input("height", default=1024, min=32, max=16384, step=32),
                io.Int.Input("length", default=107, min=5, max=3600, step=17,
                    tooltip="Frames per sampling window. Later cycles append window minus context frames."),
                io.DynamicCombo.Input("image_count", display_name="number of images", options=options,
                    tooltip="N image inputs and N-1 motion prompts. 3 images give 2 transitions/cycles."),
                io.Boolean.Input("shared_prompt", default=False, optional=True, display_name="shared prompt",
                    tooltip="Use one motion prompt for every image pair. Off restores the individual transition prompts."),
                io.String.Input("shared_prompt_text", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Shared motion prompt",
                    tooltip="Motion prompt used for every transition when shared prompt is on. Each image pair still gets its own image-aware encoding."),
                io.Boolean.Input("loop_all", default=False, optional=True, display_name="loop all",
                    tooltip="Add a last-to-first transition using the generated opening AV context. Connect cycles to the sampler, then use H3 Loop Output Trim after decoding."),
                io.String.Input("loop_prompt", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Last image to first image",
                    tooltip="Motion for closing the loop. Shared prompt overrides this when enabled."),
                io.String.Input("shared_audio_prompt", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Shared audio / music prompt",
                    tooltip="Optional music or audio description appended to every transition prompt (including loop prompt) before Qwen encoding. Leave blank for no change."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.Int.Output(display_name="cycles", tooltip="Image count minus one, or image count with loop all. Connect to the continuation sampler.")],
        )

    @classmethod
    def execute(cls, clip, vae, width, height, length, image_count, shared_prompt=False, shared_prompt_text="",
                loop_all=False, loop_prompt="", shared_audio_prompt=""):
        count = int(image_count["image_count"])
        latent, frames = _empty_av_latent(width, height, length)
        images, anchors = [], []
        for index in range(1, count + 1):
            # Keep native first/follower crops, then reuse each shared image unchanged.
            image = _resize(image_count["images"][f"image_{index}"][:1], width, height,
                            "disabled" if index == 1 else "center")
            images.append(image)
            anchors.append(vae.encode(image))
        audio_suffix = shared_audio_prompt.strip() if shared_audio_prompt else ""
        entries = []
        for index in range(count if loop_all else count - 1):
            following = (index + 1) % count
            prompt = shared_prompt_text if shared_prompt else (loop_prompt if following == 0 else image_count.get(f"prompt_{index + 1}", ""))
            if audio_suffix:
                base = prompt.strip() if prompt else ""
                prompt = f"{base}\n\n{audio_suffix}" if base else audio_suffix
            result = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=[images[index], images[following]]))
            if len(result) != 1:
                raise ValueError("H3 FLF continuation needs one encoding per transition, without CLIP timestep hooks.")
            context, metadata = result[0]
            entries.append([context, {**metadata, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": anchors[index]},
                {"resolved_frame_index": frames - 1, "latent": anchors[following]},
            ]}])
        context, metadata = entries[0]
        schedule = {"distribution": "per_cycle", "entries": entries, "frame_chain": True}
        if loop_all:
            schedule["loop_all"] = True
        if not image_count.get("reanchor_junction", True):
            schedule["reanchor_junction"] = False
        return io.NodeOutput([[context, {**metadata, SCHEDULE_KEY: schedule}]], latent, len(entries))
