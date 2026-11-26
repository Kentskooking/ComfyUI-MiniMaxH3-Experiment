from contextvars import ContextVar

import torch

import comfy.lora
import comfy.lora_convert
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase
from comfy.weight_adapter.bypass import BypassInjectionManager
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_api.latest import io
import folder_paths


PATCH_KEY = "h3_modality_lora"
AUDIO_KINDS = {"audio", "cond_audio", "ref_audio"}
LINEAR_SUFFIXES = (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight", ".mlp.fc2.weight")


class AudioTokenRoute:
    def __init__(self):
        self.options = ContextVar(PATCH_KEY, default=None)

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        # Clock wrappers may copy the options dict. Their position changes preserve
        # the token spans in H3's per-evaluation conditioning layout.
        layout = (kwargs.get("minimax_payload") or {}).get("layout")
        options = {**transformer_options, "minimax_h3_layout": layout} if layout is not None else transformer_options
        token = self.options.set(options)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.options.reset(token)


class AudioCorrection(WeightAdapterBase):
    def __init__(self, factors, route):
        self.factors = factors
        self.route = route

    def bypass_forward(self, original_forward, x, *args, **kwargs):
        out = original_forward(x, *args, **kwargs)
        options = self.route.options.get()
        if options is None or "minimax_h3_layout" not in options:
            raise RuntimeError("H3 audio LoRA routing needs the native H3 packed-token layout.")
        layout = options["minimax_h3_layout"]
        if x.ndim != 2 or x.shape[0] != layout.seq_len:
            raise RuntimeError("H3 audio LoRA routing requires full token rows at each linear layer. Disable patches that split the linear inputs.")
        for start, stop, kind in layout.segments:
            if kind in AUDIO_KINDS and stop > start:
                out[start:stop].add_(self.factors(x[start:stop]))
        return out


def correction_factors(video, audio, video_strength, audio_strength, audio_mix):
    ups, downs = [], []
    for adapter, strength in ((audio, audio_strength * audio_mix), (video, -video_strength * audio_mix)):
        if adapter is None or strength == 0:
            continue
        if not isinstance(adapter, LoRAAdapter):
            raise ValueError("H3 modality routing supports plain linear LoRA adapters.")
        up, down, alpha, mid, dora, reshape = adapter.weights
        if mid is not None or dora is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
            raise ValueError("H3 modality routing needs linear LoRA factors without DoRA, convolution or reshaping.")
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.)
        ups.append(up * scale)
        downs.append(down)
    if not ups:
        return None
    up, down = torch.cat(ups, dim=1), torch.cat(downs, dim=0)
    # Native cast/offload Linear keeps these low-rank weights under memory management.
    factors = torch.nn.Sequential(
        comfy.ops.manual_cast.Linear(down.shape[1], down.shape[0], bias=False, device="meta", dtype=down.dtype),
        comfy.ops.manual_cast.Linear(up.shape[1], up.shape[0], bias=False, device="meta", dtype=up.dtype),
    )
    factors.load_state_dict({"0.weight": down, "1.weight": up}, assign=True)
    return factors


def route_loras(model, video, audio, video_strength=1., audio_strength=1., audio_mix=1.):
    if not isinstance(model.get_model_object("diffusion_model"), MiniMaxH3Model):
        raise ValueError("H3 Modality LoRA requires the native ComfyUI MiniMax H3 model.")
    if model.get_injections(PATCH_KEY):
        raise ValueError("Use one H3 Modality LoRA node per model path; it loads both adapters.")
    patched = model.clone()
    loaded = patched.add_patches(video, video_strength)
    if set(loaded) != set(video):
        raise ValueError("The video LoRA contains weights that do not match this H3 model.")
    if audio_mix == 0:
        return patched

    route = AudioTokenRoute()
    bank = torch.nn.ModuleList()
    manager = BypassInjectionManager()
    keys = sorted(set(video) | set(audio))
    for key in keys:
        if key.startswith("diffusion_model.token_refiner."):
            continue  # Text and Qwen visual context retain the video adapter.
        if not key.startswith("diffusion_model.blocks.") or not key.endswith(LINEAR_SUFFIXES):
            raise ValueError(f"Unsupported H3 modality LoRA target: {key}. Use the ComfyUI-layout H3 linear LoRAs.")
        factors = correction_factors(video.get(key), audio.get(key), video_strength, audio_strength, audio_mix)
        if factors is not None:
            bank.append(factors)
            manager.add_adapter(key, AudioCorrection(factors, route))
    if not bank:
        return patched
    injections = manager.create_injections(patched.model)
    if manager.get_hook_count() != len(bank):
        raise ValueError("Some audio LoRA targets were not found in this H3 model.")
    patched.set_injections(PATCH_KEY, injections)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, PATCH_KEY, route.forward)
    weights = comfy.model_patcher.ModelPatcher(bank, model.load_device, model.offload_device)
    patched.set_additional_models(PATCH_KEY, [weights])
    return patched


def load_adapter(model, filename):
    path = folder_paths.get_full_path_or_raise("loras", filename)
    state = comfy.utils.load_torch_file(path, safe_load=True)
    keys = comfy.lora.model_lora_keys_unet(model.model, {})
    adapter = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), keys)
    if not adapter:
        raise ValueError(f"No compatible H3 LoRA weights found in {filename}.")
    return adapter


class H3ModalityLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="H3ExperimentsModalityLoRA",
            display_name="H3 Modality LoRA (Beta)",
            category="MiniMax H3 Experiments/sampling",
            description="One shared H3 pass. Video/text/image context uses the video LoRA; audio token rows replace that contribution with the audio LoRA. Extra low-rank weights use native offloading. Experimental: shared attention and sampling still couple audio and video.",
            inputs=[
                io.Model.Input("model", tooltip="Connect the diffusion model before its speed LoRA. This node replaces that LoRA loader."),
                io.Combo.Input("video_lora", options=names),
                io.Combo.Input("audio_lora", options=names),
                io.Float.Input("video_strength", default=1., min=-10., max=10., step=.01),
                io.Float.Input("audio_strength", default=1., min=-10., max=10., step=.01),
                io.Float.Input("audio_mix", default=1., min=0., max=1., step=.01, display_mode=io.NumberDisplay.slider,
                    tooltip="0: ordinary video LoRA everywhere. 1: replace its contribution on audio rows with the audio LoRA. Text/image conditioning stays on the video LoRA. Does not change the sampler or sigma shifts."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, video_lora, audio_lora, video_strength=1., audio_strength=1., audio_mix=1.):
        video = load_adapter(model, video_lora)
        audio = load_adapter(model, audio_lora) if audio_mix != 0 else {}
        return io.NodeOutput(route_loras(model, video, audio, video_strength, audio_strength, audio_mix))
