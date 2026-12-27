import copy
from functools import partial
import logging
import math
from time import perf_counter

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.sampler_helpers
import comfy.utils
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import FPS, _resize, video_latent_t

from ..conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts
from .continuation import (
    ContinuationPreparation,
    audio_tick,
    av_streams,
    offset_positions,
    output_path,
    resize_source_masks,
    save_state,
    validate_state,
    window_sources,
)
from .flow_continuation import (
    _FlowContinuationSamplerImpl,
    _guider_kind,
    apply_flow_loop_suffix,
    build_flow_prefix_target,
    check_flow_loop_suffix,
    fit_locked_prefix,
    stitch_flow_future,
)
from .regional_attention import join_conditioning


def _seed_hires_stream(target, upscaled, mask):
    """Crossfade editable ramp tokens (0 < mask < 1) into upscaled Pass-1 x0 and fill m==1 body tokens."""
    src = upscaled.to(device=target.device, dtype=target.dtype)
    m = mask.to(device=target.device, dtype=torch.float32)
    full = m >= 1.0 - 1e-6
    ramp = (m > 0.0) & (~full)
    if bool(ramp.any()):
        blended = (target.to(torch.float32) * (1.0 - m) + src.to(torch.float32) * m).to(target.dtype)
        target.copy_(torch.where(ramp, blended, target))
    if bool(full.any()):
        target.copy_(torch.where(full, src, target))


def _resolve_target_size(src_lat_h, src_lat_w, upscale_area_factor, width, height):
    src_w = int(src_lat_w) * 16
    src_h = int(src_lat_h) * 16
    if int(width) > 0 and int(height) > 0:
        target_w = max(32, round(int(width) / 32) * 32)
        target_h = max(32, round(int(height) / 32) * 32)
        return target_w, target_h
    factor = max(1.0, float(upscale_area_factor))
    linear = math.sqrt(factor)
    target_w = max(32, round(src_w * linear / 32.0) * 32)
    target_h = max(32, round(src_h * linear / 32.0) * 32)
    return target_w, target_h


def _upscale_video_latent(upscale_model, video, target_h, target_w):
    size = (int(video.shape[2]), int(target_h) // 16, int(target_w) // 16)
    if size == tuple(video.shape[2:]):
        return video.to(device=comfy.model_management.intermediate_device())
    comfy.model_management.load_models_gpu(
        [upscale_model],
        memory_required=upscale_model.model.memory_required(video.shape, size),
    )
    upscaled = upscale_model.model(
        video.to(device=upscale_model.load_device, dtype=upscale_model.model_dtype()),
        size,
    )
    return upscaled.to(device=comfy.model_management.intermediate_device(), dtype=video.dtype)


def _update_keyframe_list(keyframes, target_h, target_w, upscale_model, reencode_keyframes, upscale_cache):
    lat_h, lat_w = int(target_h) // 16, int(target_w) // 16
    updated = []
    upscaled_count = 0
    dropped_count = 0
    for anchor in keyframes:
        kf_lat = anchor.get("latent")
        if kf_lat is None or tuple(kf_lat.shape[-2:]) == (lat_h, lat_w):
            updated.append(dict(anchor))
            continue
        if not reencode_keyframes:
            dropped_count += 1
            continue
        key = id(kf_lat)
        if key not in upscale_cache:
            upscale_cache[key] = _upscale_video_latent(upscale_model, kf_lat, target_h, target_w)
            upscaled_count += 1
        updated.append({**anchor, "latent": upscale_cache[key]})
    return updated, upscaled_count, dropped_count


def _prepare_hires_sources(sources, video_vae, upscale_model, target_w, target_h, reencode_keyframes):
    """Clone conditioning sources with target-resolution keyframe anchors without reloading Qwen."""
    prepared = []
    reencoded_count = 0
    upscaled_kf_count = 0
    dropped_kf_count = 0
    upscale_cache = {}

    for source in sources:
        new_source = dict(source)
        schedule = source.get(SCHEDULE_KEY)

        if isinstance(schedule, dict) and schedule.get("frame_chain"):
            new_schedule = {k: v for k, v in schedule.items() if k != "cycle_entries"}
            raw_images = schedule.get("source_images_u8")
            entries = schedule.get("entries") or []
            if reencode_keyframes and raw_images:
                count = len(raw_images)
                hires_anchors = []
                for img_idx, img_u8 in enumerate(raw_images):
                    img_f = img_u8.to(dtype=torch.float32).div(255.0)
                    resized = _resize(img_f, target_w, target_h, "disabled" if img_idx == 0 else "center")
                    hires_anchors.append(video_vae.encode(resized))
                reencoded_count += count

                new_entries = []
                for e_idx, (emb, meta) in enumerate(entries):
                    new_meta = dict(meta)
                    orig_kfs = meta.get("minimax_keyframes") or []
                    if len(orig_kfs) == 2:
                        first_idx = e_idx % count
                        second_idx = (e_idx + 1) % count
                        new_meta["minimax_keyframes"] = [
                            {**orig_kfs[0], "latent": hires_anchors[first_idx]},
                            {**orig_kfs[1], "latent": hires_anchors[second_idx]},
                        ]
                    elif orig_kfs:
                        kfs, up_n, drop_n = _update_keyframe_list(
                            orig_kfs, target_h, target_w, upscale_model, True, upscale_cache
                        )
                        new_meta["minimax_keyframes"] = kfs
                        upscaled_kf_count += up_n
                        dropped_kf_count += drop_n
                    new_entries.append([emb, new_meta])
                new_schedule["entries"] = new_entries
                if new_entries and "minimax_keyframes" in new_entries[0][1]:
                    new_source["minimax_keyframes"] = list(new_entries[0][1]["minimax_keyframes"])
            else:
                new_entries = []
                for emb, meta in entries:
                    new_meta = dict(meta)
                    orig_kfs = meta.get("minimax_keyframes") or []
                    if orig_kfs:
                        kfs, up_n, drop_n = _update_keyframe_list(
                            orig_kfs, target_h, target_w, upscale_model, reencode_keyframes, upscale_cache
                        )
                        new_meta["minimax_keyframes"] = kfs
                        upscaled_kf_count += up_n
                        dropped_kf_count += drop_n
                    new_entries.append([emb, new_meta])
                new_schedule["entries"] = new_entries
                if new_entries and "minimax_keyframes" in new_entries[0][1]:
                    new_source["minimax_keyframes"] = list(new_entries[0][1]["minimax_keyframes"])
            new_source[SCHEDULE_KEY] = new_schedule
        else:
            if isinstance(schedule, dict) and schedule.get("entries"):
                new_schedule = {k: v for k, v in schedule.items() if k != "cycle_entries"}
                new_entries = []
                for emb, meta in schedule["entries"]:
                    new_meta = dict(meta)
                    orig_kfs = meta.get("minimax_keyframes") or []
                    if orig_kfs:
                        kfs, up_n, drop_n = _update_keyframe_list(
                            orig_kfs, target_h, target_w, upscale_model, reencode_keyframes, upscale_cache
                        )
                        new_meta["minimax_keyframes"] = kfs
                        upscaled_kf_count += up_n
                        dropped_kf_count += drop_n
                    new_entries.append([emb, new_meta])
                new_schedule["entries"] = new_entries
                new_source[SCHEDULE_KEY] = new_schedule
            orig_kfs = source.get("minimax_keyframes") or []
            if orig_kfs:
                kfs, up_n, drop_n = _update_keyframe_list(
                    orig_kfs, target_h, target_w, upscale_model, reencode_keyframes, upscale_cache
                )
                new_source["minimax_keyframes"] = kfs
                upscaled_kf_count += up_n
                dropped_kf_count += drop_n

        prepared.append(new_source)

    return prepared, reencoded_count, upscaled_kf_count, dropped_kf_count


class H3FlowContinuationHiresPass:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sigmas": ("SIGMAS",),
                "continuation_state": ("H3_CONTINUATION_STATE", {
                    "tooltip": "Continuation state output by H3 Flow Continuation Sampler with capture_split_step > 0 (e.g. 5 for 8-step Turbo or 11 for 20-step).",
                }),
                "upscale_model": ("LATENT_UPSCALE_MODEL", {
                    "tooltip": "MiniMax H3 3D-Conv latent upscaler (minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors).",
                }),
                "video_vae": ("VAE", {
                    "tooltip": "MiniMax H3 Video VAE used to re-encode full-resolution FLF source images as crisp target-resolution keyframe anchors without reloading Qwen3-VL.",
                }),
                "upscale_area_factor": ("FLOAT", {
                    "default": 4.0, "min": 1.0, "max": 4.0, "step": 0.1,
                    "tooltip": "Target pixel-area multiplier relative to Pass 1 (4.0 = 2x width x 2x height, snapped to 32px; e.g. 0.5 MP -> 2.0 MP). Ignored when width and height are both > 0.",
                }),
                "solver": (["euler", "heun", "er_sde"], {
                    "default": "euler",
                    "tooltip": "Exact Diffusion-Forcing solver for the Pass 2 finishing steps. Use euler with the 8-step Turbo LoRA.",
                }),
            },
            "optional": {
                "width": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 32,
                    "tooltip": "Optional explicit target width (0 uses upscale_area_factor).",
                }),
                "height": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 32,
                    "tooltip": "Optional explicit target height (0 uses upscale_area_factor).",
                }),
                "audio_mode": (["lock_pass1", "match_video"], {
                    "default": "lock_pass1",
                    "tooltip": "lock_pass1 locks Pass 1's finished sigma=0 audio across every Pass 2 cycle (zero soundtrack/audio drift). match_video refines audio from each cycle's captured split latent with the same Diffusion-Forcing ramp.",
                }),
                "reencode_keyframes": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Re-encode original full-resolution FLF source photos at the target resolution using video_vae while reusing Pass 1's Qwen embeddings. Turn off to drop low-res keyframe anchors during Pass 2.",
                }),
                "locked_frames": ("INT", {
                    "default": -1, "min": -1, "max": 9999,
                    "tooltip": "Override locked prefix frames for Pass 2 (-1 inherits Pass 1's locked_frames).",
                }),
                "ramp_start_denoise": ("FLOAT", {
                    "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Override Diffusion-Forcing ramp start denoise for Pass 2 (-1.0 inherits Pass 1).",
                }),
                "ramp_end_denoise": ("FLOAT", {
                    "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Override Diffusion-Forcing ramp end denoise for Pass 2 (-1.0 inherits Pass 1).",
                }),
                "save_checkpoints": ("BOOLEAN", {"default": False}),
                "checkpoint_prefix": ("STRING", {"default": "h3_flow_hires/run"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("LATENT", "H3_CONTINUATION_STATE", "STRING")
    RETURN_NAMES = ("full_sequence", "continuation_state", "report")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = (
        "Per-cycle windowed 2K latent hires-fix pass for H3 Flow Continuation Sampler. "
        "Upscales each cycle's captured mid-trajectory x0 (e.g. step 5 of 8 or step 11 of 20) via H3's "
        "3D-Conv latent upscaler, re-encodes original FLF photos at target resolution with zero Qwen reload, "
        "carries finished high-res tails across cycle junctions via Diffusion-Forcing, and locks Pass 1 audio."
    )

    def sample(
        self,
        noise,
        guider,
        sigmas,
        continuation_state,
        upscale_model,
        video_vae,
        upscale_area_factor=4.0,
        solver="euler",
        width=0,
        height=0,
        audio_mode="lock_pass1",
        reencode_keyframes=True,
        locked_frames=-1,
        ramp_start_denoise=-1.0,
        ramp_end_denoise=-1.0,
        save_checkpoints=False,
        checkpoint_prefix="h3_flow_hires/run",
        prompt=None,
        extra_pnginfo=None,
    ):
        kind = _guider_kind(guider)
        model_obj = guider.model_patcher.get_model_object("diffusion_model")
        if not isinstance(model_obj, MiniMaxH3Model):
            raise ValueError("H3 Flow Continuation Hires Pass requires a native MiniMax H3 model.")
        if sigmas.numel() < 2 or float(sigmas[-1].item()) != 0.0:
            raise ValueError("H3 Flow Continuation Hires Pass requires a Pass 2 sigma schedule ending at 0.")
        if audio_mode not in ("lock_pass1", "match_video"):
            raise ValueError("audio_mode must be lock_pass1 or match_video.")
        if not isinstance(continuation_state, dict):
            raise ValueError("Connect continuation_state from H3 Flow Continuation Sampler.")
        if continuation_state.get("initial_frames") is not None:
            raise ValueError("H3 Flow Continuation Hires Pass does not support states started from previous_latent.")

        validate_state(continuation_state)
        if save_checkpoints:
            output_path(checkpoint_prefix)
        split_hires = continuation_state.get("split_hires")
        if not isinstance(split_hires, dict) or not split_hires.get("cycles"):
            raise ValueError(
                "continuation_state has no captured mid-trajectory latents. "
                "Set capture_split_step > 0 (e.g. 5 for 8-step Turbo or 11 for 20-step) on H3 Flow Continuation Sampler."
            )

        split_cycles = split_hires["cycles"]
        cycles = int(continuation_state["completed_cycles"])
        if len(split_cycles) != cycles:
            raise ValueError(
                f"Expected {cycles} captured split cycles in continuation_state, got {len(split_cycles)}."
            )

        full_v, full_a = av_streams(continuation_state["latent"])
        window = int(continuation_state["window_frames"])
        context = int(continuation_state["context_frames"])
        mask_playback = continuation_state.get("mask_playback", "loop")
        ramp_curve = continuation_state.get("ramp_curve", "cosine")
        eff_locked = int(continuation_state.get("locked_frames", 5)) if int(locked_frames) < 0 else int(locked_frames)
        eff_ramp_start = (
            float(continuation_state.get("ramp_start_denoise", 0.15))
            if float(ramp_start_denoise) < 0.0
            else float(ramp_start_denoise)
        )
        eff_ramp_end = (
            float(continuation_state.get("ramp_end_denoise", 0.90))
            if float(ramp_end_denoise) < 0.0
            else float(ramp_end_denoise)
        )
        pass1_audio_ramp = continuation_state.get("audio_ramp_mode", "match_video")

        cycle_windows = [int(c["window_frames"]) for c in split_cycles]
        max_window = max(cycle_windows)
        total_end_frame = int(continuation_state["frames"])
        has_custom_lengths = "cycle_windows" in continuation_state

        src_lat_h, src_lat_w = int(full_v.shape[-2]), int(full_v.shape[-1])
        target_w, target_h = _resolve_target_size(src_lat_h, src_lat_w, upscale_area_factor, width, height)
        lock_frames, lock_v = fit_locked_prefix(eff_locked, context) if cycles > 1 else (0, 0)

        if kind == "regional":
            original_sources = guider.sources
            mask_space = guider.mask_space
        elif kind == "masked":
            original_sources = guider.original_conds["positive"][:guider.condition_count]
            mask_space = guider.mask_space
        else:
            original_sources = guider.original_conds["positive"]
            mask_space = "frames"

        # Phase 1: Re-encode full-res FLF source photos at target resolution (once per unique photo, before DiT).
        prep_started = perf_counter()
        hires_sources, reencoded_n, upscaled_kf_n, dropped_kf_n = _prepare_hires_sources(
            original_sources, video_vae, upscale_model, target_w, target_h, reencode_keyframes
        )
        hires_sources = prepare_prompt_blends(
            hires_sources, cycles, window, context, cycle_windows=cycle_windows
        )
        scheduled = any(source.get(SCHEDULE_KEY) for source in hires_sources)

        # Phase 2: 3D-Conv upscale all cycles' captured split video latents upfront in one GPU load.
        upscaled_videos = [
            _upscale_video_latent(upscale_model, cyc["video"], target_h, target_w)
            for cyc in split_cycles
        ]
        prep_elapsed = perf_counter() - prep_started

        contexts = None
        if scheduled:
            if kind == "regional":
                contexts = guider.original_conds["positive"][0]["cross_attn"].split(guider.lengths, dim=1)
            else:
                contexts = [source["cross_attn"] for source in hires_sources]

        sample_v = upscaled_videos[0]
        sample_a = full_a[..., :audio_tick(cycle_windows[0])]
        sources = (
            resize_source_masks(hires_sources, sample_v, max_window, mask_space)
            if (kind in ("regional", "masked") and cycles > 1)
            else None
        )

        flow_sampler = _FlowContinuationSamplerImpl(solver=solver)
        has_negative = kind == "cfg" and bool(guider.original_conds.get("negative")) and getattr(guider, "cfg", 1.0) != 1.0
        cache_text = (kind != "masked") and (not has_negative)

        steps = sigmas.numel() - 1
        progress = comfy.utils.ProgressBar(cycles * steps)
        current_guider = copy.copy(guider)
        current_guider.original_conds = guider.original_conds.copy()
        current_guider.model_patcher = guider.model_patcher.clone()
        current_guider.model_patcher.model_options = comfy.model_patcher.create_model_options_clone(guider.model_options)
        current_guider.model_options = current_guider.model_patcher.model_options

        if not scheduled:
            if kind == "cfg":
                cond_list = [
                    [s["cross_attn"], {k: v for k, v in s.items() if k not in ("cross_attn", "model_conds", "uuid")}]
                    for s in hires_sources
                ]
                updated = current_guider.original_conds.copy()
                updated["positive"] = comfy.sampler_helpers.convert_cond(cond_list)
                current_guider.original_conds = updated
            elif kind == "masked":
                cond_list = [
                    [s["cross_attn"], {k: v for k, v in s.items() if k not in ("cross_attn", "model_conds", "uuid")}]
                    for s in hires_sources
                ]
                current_guider.set_conds(
                    cond_list, guider.mask_space, guider.blend_mode, guider.overlap_mix, guider.mask_cache_mb
                )
            elif kind == "regional":
                current_guider.sources = hires_sources

        src_w, src_h = src_lat_w * 16, src_lat_h * 16
        kf_note = (
            f"re-encoded {reencoded_n} full-res FLF anchors"
            if reencoded_n
            else (
                f"upscaled {upscaled_kf_n} keyframe anchors"
                if upscaled_kf_n
                else (f"dropped {dropped_kf_n} low-res anchors" if dropped_kf_n else "no keyframe anchors")
            )
        )
        report = [
            f"Flow hires pass ({solver}): {src_w}x{src_h} -> {target_w}x{target_h} "
            f"(area {(target_w * target_h) / max(1, src_w * src_h):.2f}x), {cycles} cycles, "
            f"pass2 steps={steps} (sigma {float(sigmas[0].item()):.4f} -> 0), "
            f"captured at pass1 step {split_hires.get('capture_step')} (sigma={split_hires.get('split_sigma', 0.0):.4f}).",
            f"Carry: context {context}f ({video_latent_t(context)}v), locked {lock_frames}f ({lock_v}v), "
            f"ramp {ramp_curve} [{eff_ramp_start:.2f} -> {eff_ramp_end:.2f}], audio={audio_mode}; "
            f"prep {prep_elapsed:.3f}s ({kf_note}).",
        ]

        hires_state = None
        # Phase 3: Single DiT residency across all Pass 2 cycles.
        with ContinuationPreparation(current_guider.model_patcher, sample_v, sample_a, max_window, cache_text=cache_text) as preparation:
            for index in range(cycles):
                comfy.model_management.throw_exception_if_processing_interrupted()
                started = perf_counter()
                cycle_info = split_cycles[index]
                cycle_window = int(cycle_info["window_frames"])
                start = int(cycle_info["start_frame"])
                closing = bool(cycle_info.get("closing", False))
                is_final = index == cycles - 1
                has_history = hires_state is not None

                up_v = upscaled_videos[index]
                a_start = audio_tick(start)
                a_end = audio_tick(start + cycle_window)
                pass1_cyc_a = full_a[..., a_start:a_end]
                split_cyc_a = cycle_info["audio"]

                plan = None
                suffix_plan = None
                if has_history:
                    cycle_template = {
                        "samples": comfy.nested_tensor.NestedTensor((
                            up_v.new_zeros(up_v.shape),
                            pass1_cyc_a.to(device=up_v.device, dtype=up_v.dtype).new_zeros(pass1_cyc_a.shape),
                        ))
                    }
                    eff_audio_ramp = "locked_context" if audio_mode == "lock_pass1" else pass1_audio_ramp
                    target, plan = build_flow_prefix_target(
                        cycle_template,
                        hires_state["latent"],
                        start,
                        cycle_window,
                        context,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=eff_audio_ramp,
                    )
                    if closing:
                        suffix_plan = apply_flow_loop_suffix(
                            target,
                            hires_state["latent"],
                            context,
                            eff_locked,
                            ramp_curve=ramp_curve,
                            ramp_start_denoise=eff_ramp_start,
                            ramp_end_denoise=eff_ramp_end,
                            audio_ramp_mode=pass1_audio_ramp,
                        )
                        if audio_mode == "lock_pass1" and "opening_editable_a" in cycle_info:
                            # Honor Pass 1's exact loop-audio boundary (including loop_audio_bridge when active).
                            suffix_plan["opening_editable_a"] = max(
                                int(suffix_plan["opening_editable_a"]),
                                int(cycle_info["opening_editable_a"]),
                            )
                    target_video, target_audio = av_streams(target)
                    video_mask, audio_mask = target["noise_mask"].tensors

                    # Crossfade editable ramp tokens (0 < m < 1) smoothly from carried 2K context into
                    # this cycle's upscaled Pass-1 split x0, while keeping locked m==0 anchors bit-exact
                    # and seeding the m==1 body directly from upscaled split x0.
                    _seed_hires_stream(target_video, up_v, video_mask)

                    at_ctx = plan["audio_steps"]
                    if audio_mode == "lock_pass1":
                        target_audio[..., at_ctx:] = pass1_cyc_a[..., at_ctx:].to(target_audio)
                        audio_mask.zero_()
                    else:
                        _seed_hires_stream(target_audio, split_cyc_a, audio_mask)
                else:
                    target_video = up_v.clone()
                    video_mask = target_video.new_ones((1, 1, *target_video.shape[2:]), dtype=torch.float32)
                    if audio_mode == "lock_pass1":
                        target_audio = pass1_cyc_a.to(device=target_video.device, dtype=target_video.dtype).clone()
                        audio_mask = target_audio.new_zeros((1, 1, *target_audio.shape[2:]), dtype=torch.float32)
                    else:
                        target_audio = split_cyc_a.to(device=target_video.device, dtype=target_video.dtype).clone()
                        audio_mask = target_audio.new_ones((1, 1, *target_audio.shape[2:]), dtype=torch.float32)
                    target = {
                        "samples": comfy.nested_tensor.NestedTensor((target_video, target_audio)),
                        "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask)),
                    }

                prompt_choices = None
                if scheduled:
                    metadata = (
                        window_sources(sources, start, cycle_window, mask_space, mask_playback)
                        if (has_history and sources is not None)
                        else hires_sources
                    )
                    conditioning = [
                        [embedding, {k: v for k, v in source.items() if k not in ("cross_attn", "model_conds", "uuid")}]
                        for embedding, source in zip(contexts, metadata)
                    ]
                    conditioning, prompt_choices = select_prompts(conditioning, index, cycles)
                    prompt_key = tuple(id(entry[0]) for entry in conditioning)
                    if kind == "masked":
                        current_guider.set_conds(
                            conditioning, guider.mask_space, guider.blend_mode, guider.overlap_mix, guider.mask_cache_mb
                        )
                        preparation.set_prompt_context(prompt_key)
                    elif kind == "regional":
                        joined, lengths, owners = join_conditioning(conditioning)
                        current_guider.set_regions(
                            conditioning, lengths, owners, guider.mask_space, guider.query_chunk, guider.mask_cache_mb
                        )
                        current_guider.inner_set_conds({"positive": joined})
                        preparation.set_prompt_context(prompt_key, lengths)
                    else:
                        updated = current_guider.original_conds.copy()
                        updated["positive"] = comfy.sampler_helpers.convert_cond(conditioning)
                        current_guider.original_conds = updated
                        preparation.set_prompt_context(prompt_key)

                if has_history:
                    if not scheduled and sources is not None:
                        windowed = window_sources(sources, start, cycle_window, mask_space, mask_playback)
                        if kind == "masked":
                            current_guider.original_conds["positive"] = [
                                *windowed,
                                *guider.original_conds["positive"][guider.condition_count:],
                            ]
                        elif kind == "regional":
                            current_guider.sources = windowed
                    current_guider.model_patcher.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock")
                    current_guider.model_patcher.add_wrapper_with_key(
                        WrappersMP.DIFFUSION_MODEL,
                        "h3_continuation_clock",
                        partial(offset_positions, start_frame=start),
                    )

                cycle_to = current_guider.model_options.setdefault("transformer_options", {})
                cycle_to["h3_continuation_start_frame"] = int(start)
                cycle_to["h3_continuation_total_frames"] = int(total_end_frame)

                current_noise = copy.copy(noise)
                current_noise.seed = (noise.seed + index) % (2**64)

                def callback(step, x0, x, total_steps):
                    progress.update_absolute(index * steps + step + 1)

                sample_started = perf_counter()
                samples = current_guider.sample(
                    current_noise.generate_noise(target),
                    target["samples"],
                    flow_sampler,
                    sigmas,
                    denoise_mask=target.get("noise_mask"),
                    callback=callback,
                    disable_pbar=True,
                    seed=current_noise.seed,
                )
                result = {"samples": samples.to(comfy.model_management.intermediate_device())}
                sample_finished = perf_counter()

                errors = ""
                if closing and suffix_plan is not None:
                    open_v_err, open_a_err = check_flow_loop_suffix(hires_state["latent"], result, context, suffix_plan)
                    errors = f"; locked-opening max error video={open_v_err:.3g}, audio={open_a_err:.3g}"
                if has_history and plan is not None:
                    result, v_err, a_err = stitch_flow_future(hires_state["latent"], result, plan)
                    ramp_str = ",".join(f"{w:.2f}" for w in plan["video_ramp"])
                    errors += (
                        f"; locked-prefix max error video={v_err:.3g}, audio={a_err:.3g}"
                        f"; carry v={plan['locked_v']}lock+{plan['editable_v']}ramp [{ramp_str}], "
                        f"a={plan['locked_a']}lock+{plan['editable_a']}ramp"
                    )

                new_state = {
                    "latent": result,
                    "frames": start + cycle_window,
                    "completed_cycles": index + 1,
                    "window_frames": window,
                    "context_frames": context,
                    "mask_playback": mask_playback,
                    "last_seed": current_noise.seed,
                    "model_clock": "window_local",
                    "flow_continuation": True,
                    "flow_hires": True,
                    "target_width": int(target_w),
                    "target_height": int(target_h),
                    "locked_frames": lock_frames,
                    "ramp_curve": ramp_curve,
                    "ramp_start_denoise": float(eff_ramp_start),
                    "ramp_end_denoise": float(eff_ramp_end),
                    "audio_ramp_mode": "locked_context" if audio_mode == "lock_pass1" else pass1_audio_ramp,
                    "solver": solver,
                }
                if has_custom_lengths:
                    new_state["cycle_windows"] = list(cycle_windows[: index + 1])
                if closing:
                    new_state.update(loop_closed=True, loop_window_frames=cycle_window, loop_trim_frames=context)
                elif is_final and cycle_window != window and not has_custom_lengths:
                    new_state["final_window_frames"] = cycle_window
                hires_state = new_state
                validate_state(hires_state)

                save_started = perf_counter()
                checkpoint = (
                    save_state(hires_state, checkpoint_prefix, prompt, extra_pnginfo)
                    if save_checkpoints
                    else None
                )
                saved = perf_counter() - save_started
                carry = (sample_started - started) + (save_started - sample_finished)
                line = (
                    f"Hires cycle {index + 1}/{cycles}: start frame {start}; total {hires_state['frames']}f "
                    f"/ {hires_state['frames'] / FPS:.3f}s{errors}; sampling {sample_finished - sample_started:.3f}s, "
                    f"carry/merge {carry:.3f}s"
                )
                if checkpoint:
                    line += f", checkpoint {saved:.3f}s"
                if prompt_choices is not None:
                    line += "; prompts " + ", ".join(f"{b + 1}={ch}" for b, ch in enumerate(prompt_choices))
                if checkpoint:
                    line += "\n" + checkpoint
                report.append(line)
                logging.info("[H3 flow hires] %s", line)

        return (hires_state["latent"], hires_state, "\n".join(report))
