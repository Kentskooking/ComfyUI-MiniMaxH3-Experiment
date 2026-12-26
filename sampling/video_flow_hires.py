"""Per-transition 2K latent hires-fix pass for H3 Video Flow Sampler."""

import copy
from functools import partial
import logging
import math
from time import perf_counter

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.sampler_helpers
import comfy.utils
import latent_preview
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import FPS

from ..conditioning.video_flow import VIDEO_FLOW_KEY
from .continuation import audio_tick, av_streams, frame_count
from .flow_continuation import (
    _FlowContinuationSamplerImpl,
    _guider_kind,
    _snap_bridge_grid,
    apply_flow_loop_suffix,
    audio_tick_offset_only,
    build_flow_prefix_target,
    build_flow_seam_target,
    check_flow_loop_suffix,
    stitch_flow_bridge,
    stitch_flow_future,
)
from .rf_inversion import _resize_frames
from .video_flow_sampler import (
    _extract_video_flow,
    _fit_clip_context,
    _make_suffix_target,
    _make_template,
    _stitch_image_to_video_cycle0,
)


def _resolve_video_flow_target_size(src_w, src_h, upscale_area_factor, width, height):
    if int(width) > 0 and int(height) > 0:
        return (
            max(32, round(int(width) / 32) * 32),
            max(32, round(int(height) / 32) * 32),
        )
    linear = math.sqrt(max(1.0, float(upscale_area_factor)))
    return (
        max(32, round(int(src_w) * linear / 32.0) * 32),
        max(32, round(int(src_h) * linear / 32.0) * 32),
    )


def _upscale_video_to_shape(upscale_model, video, target_lat_h, target_lat_w):
    size = (int(video.shape[2]), int(target_lat_h), int(target_lat_w))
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


def _reencode_hires_clips(clips, video_vae, target_w, target_h, device):
    hires_clips = []
    for idx, clip in enumerate(clips):
        src_u8 = clip.get("source_frames_u8")
        if src_u8 is None:
            raise ValueError(
                f"Clip {idx + 1} has no retained full-resolution frames. "
                "Re-run H3 Video Flow Schedule to populate source_frames_u8."
            )
        frames_f = src_u8.to(dtype=torch.float32).div(255.0)
        fitted = _resize_frames(frames_f, target_w, target_h, "center_crop")
        if clip["kind"] == "video":
            v_lat = video_vae.encode(fitted)
            if v_lat.ndim != 5 or v_lat.shape[1] != 24:
                raise ValueError(
                    f"Expected MiniMax H3 video VAE latent [B, 24, T, H, W] for clip {idx + 1}, "
                    f"got {tuple(v_lat.shape)}."
                )
            _, a_lat = av_streams(clip["latent"])
            packed = {
                "samples": comfy.nested_tensor.NestedTensor((
                    v_lat.to(device=device),
                    a_lat.to(device=device),
                ))
            }
            hires_clips.append({"kind": "video", "latent": packed, "frames": int(clip["frames"])})
        else:
            anchor = video_vae.encode(fitted[:1]).to(device=device)
            hires_clips.append({"kind": "image", "anchor": anchor})
    return hires_clips


def _clip_spatial_shape(hires_clips):
    for clip in hires_clips:
        if clip["kind"] == "video":
            v, _ = av_streams(clip["latent"])
            return int(v.shape[-2]), int(v.shape[-1])
        return int(clip["anchor"].shape[-2]), int(clip["anchor"].shape[-1])
    raise ValueError("H3 Video Flow Hires Pass requires at least one clip or image.")


class H3VideoFlowHiresPass:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sigmas": ("SIGMAS",),
                "continuation_state": ("H3_CONTINUATION_STATE", {
                    "tooltip": "Continuation state output by H3 Video Flow Sampler with capture_split_step > 0 (e.g. 5 for 8-step Turbo or 11 for 20-step).",
                }),
                "upscale_model": ("LATENT_UPSCALE_MODEL", {
                    "tooltip": "MiniMax H3 3D-Conv latent upscaler (minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors).",
                }),
                "video_vae": ("VAE", {
                    "tooltip": "MiniMax H3 Video VAE used to re-encode the original full-resolution clips/images at target 2K resolution without reloading Qwen3-VL.",
                }),
                "upscale_area_factor": ("FLOAT", {
                    "default": 4.0, "min": 1.0, "max": 4.0, "step": 0.1,
                    "tooltip": "Target pixel-area multiplier relative to Pass 1 (4.0 = 2x width x 2x height, snapped to 32px; e.g. 576x1024 -> 1152x2048). Ignored when width and height are both > 0.",
                }),
                "solver": (["euler", "heun", "er_sde"], {
                    "default": "euler",
                    "tooltip": "Exact Diffusion-Forcing solver for Pass 2 finishing steps. Use euler with Turbo 8-step.",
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
                    "tooltip": "lock_pass1 locks Pass 1's finished bridged audio across every transition (zero audio drift). match_video refines bridged audio alongside video.",
                }),
                "locked_frames": ("INT", {
                    "default": -1, "min": -1, "max": 9999,
                    "tooltip": "Override locked boundary frames for Pass 2 (-1 inherits Pass 1).",
                }),
                "ramp_start_denoise": ("FLOAT", {
                    "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Override Diffusion-Forcing ramp start denoise for Pass 2 (-1.0 inherits Pass 1).",
                }),
                "ramp_end_denoise": ("FLOAT", {
                    "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Override Diffusion-Forcing ramp end denoise for Pass 2 (-1.0 inherits Pass 1).",
                }),
            },
        }

    RETURN_TYPES = ("LATENT", "H3_CONTINUATION_STATE", "STRING")
    RETURN_NAMES = ("output", "continuation_state", "report")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = (
        "Per-transition 2K latent hires-fix pass for H3 Video Flow Sampler. "
        "Re-encodes the original full-resolution video clips/images at target 2K resolution (zero Qwen reload), "
        "3D-Conv upscales each transition's captured mid-trajectory x0 (e.g. step 5 of 8), anchors both sides "
        "of every bridge to the true 2K clip tails/heads, refines only the finishing steps, and locks Pass 1 audio."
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
        locked_frames=-1,
        ramp_start_denoise=-1.0,
        ramp_end_denoise=-1.0,
    ):
        kind = _guider_kind(guider)
        if kind != "cfg":
            raise ValueError("H3 Video Flow Hires Pass requires BasicGuider or CFGGuider.")
        model_obj = guider.model_patcher.get_model_object("diffusion_model")
        if not isinstance(model_obj, MiniMaxH3Model):
            raise ValueError("H3 Video Flow Hires Pass requires a native MiniMax H3 model.")
        if sigmas.numel() < 2 or float(sigmas[-1].item()) != 0.0:
            raise ValueError("H3 Video Flow Hires Pass requires a Pass 2 sigma schedule ending at 0.")
        if audio_mode not in ("lock_pass1", "match_video"):
            raise ValueError("audio_mode must be lock_pass1 or match_video.")
        if not isinstance(continuation_state, dict) or not continuation_state.get("video_flow"):
            raise ValueError("Connect continuation_state from H3 Video Flow Sampler.")

        split_hires = continuation_state.get("split_hires")
        if not isinstance(split_hires, dict) or not split_hires.get("transitions"):
            raise ValueError(
                "continuation_state has no captured mid-trajectory transitions. "
                "Set capture_split_step > 0 (e.g. 5 for 8-step Turbo or 11 for 20-step) on H3 Video Flow Sampler."
            )

        schedule = _extract_video_flow(guider)
        orig_clips = schedule["clips"]
        entries = schedule["entries"]
        default_window = int(schedule["window_frames"])
        cycle_lengths = schedule.get("cycle_lengths")
        loop_all = bool(schedule.get("loop_all", False))
        reanchor_junction = bool(schedule.get("reanchor_junction", False))
        transitions = schedule.get("transitions") or [
            {
                "kind": "loop" if (loop_all and i == len(entries) - 1) else "bridge",
                "from": min(i, len(orig_clips) - 1),
                "to": (i + 1) % len(orig_clips),
            }
            for i in range(len(entries))
        ]

        split_transitions = split_hires["transitions"]
        total_cycles = int(continuation_state["completed_cycles"])
        if len(split_transitions) != total_cycles:
            raise ValueError(
                f"Expected {total_cycles} captured split transitions in continuation_state, got {len(split_transitions)}."
            )

        context_frames = int(continuation_state.get("context_frames", 22))
        eff_locked = int(continuation_state.get("locked_frames", 5)) if int(locked_frames) < 0 else int(locked_frames)
        ramp_curve = continuation_state.get("ramp_curve", "cosine")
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

        src_w, src_h = int(schedule["width"]), int(schedule["height"])
        target_w, target_h = _resolve_video_flow_target_size(src_w, src_h, upscale_area_factor, width, height)
        device = comfy.model_management.intermediate_device()

        # Phase 1: Re-encode full-res clips/images once at target resolution (zero Qwen reload).
        prep_started = perf_counter()
        hires_clips = _reencode_hires_clips(orig_clips, video_vae, target_w, target_h, device)
        target_lat_h, target_lat_w = _clip_spatial_shape(hires_clips)

        # Phase 2: 3D-Conv upscale all captured transition split video latents upfront in one GPU load.
        upscaled_videos = [
            _upscale_video_to_shape(upscale_model, tr_info["video"], target_lat_h, target_lat_w)
            for tr_info in split_transitions
        ]
        prep_elapsed = perf_counter() - prep_started

        _, full_a = av_streams(continuation_state["latent"])
        tmpl_audio = full_a.new_zeros((1, 32, 2, 1))
        flow_sampler = _FlowContinuationSamplerImpl(solver=solver)
        steps = int(sigmas.numel()) - 1
        progress = comfy.utils.ProgressBar(total_cycles * steps)

        has_extend_open = bool(transitions and transitions[0]["kind"] == "extend_open")
        if hires_clips[0]["kind"] == "video" and not has_extend_open:
            chain = hires_clips[0]["latent"]
            chain_frames = int(hires_clips[0]["frames"])
            opening_latent = hires_clips[0]["latent"]
            opening_frames = chain_frames
        else:
            chain = None
            chain_frames = 0
            opening_latent = None
            opening_frames = 0

        loop_trim_frames = 0
        report = [
            f"Video flow hires pass ({solver}): {src_w}x{src_h} -> {target_w}x{target_h} "
            f"(area {(target_w * target_h) / max(1, src_w * src_h):.2f}x), {total_cycles} transitions, "
            f"pass2 steps={steps} (sigma {float(sigmas[0].item()):.4f} -> 0), "
            f"captured at pass1 step {split_hires.get('capture_step')} (sigma={split_hires.get('split_sigma', 0.0):.4f}), "
            f"audio={audio_mode}; prep {prep_elapsed:.3f}s ({len(hires_clips)} clips/images re-encoded).",
        ]

        # Phase 3: Per-transition 2K Diffusion-Forcing refinement anchored to full-res clips.
        for index in range(total_cycles):
            tr = transitions[index]
            tr_info = split_transitions[index]
            tr_kind = tr["kind"]
            from_index = tr.get("from")
            next_index = tr.get("to")
            cur_clip = hires_clips[int(from_index)] if from_index is not None else None
            next_clip = hires_clips[int(next_index)] if next_index is not None else None
            is_closing = tr_kind == "loop"
            is_extend = tr_kind == "extend"
            is_extend_open = tr_kind == "extend_open"
            req_window = int(cycle_lengths[index]) if cycle_lengths else default_window

            entry_ctx, entry_meta = entries[index]
            cond_meta = {k: v for k, v in entry_meta.items() if k != VIDEO_FLOW_KEY}
            keyframes = []

            current_guider = copy.copy(guider)
            current_guider.model_patcher = guider.model_patcher.clone()
            current_guider.model_patcher.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock")

            plan = None
            suffix_plan = None
            mode_tag = ""
            start_frame = 0
            ctx_a = 0
            ctx_b = 0
            zero_gap = False

            if is_extend_open:
                if next_clip["kind"] == "image":
                    window = _snap_bridge_grid(req_window, 22)
                    keyframes.append({"resolved_frame_index": window - 1, "latent": next_clip["anchor"]})
                    target = _make_template(next_clip["anchor"], tmpl_audio, window, audio_tick(window))
                    mode_tag = f"extend open->img ({window}f)"
                else:
                    b_video, b_audio = av_streams(next_clip["latent"])
                    b_frames = int(next_clip["frames"])
                    ctx_b = _fit_clip_context(context_frames, b_frames)
                    window = _snap_bridge_grid(req_window, ctx_b + 17)
                    gap = window - ctx_b
                    total_frames = gap + b_frames
                    win_ticks = audio_tick(total_frames) - b_audio.shape[-1] + audio_tick(ctx_b)
                    target = _make_suffix_target(b_video, b_audio, window, win_ticks)
                    suffix_plan = apply_flow_loop_suffix(
                        target,
                        next_clip["latent"],
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                    )
                    mode_tag = f"extend open (+{gap}f before clip {b_frames}f, ctxB={ctx_b}f)"
            elif chain is None:
                keyframes.append({"resolved_frame_index": 0, "latent": cur_clip["anchor"]})
                if next_clip["kind"] == "image":
                    window = _snap_bridge_grid(req_window, 22)
                    keyframes.append({"resolved_frame_index": window - 1, "latent": next_clip["anchor"]})
                    target = _make_template(next_clip["anchor"], tmpl_audio, window, audio_tick(window))
                    mode_tag = f"img->img ({window}f)"
                else:
                    b_video, b_audio = av_streams(next_clip["latent"])
                    b_frames = int(next_clip["frames"])
                    ctx_b = _fit_clip_context(context_frames, b_frames)
                    window = _snap_bridge_grid(req_window, ctx_b + 17)
                    gap = window - ctx_b
                    total_frames = gap + b_frames
                    win_ticks = audio_tick(total_frames) - b_audio.shape[-1] + audio_tick(ctx_b)
                    target = _make_suffix_target(b_video, b_audio, window, win_ticks)
                    suffix_plan = apply_flow_loop_suffix(
                        target,
                        next_clip["latent"],
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                    )
                    mode_tag = f"img->vid (gap {gap}f + clip {b_frames}f, ctxB={ctx_b}f)"
            elif is_closing:
                a_video, a_audio = av_streams(chain)
                open_src = opening_latent if hires_clips[0]["kind"] == "video" else chain
                open_len = opening_frames if hires_clips[0]["kind"] == "video" else chain_frames
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                ctx_b = _fit_clip_context(context_frames, open_len)
                zero_gap = req_window <= 0 and hires_clips[0]["kind"] == "video"
                if zero_gap:
                    window = ctx_a + ctx_b - 5
                    start_frame = chain_frames - ctx_a
                    total_frames = start_frame + window
                    win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                    tmpl = _make_template(a_video, a_audio, window, win_ticks)
                    target, plan, suffix_plan = build_flow_seam_target(
                        tmpl,
                        chain,
                        open_src,
                        start_frame,
                        window,
                        ctx_a,
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                        audio_window_ticks=win_ticks,
                    )
                    mode_tag = f"loop seam (zero-gap, ctx={ctx_a}/{ctx_b}f, trim={ctx_b}f)"
                else:
                    if hires_clips[0]["kind"] == "image" and not cycle_lengths:
                        window = _snap_bridge_grid(req_window + ctx_b + 12, ctx_a + ctx_b + 12)
                    else:
                        window = _snap_bridge_grid(req_window, ctx_a + ctx_b + 12)
                    start_frame = chain_frames - ctx_a
                    total_frames = start_frame + window
                    win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                    tmpl = _make_template(a_video, a_audio, window, win_ticks)
                    target, plan = build_flow_prefix_target(
                        tmpl,
                        chain,
                        start_frame,
                        window,
                        ctx_a,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                        audio_window_ticks=win_ticks,
                    )
                    suffix_plan = apply_flow_loop_suffix(
                        target,
                        open_src,
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                    )
                    gap = window - ctx_a - ctx_b
                    mode_tag = f"loop close ({gap}f free, ctx={ctx_a}/{ctx_b}f, trim={ctx_b}f)"
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
            elif is_extend:
                a_video, a_audio = av_streams(chain)
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                window = _snap_bridge_grid(req_window, ctx_a + 17)
                start_frame = chain_frames - ctx_a
                total_frames = start_frame + window
                win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                if cur_clip["kind"] == "image" and reanchor_junction:
                    keyframes.append({"resolved_frame_index": ctx_a - 1, "latent": cur_clip["anchor"]})
                tmpl = _make_template(a_video, a_audio, window, win_ticks)
                target, plan = build_flow_prefix_target(
                    tmpl,
                    chain,
                    start_frame,
                    window,
                    ctx_a,
                    eff_locked,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=eff_ramp_start,
                    ramp_end_denoise=eff_ramp_end,
                    audio_ramp_mode=pass1_audio_ramp,
                    audio_window_ticks=win_ticks,
                )
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
                mode_tag = f"extend (+{window - ctx_a}f new, ctxA={ctx_a}f)"
            elif next_clip["kind"] == "video":
                a_video, a_audio = av_streams(chain)
                b_video, b_audio = av_streams(next_clip["latent"])
                b_frames = int(next_clip["frames"])
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                ctx_b = _fit_clip_context(context_frames, b_frames)
                zero_gap = req_window <= 0
                if zero_gap:
                    window = ctx_a + ctx_b - 5
                    gap = -5
                else:
                    window = _snap_bridge_grid(req_window, ctx_a + ctx_b + 12)
                    gap = window - ctx_a - ctx_b
                total_frames = chain_frames + gap + b_frames
                start_frame = chain_frames - ctx_a
                carried_a = a_audio.shape[-1] - audio_tick(start_frame)
                open_a = audio_tick(ctx_b)
                win_ticks = audio_tick(total_frames) - a_audio.shape[-1] - b_audio.shape[-1] + carried_a + open_a
                common_v_dtype = torch.promote_types(a_video.dtype, b_video.dtype)
                common_a_dtype = torch.promote_types(a_audio.dtype, b_audio.dtype)
                tmpl = _make_template(a_video, a_audio, window, win_ticks, v_dtype=common_v_dtype, a_dtype=common_a_dtype)
                if zero_gap:
                    target, plan, suffix_plan = build_flow_seam_target(
                        tmpl,
                        chain,
                        next_clip["latent"],
                        start_frame,
                        window,
                        ctx_a,
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                        audio_window_ticks=win_ticks,
                    )
                    mode_tag = f"vid->vid seam (zero-gap, +clip {b_frames}f -5f, ctx={ctx_a}/{ctx_b}f)"
                else:
                    target, plan = build_flow_prefix_target(
                        tmpl,
                        chain,
                        start_frame,
                        window,
                        ctx_a,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                        audio_window_ticks=win_ticks,
                    )
                    suffix_plan = apply_flow_loop_suffix(
                        target,
                        next_clip["latent"],
                        ctx_b,
                        eff_locked,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=eff_ramp_start,
                        ramp_end_denoise=eff_ramp_end,
                        audio_ramp_mode=pass1_audio_ramp,
                    )
                    mode_tag = f"vid->vid (gap {gap}f + clip {b_frames}f, ctx={ctx_a}/{ctx_b}f)"
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
            else:
                a_video, a_audio = av_streams(chain)
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                window = _snap_bridge_grid(req_window, ctx_a + 17)
                start_frame = chain_frames - ctx_a
                total_frames = start_frame + window
                win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                if cur_clip["kind"] == "image" and reanchor_junction:
                    keyframes.append({"resolved_frame_index": ctx_a - 1, "latent": cur_clip["anchor"]})
                keyframes.append({"resolved_frame_index": window - 1, "latent": next_clip["anchor"]})
                tmpl = _make_template(a_video, a_audio, window, win_ticks)
                target, plan = build_flow_prefix_target(
                    tmpl,
                    chain,
                    start_frame,
                    window,
                    ctx_a,
                    eff_locked,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=eff_ramp_start,
                    ramp_end_denoise=eff_ramp_end,
                    audio_ramp_mode=pass1_audio_ramp,
                    audio_window_ticks=win_ticks,
                )
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
                mode_tag = f"chain->img ({window - ctx_a}f new, ctxA={ctx_a}f)"

            # Seed the unconstrained bridge body from this transition's 2K upscaled split x0
            # while preserving the carried 2K clip boundaries on both sides!
            up_v = upscaled_videos[index]
            target_video, target_audio = av_streams(target)
            if "noise_mask" not in target:
                target_video.copy_(up_v.to(target_video))
                video_mask = target_video.new_ones((1, 1, *target_video.shape[2:]), dtype=torch.float32)
                if audio_mode == "lock_pass1":
                    target_audio.copy_(tr_info["sampled_audio"].to(target_audio))
                    audio_mask = target_audio.new_zeros((1, 1, *target_audio.shape[2:]), dtype=torch.float32)
                else:
                    target_audio.copy_(tr_info["audio"].to(target_audio))
                    audio_mask = target_audio.new_ones((1, 1, *target_audio.shape[2:]), dtype=torch.float32)
                target["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
            else:
                video_mask, audio_mask = target["noise_mask"].tensors
                if zero_gap and plan is not None:
                    left_only_v = plan["video_steps"] - 2
                    target_video[:, :, left_only_v : plan["video_steps"]] = up_v[
                        :, :, left_only_v : plan["video_steps"]
                    ].to(target_video)
                else:
                    body_start_v = plan["video_steps"] if plan is not None else 0
                    vt_right = (
                        suffix_plan["opening_locked_v"] + suffix_plan["opening_editable_v"]
                        if suffix_plan is not None
                        else 0
                    )
                    body_end_v = target_video.shape[2] - vt_right
                    if body_end_v > body_start_v:
                        target_video[:, :, body_start_v:body_end_v] = up_v[:, :, body_start_v:body_end_v].to(target_video)

                if audio_mode == "lock_pass1":
                    lock_left_a = plan["locked_a"] if plan is not None else 0
                    lock_right_a = suffix_plan["opening_locked_a"] if suffix_plan is not None else 0
                    end_a = target_audio.shape[-1] - lock_right_a
                    if end_a > lock_left_a:
                        target_audio[..., lock_left_a:end_a] = tr_info["sampled_audio"][..., lock_left_a:end_a].to(
                            target_audio
                        )
                    audio_mask.zero_()
                elif not zero_gap:
                    body_start_a = plan["audio_steps"] if plan is not None else 0
                    at_right = (
                        suffix_plan["opening_locked_a"] + suffix_plan["opening_editable_a"]
                        if suffix_plan is not None
                        else 0
                    )
                    body_end_a = target_audio.shape[-1] - at_right
                    if body_end_a > body_start_a:
                        target_audio[..., body_start_a:body_end_a] = tr_info["audio"][..., body_start_a:body_end_a].to(
                            target_audio
                        )

            if keyframes:
                cond_meta["minimax_keyframes"] = keyframes
            else:
                cond_meta.pop("minimax_keyframes", None)

            updated_conds = current_guider.original_conds.copy()
            updated_conds["positive"] = comfy.sampler_helpers.convert_cond([[entry_ctx, cond_meta]])
            current_guider.original_conds = updated_conds

            current_noise = copy.copy(noise)
            current_noise.seed = (int(noise.seed) + index) % (2**64)
            preview_cb = latent_preview.prepare_callback(current_guider.model_patcher, steps)

            def callback(step, x0, x, total_steps):
                if preview_cb is not None:
                    preview_cb(step, x0, x, total_steps)
                progress.update_absolute(index * steps + step + 1)

            started = perf_counter()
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
            elapsed = perf_counter() - started
            sampled = {"samples": samples.to(device=device)}

            err_note = ""
            if is_extend_open or chain is None:
                if next_clip["kind"] == "image":
                    chain = sampled
                    chain_frames = frame_count(av_streams(chain)[0])
                else:
                    chain, sv_err, sa_err = _stitch_image_to_video_cycle0(sampled, next_clip["latent"], suffix_plan)
                    chain_frames = frame_count(av_streams(chain)[0])
                    err_note = f" | lock err B(v={sv_err:.3g}, a={sa_err:.3g})"
                opening_latent = chain
                opening_frames = chain_frames
            elif is_closing:
                open_src = opening_latent if hires_clips[0]["kind"] == "video" else chain
                ov_err, oa_err = check_flow_loop_suffix(open_src, sampled, ctx_b, suffix_plan)
                chain, pv_err, pa_err = stitch_flow_future(chain, sampled, plan)
                chain_frames = frame_count(av_streams(chain)[0])
                loop_trim_frames = ctx_b
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g}) Open(v={ov_err:.3g}, a={oa_err:.3g})"
            elif is_extend:
                chain, pv_err, pa_err = stitch_flow_future(chain, sampled, plan)
                chain_frames = frame_count(av_streams(chain)[0])
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g})"
            elif next_clip["kind"] == "video":
                chain, pv_err, pa_err, sv_err, sa_err = stitch_flow_bridge(
                    chain, sampled, next_clip["latent"], plan, suffix_plan
                )
                chain_frames = frame_count(av_streams(chain)[0])
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g}) B(v={sv_err:.3g}, a={sa_err:.3g})"
            else:
                chain, pv_err, pa_err = stitch_flow_future(chain, sampled, plan)
                chain_frames = frame_count(av_streams(chain)[0])
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g})"

            if is_extend_open:
                label = f"Hires Extend {index + 1} (before clip {int(next_index) + 1})"
            elif is_extend:
                label = f"Hires Extend {index + 1} (after clip {int(from_index) + 1})"
            else:
                label = f"Hires Bridge {index + 1} (clip {int(from_index) + 1}->{int(next_index) + 1})"
            line = (
                f"{label}: {mode_tag}, win={window}f | "
                f"total {chain_frames}f ({chain_frames / FPS:.3f}s){err_note} | {elapsed:.2f}s"
            )
            report.append(line)
            logging.info("[H3 video flow hires] %s", line)

        hires_state = {
            "latent": chain,
            "frames": chain_frames,
            "completed_cycles": total_cycles,
            "window_frames": default_window,
            "context_frames": context_frames,
            "locked_frames": eff_locked,
            "ramp_curve": ramp_curve,
            "ramp_start_denoise": float(eff_ramp_start),
            "ramp_end_denoise": float(eff_ramp_end),
            "audio_ramp_mode": "locked_context" if audio_mode == "lock_pass1" else pass1_audio_ramp,
            "solver": solver,
            "flow_continuation": True,
            "video_flow": True,
            "flow_hires": True,
            "target_width": int(target_w),
            "target_height": int(target_h),
            "loop_closed": bool(loop_all and total_cycles == len(entries)),
        }
        if hires_state["loop_closed"]:
            hires_state["loop_trim_frames"] = loop_trim_frames
        return (chain, hires_state, "\n".join(report))
