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
import comfy.samplers
import comfy.utils
from comfy.ldm.minimax.model import (
    FRAME_PER_TOKEN,
    FRAME_RESCALE,
    MiniMaxH3Model,
    PackedLayout,
    VISUAL_COND_TIMESTEP,
    time_shift_sigma,
)
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t

from ..conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts
from .continuation import (
    ContinuationPreparation,
    audio_tick,
    av_streams,
    frame_count,
    offset_positions,
    resize_source_masks,
    save_state,
    validate_state,
    window_sources,
)
from .masked_guider import H3MaskedGuider
from .regional_attention import H3RegionalGuider, join_conditioning


VIDEO_MASK_QUANT = 64
AUDIO_MASK_QUANT = 16


def fit_flow_context(requested, window):
    """Snap carried context to any native H3 5 + 17*k tail boundary strictly below window."""
    cap = min(int(requested), window - 1)
    if cap < 5:
        raise ValueError("Flow continuation needs a window of at least 22 frames and at least 5 context frames.")
    return 5 + (cap - 5) // 17 * 17


def fit_locked_prefix(requested, context):
    """Snap locked leading context frames to the nearest H3 latent boundary within context."""
    target = max(0, min(int(requested), context))
    steps = video_latent_t(context)
    boundaries = [0]
    total = 0
    for row in range(steps):
        total += FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)]
        boundaries.append(total)
    best_steps, best_frames = min(enumerate(boundaries), key=lambda item: (abs(item[1] - target), item[0]))
    return best_frames, best_steps


def fit_locked_suffix(requested, context):
    """Snap locked trailing opening-context frames (for loop closure) to the nearest H3 latent boundary."""
    target = max(0, min(int(requested), context))
    steps = video_latent_t(context)
    boundaries = [0]
    total = 0
    for offset in range(1, steps + 1):
        total += FRAME_PER_TOKEN[(steps - offset) % len(FRAME_PER_TOKEN)]
        boundaries.append(total)
    best_steps, best_frames = min(enumerate(boundaries), key=lambda item: (abs(item[1] - target), item[0]))
    return best_frames, best_steps


def _curve_value(u, curve):
    u = max(0.0, min(1.0, float(u)))
    if curve == "linear":
        return u
    if curve == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if curve == "ease_in":
        return u * u
    if curve == "ease_out":
        inv = 1.0 - u
        return 1.0 - inv * inv
    if curve == "flat":
        return 1.0
    raise ValueError(f"Unsupported ramp_curve: {curve}")


def _quantize_mask_value(val, levels):
    """Quantize to an exact power-of-2 fraction compatible with H3's ceil(m*256)/256 grid."""
    val = max(0.0, min(1.0, float(val)))
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    step = max(1, min(levels, round(val * levels)))
    return step / float(levels)


def _ramp_weights(spans, start_denoise, end_denoise, curve, levels, *, reverse=False):
    count = len(spans)
    if count == 0:
        return []
    total = float(sum(spans))
    cursor = 0.0
    weights = []
    for span in spans:
        progress = (cursor + 0.5 * span) / total if total > 0.0 else 0.5
        if reverse:
            progress = 1.0 - progress
        if curve == "flat":
            raw = float(end_denoise)
        else:
            t = _curve_value(progress, curve)
            raw = float(start_denoise + (end_denoise - start_denoise) * t)
        weights.append(_quantize_mask_value(raw, levels))
        cursor += span
    return weights


def audio_tick_offset_only(executor, x, timestep, context, transformer_options, minimax_payload=None, *, start_frame, **kwargs):
    """Keep window-local keyframe indices intact while aligning 40 Hz audio tick rounding."""
    layout = (minimax_payload or {}).get("layout")
    if not isinstance(layout, PackedLayout):
        raise ValueError("H3 flow continuation requires the native H3 conditioning layout.")
    delta = audio_tick(start_frame) - start_frame * FRAME_RESCALE
    if abs(delta) < 1e-9:
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
    shifted = copy.copy(layout)
    shifted.position_ids = layout.position_ids.clone()
    for start, stop, kind in layout.segments:
        if kind == "audio":
            shifted.position_ids[start:stop, 0] += delta
    return executor(x, timestep, context, transformer_options.copy(),
                    minimax_payload={**minimax_payload, "layout": shifted}, **kwargs)


def build_flow_prefix_target(
    template,
    history,
    start_frame,
    window,
    context,
    locked_frames,
    ramp_curve="cosine",
    ramp_start_denoise=0.15,
    ramp_end_denoise=0.90,
    audio_ramp_mode="match_video",
):
    """Carry the exact AV tail into the start of the next window with a per-frame Diffusion-Forcing ramp."""
    video, audio = av_streams(template)
    prev_video, prev_audio = av_streams(history)
    prev_frames = frame_count(prev_video)

    video_steps = video_latent_t(context)
    a_start = audio_tick(start_frame)
    a_prev = prev_audio.shape[-1]
    a_end = audio_tick(start_frame + window)
    audio_steps = a_prev - a_start
    audio_window_ticks = a_end - a_start
    if audio_steps < 1 or audio_steps > audio_window_ticks:
        raise ValueError("Carried audio context does not fit inside the flow continuation window.")

    target_video = torch.zeros_like(video)
    target_audio = audio.new_zeros((*audio.shape[:-1], audio_window_ticks))
    target_video[:, :, :video_steps] = prev_video[:, :, -video_steps:].to(target_video)
    target_audio[..., :audio_steps] = prev_audio[..., -audio_steps:].to(target_audio)

    video_mask = target_video.new_ones((1, 1, *target_video.shape[2:]), dtype=torch.float32)
    audio_mask = target_audio.new_ones((1, 1, *target_audio.shape[2:]), dtype=torch.float32)

    lock_frames, lock_v = fit_locked_prefix(locked_frames, context)
    if lock_v > 0:
        video_mask[:, :, :lock_v] = 0.0

    ramp_v = video_steps - lock_v
    video_ramp_values = []
    if ramp_v > 0:
        spans = [FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)] for row in range(lock_v, video_steps)]
        video_ramp_values = _ramp_weights(spans, ramp_start_denoise, ramp_end_denoise, ramp_curve, VIDEO_MASK_QUANT)
        for offset, weight in enumerate(video_ramp_values):
            video_mask[:, :, lock_v + offset] = weight

    lock_a = audio_tick(start_frame + lock_frames) - a_start if lock_frames > 0 else 0
    lock_a = max(0, min(lock_a, audio_steps))
    if audio_ramp_mode == "locked_context":
        audio_mask[..., :audio_steps] = 0.0
        fixed_a = audio_steps
    elif audio_ramp_mode == "free_after_locked":
        if lock_a > 0:
            audio_mask[..., :lock_a] = 0.0
        fixed_a = lock_a
    elif audio_ramp_mode == "match_video":
        if lock_a > 0:
            audio_mask[..., :lock_a] = 0.0
        ramp_a = audio_steps - lock_a
        if ramp_a > 0:
            audio_weights = _ramp_weights([1] * ramp_a, ramp_start_denoise, ramp_end_denoise, ramp_curve, AUDIO_MASK_QUANT)
            for offset, weight in enumerate(audio_weights):
                audio_mask[..., lock_a + offset] = weight
        fixed_a = lock_a
    else:
        raise ValueError(f"Unsupported audio_ramp_mode: {audio_ramp_mode}")

    # Any ramp row that quantized all the way to 0.0 behaves as locked too.
    effective_lock_v = 0
    while effective_lock_v < video_steps and float(video_mask[0, 0, effective_lock_v, 0, 0]) == 0.0:
        effective_lock_v += 1
    effective_lock_a = 0
    while effective_lock_a < audio_steps and float(audio_mask[0, 0, 0, effective_lock_a]) == 0.0:
        effective_lock_a += 1

    plan = {
        "prev_frames": prev_frames,
        "video_steps": video_steps,
        "audio_steps": audio_steps,
        "locked_frames": lock_frames,
        "locked_v": effective_lock_v,
        "editable_v": video_steps - effective_lock_v,
        "locked_a": effective_lock_a,
        "editable_a": audio_steps - effective_lock_a,
        "video_ramp": [float(video_mask[0, 0, r, 0, 0]) for r in range(video_steps)],
        "audio_fixed": fixed_a,
    }
    target = {
        "samples": comfy.nested_tensor.NestedTensor((target_video, target_audio)),
        "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask)),
    }
    return target, plan


def apply_flow_loop_suffix(
    target,
    history,
    context,
    locked_frames,
    ramp_curve="cosine",
    ramp_start_denoise=0.15,
    ramp_end_denoise=0.90,
    audio_ramp_mode="match_video",
):
    """Mirror the Diffusion-Forcing ramp onto the opening context at the end of a loop-closing window."""
    video, audio = av_streams(target)
    open_video, open_audio = av_streams(history)
    video_steps = video_latent_t(context)
    audio_steps = audio_tick(context)

    video[:, :, -video_steps:] = open_video[:, :, :video_steps].to(video)
    audio[..., -audio_steps:] = open_audio[..., :audio_steps].to(audio)

    video_mask, audio_mask = target["noise_mask"].tensors
    open_vm = video_mask[:, :, -video_steps:]
    open_am = audio_mask[..., -audio_steps:]
    open_vm.zero_()
    open_am.zero_()

    lock_frames, lock_v = fit_locked_suffix(locked_frames, context)
    ramp_v = video_steps - lock_v
    if ramp_v > 0:
        spans = [FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)] for row in range(ramp_v)]
        weights = _ramp_weights(spans, ramp_start_denoise, ramp_end_denoise, ramp_curve, VIDEO_MASK_QUANT, reverse=True)
        for offset, weight in enumerate(weights):
            open_vm[:, :, offset] = weight

    lock_a = audio_tick(context) - audio_tick(context - lock_frames) if lock_frames > 0 else 0
    lock_a = max(0, min(lock_a, audio_steps))
    ramp_a = audio_steps - lock_a
    if audio_ramp_mode == "locked_context":
        pass
    elif audio_ramp_mode == "free_after_locked":
        if ramp_a > 0:
            open_am[..., :ramp_a] = 1.0
    elif audio_ramp_mode == "match_video":
        if ramp_a > 0:
            weights = _ramp_weights([1] * ramp_a, ramp_start_denoise, ramp_end_denoise, ramp_curve, AUDIO_MASK_QUANT, reverse=True)
            for offset, weight in enumerate(weights):
                open_am[..., offset] = weight
    else:
        raise ValueError(f"Unsupported audio_ramp_mode: {audio_ramp_mode}")

    effective_lock_v = 0
    while effective_lock_v < video_steps and float(open_vm[0, 0, video_steps - 1 - effective_lock_v, 0, 0]) == 0.0:
        effective_lock_v += 1
    effective_lock_a = 0
    while effective_lock_a < audio_steps and float(open_am[0, 0, 0, audio_steps - 1 - effective_lock_a]) == 0.0:
        effective_lock_a += 1

    return {
        "opening_locked_v": effective_lock_v,
        "opening_editable_v": video_steps - effective_lock_v,
        "opening_locked_a": effective_lock_a,
        "opening_editable_a": audio_steps - effective_lock_a,
    }


def stitch_flow_future(history, result, plan):
    """Replace the smoothly revised ramp tail and append the newly generated suffix."""
    past_video, past_audio = av_streams(history)
    video, audio = av_streams(result)
    vt, at = plan["video_steps"], plan["audio_steps"]
    fixed_v, edit_v = plan["locked_v"], plan["editable_v"]
    fixed_a, edit_a = plan["locked_a"], plan["editable_a"]

    old_video = past_video[:, :, -vt:][:, :, :fixed_v].to(video)
    old_audio = past_audio[..., -at:][..., :fixed_a].to(audio)
    video_error = (video[:, :, :fixed_v] - old_video).abs().max().item() if fixed_v else 0.0
    audio_error = (audio[..., :fixed_a] - old_audio).abs().max().item() if fixed_a else 0.0
    if fixed_v and not torch.allclose(video[:, :, :fixed_v], old_video, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 flow continuation changed the locked video prefix; state not advanced.")
    if fixed_a and not torch.allclose(audio[..., :fixed_a], old_audio, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 flow continuation changed the locked audio prefix; state not advanced.")

    keep_past_v = past_video.shape[2] - edit_v
    keep_past_a = past_audio.shape[-1] - edit_a
    combined = comfy.nested_tensor.NestedTensor((
        torch.cat((past_video[:, :, :keep_past_v].to(video), video[:, :, fixed_v:]), dim=2),
        torch.cat((past_audio[..., :keep_past_a].to(audio), audio[..., fixed_a:]), dim=-1),
    ))
    return {"samples": combined}, video_error, audio_error


def check_flow_loop_suffix(history, result, context, suffix_plan):
    open_video, open_audio = av_streams(history)
    video, audio = av_streams(result)
    vt, at = video_latent_t(context), audio_tick(context)
    edit_v = suffix_plan["opening_editable_v"]
    edit_a = suffix_plan["opening_editable_a"]
    prev_v = open_video[:, :, edit_v:vt].to(video)
    curr_v = video[:, :, -vt:][:, :, edit_v:]
    prev_a = open_audio[..., edit_a:at].to(audio)
    curr_a = audio[..., -at:][..., edit_a:]
    if (prev_v.numel() and not torch.allclose(curr_v, prev_v, rtol=1e-5, atol=1e-5)) or (
        prev_a.numel() and not torch.allclose(curr_a, prev_a, rtol=1e-5, atol=1e-5)
    ):
        raise RuntimeError("H3 flow loop changed the locked opening context; state not advanced.")
    v_err = (curr_v - prev_v).abs().max().item() if prev_v.numel() else 0.0
    a_err = (curr_a - prev_a).abs().max().item() if prev_a.numel() else 0.0
    return v_err, a_err


class _FlowContinuationSamplerImpl(comfy.samplers.Sampler):
    """Exact Diffusion-Forcing rectified-flow ODE sampler for H3 AV latents.

    Unlike ComfyUI's KSamplerX0Inpaint (which clamps out = m * pred + (1 - m) * old at every step),
    each video latent frame and audio tick evolves along its own exact rectified-flow trajectory
    sigma_k(s) = m_k * s from (1 - m_k * s_0) * z_prev + (m_k * s_0) * noise down to s = 0,
    matching MiniMaxH3Model's native per-row AdaLN timesteps (1 - m_k * sigma) and velocity scaling
    (m_k * v_theta) including ModelSamplingAV carried-audio coordinates.
    """

    def __init__(self, solver="euler", sigma_eps=1e-5):
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unsupported solver: {solver}")
        self.solver = solver
        self.sigma_eps = float(sigma_eps)

    @staticmethod
    def _shifts_and_scale(model_wrap, extra_args):
        inner = model_wrap.inner_model
        ms = inner.model_sampling
        to = extra_args.get("model_options", {}).get("transformer_options", {})
        dm = inner.diffusion_model
        shift_v = float(to.get("minimax_h3_sigma_shift_video", getattr(ms, "shift", getattr(dm, "sigma_shift_video", 12.0))))
        shift_a = float(to.get("minimax_h3_sigma_shift_audio", getattr(ms, "audio_shift", getattr(dm, "sigma_shift_audio", 3.0))))
        scale = float(inner.audio_scale()) if hasattr(inner, "audio_scale") else 1.0
        noise_scale = float(getattr(ms, "noise_scale", 1.0))
        return shift_v, shift_a, scale, noise_scale

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        inner = model_wrap.inner_model
        shapes = inner.latent_shapes
        if shapes is None or len(shapes) != 2:
            raise ValueError("H3 Flow Continuation Sampler requires joint H3 video+audio latents.")

        shift_v, shift_a, scale, noise_scale = self._shifts_and_scale(model_wrap, extra_args)
        total_steps = len(sigmas) - 1
        s0 = float(sigmas[0])

        noise_f = noise.to(torch.float32)
        clean_f = latent_image.to(torch.float32) if latent_image is not None else torch.zeros_like(noise_f)

        # Unpack video [B,24,T,H,W] and audio [B,32,2,T_a] to initialize each stream cleanly.
        z_v, u_a_clean = comfy.utils.unpack_latents(clean_f, shapes)
        eps_v, eps_a = comfy.utils.unpack_latents(noise_f, shapes)
        z_a = u_a_clean / scale if scale != 1.0 else u_a_clean

        if denoise_mask is not None:
            m_v, m_a = comfy.utils.unpack_latents(denoise_mask.to(torch.float32), shapes)
        else:
            m_v = torch.ones_like(z_v)
            m_a = torch.ones_like(z_a)

        locked_v = m_v <= 0.0
        locked_a = m_a <= 0.0

        # Exact per-token rectified-flow starting state at sigma_0.
        s0_v = m_v * s0
        x_v = (1.0 - s0_v) * z_v + s0_v * (noise_scale * eps_v)
        x_v = torch.where(locked_v, z_v, x_v)

        sa0 = float(time_shift_sigma(max(s0, self.sigma_eps), shift_v, shift_a)) if scale != 1.0 else s0
        s0_a = m_a * sa0
        x_a = (1.0 - s0_a) * z_a + s0_a * (noise_scale * eps_a)
        x_a = torch.where(locked_a, z_a, x_a)
        carry_inv_0 = (s0 / sa0) if (scale != 1.0 and sa0 > 0.0) else 1.0
        u_a = x_a * carry_inv_0

        x, _ = comfy.utils.pack_latents((x_v, u_a))
        video_elems = z_v.numel() // x.shape[0]
        lead = x.shape[:-1]
        locked_v_flat = locked_v.reshape(*lead, -1)
        locked_a_flat = locked_a.reshape(*lead, -1)
        z_v_flat = z_v.reshape(*lead, -1)
        z_a_flat = z_a.reshape(*lead, -1)
        # Native H3 VISUAL_COND_TIMESTEP=0.999 noise augmentation on locked video tokens only.
        locked_v_cond_flat = (VISUAL_COND_TIMESTEP * z_v + (1.0 - VISUAL_COND_TIMESTEP) * (noise_scale * eps_v)).reshape(*lead, -1)
        has_locked_v = bool(locked_v_flat.any())
        has_locked_a = bool(locked_a_flat.any())

        def eval_velocity(state, sigma_val):
            s_eval = max(float(sigma_val), self.sigma_eps)
            if has_locked_v and s_eval > (1.0 - VISUAL_COND_TIMESTEP):
                x_in = state.clone()
                v_slice = x_in[..., :video_elems]
                v_slice[locked_v_flat] = locked_v_cond_flat[locked_v_flat]
            else:
                x_in = state
            s_in = x_in.new_full((x_in.shape[0],), s_eval)
            denoised = model_wrap(x_in, s_in, **extra_args)
            velocity = (x_in - denoised) / s_eval
            if has_locked_v:
                velocity[..., :video_elems][locked_v_flat] = 0.0
                denoised = denoised.clone()
                denoised[..., :video_elems][locked_v_flat] = z_v_flat[locked_v_flat]
            if has_locked_a:
                # Analytical carried-audio derivative for locked clean audio: d/d(sigma_v)[(sigma_v/sigma_a)*z_a] = (1 - scale) * z_a
                velocity[..., video_elems:][locked_a_flat] = (1.0 - scale) * z_a_flat[locked_a_flat]
            return velocity, denoised

        def pin_locked(state, sigma_next):
            if has_locked_v:
                state[..., :video_elems][locked_v_flat] = z_v_flat[locked_v_flat]
            if has_locked_a:
                if sigma_next <= 1e-7:
                    factor = scale
                elif scale != 1.0:
                    sa_next = float(time_shift_sigma(sigma_next, shift_v, shift_a))
                    factor = sigma_next / sa_next
                else:
                    factor = 1.0
                state[..., video_elems:][locked_a_flat] = z_a_flat[locked_a_flat] * factor
            return state

        for i in range(total_steps):
            comfy.model_management.throw_exception_if_processing_interrupted()
            s_cur = float(sigmas[i])
            s_next = float(sigmas[i + 1])
            dt = s_next - s_cur

            v1, denoised = eval_velocity(x, s_cur)
            if self.solver == "heun" and s_next > 1e-6:
                x_pred = pin_locked(x + dt * v1, s_next)
                v2, _ = eval_velocity(x_pred, s_next)
                x = pin_locked(x + (0.5 * dt) * (v1 + v2), s_next)
            else:
                x = pin_locked(x + dt * v1, s_next)

            if callback is not None:
                callback(i, denoised, x, total_steps)

        return x.to(noise.dtype)


def _guider_kind(guider):
    if isinstance(guider, H3RegionalGuider):
        return "regional"
    if isinstance(guider, H3MaskedGuider):
        return "masked"
    if isinstance(guider, comfy.samplers.CFGGuider):
        return "cfg"
    raise ValueError("Connect BasicGuider, CFGGuider, H3 Regional Attention/Interaction Guider, or H3 Masked Conditioning Guider.")


class H3FlowContinuationSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
                "cycles": ("INT", {
                    "default": 2, "min": 1, "max": 1000,
                    "tooltip": "Total cycles, including any loaded checkpoint cycles. Connect cycles from H3 FLF Continuation Schedule, or use 1 with previous_latent to extend an existing AV latent once.",
                }),
                "context_frames": ("INT", {
                    "default": 22, "min": 5, "max": 9999, "step": 17,
                    "tooltip": "Carried AV tail on H3's native 5+17k latent phase grid: 5, 22, 39, 56, 73, ... frames. 22 frames (7 video latents, ~0.92s) carries real motion velocity and audio without eating half the window.",
                }),
                "locked_frames": ("INT", {
                    "default": 5, "min": 0, "max": 9999,
                    "tooltip": "Leading frames of the carried context held strictly locked (m=0) for a seamless anchor into the previous clip. Snaps to the nearest H3 latent boundary (0, 1, 5, 9, 13, 17, 18, 22...). Remaining carried frames follow the smooth Diffusion-Forcing ramp.",
                }),
                "ramp_curve": (["cosine", "linear", "ease_in", "ease_out", "flat"], {
                    "default": "cosine",
                    "tooltip": "Shape of the per-frame Diffusion-Forcing denoise ramp from ramp_start_denoise to ramp_end_denoise across the unlocked carried tail. Never ghost-averages old and new latents.",
                }),
                "ramp_start_denoise": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider",
                    "tooltip": "Denoise level at the start of the ramped tail (right after locked_frames). Lower values preserve more of the incoming motion and appearance.",
                }),
                "ramp_end_denoise": ("FLOAT", {
                    "default": 0.90, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider",
                    "tooltip": "Denoise level at the end of the carried tail (right before brand-new frames at 1.0). Higher values let the tail pivot smoothly toward the next target while retaining directional momentum.",
                }),
                "audio_ramp_mode": (["match_video", "locked_context", "free_after_locked"], {
                    "default": "match_video",
                    "tooltip": "match_video applies the same time-aligned Diffusion-Forcing ramp to carried stereo audio ticks. locked_context protects the full carried audio; free_after_locked unlocks audio immediately after locked_frames.",
                }),
                "solver": (["euler", "heun"], {
                    "default": "euler",
                    "tooltip": "Exact Diffusion-Forcing rectified-flow ODE solver. Use euler for Turbo 4/8-step LoRAs; heun is 2nd-order (2x NFE) for base non-turbo models.",
                }),
            },
            "optional": {
                "mask_playback": (["loop", "hold"], {
                    "default": "loop",
                    "tooltip": "Advance moving regional/masked conditioning masks on the full timeline.",
                }),
                "save_checkpoints": ("BOOLEAN", {"default": False}),
                "checkpoint_prefix": ("STRING", {"default": "h3_flow_continuation/run"}),
                "resume_state": ("H3_CONTINUATION_STATE",),
                "previous_latent": ("LATENT", {
                    "tooltip": "Optional existing H3 AV latent to extend directly from cycle 1 using the same Diffusion-Forcing tail ramp (leave unconnected for normal multi-cycle chains).",
                }),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("LATENT", "H3_CONTINUATION_STATE", "STRING")
    RETURN_NAMES = ("full_sequence", "continuation_state", "report")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = (
        "True Diffusion-Forcing continuation sampler for MiniMax H3 AV latents. Carries a compact "
        "phase-aligned video+audio tail (5, 22, 39, ... frames) and evolves each unlocked tail latent "
        "along its own exact rectified-flow trajectory (t_k = 1 - m_k * sigma) without KSamplerX0Inpaint "
        "output averaging. Works with BasicGuider, CFGGuider, and H3 regional/masked guiders."
    )

    def sample(
        self,
        noise,
        guider,
        sigmas,
        latent_image,
        cycles=2,
        context_frames=22,
        locked_frames=5,
        ramp_curve="cosine",
        ramp_start_denoise=0.15,
        ramp_end_denoise=0.90,
        audio_ramp_mode="match_video",
        solver="euler",
        mask_playback="loop",
        save_checkpoints=False,
        checkpoint_prefix="h3_flow_continuation/run",
        resume_state=None,
        previous_latent=None,
        prompt=None,
        extra_pnginfo=None,
    ):
        kind = _guider_kind(guider)
        model_obj = guider.model_patcher.get_model_object("diffusion_model")
        if not isinstance(model_obj, MiniMaxH3Model):
            raise ValueError("H3 Flow Continuation Sampler requires a native MiniMax H3 model.")
        if cycles < 1:
            raise ValueError("H3 flow continuation needs at least one cycle.")
        if mask_playback not in ("loop", "hold"):
            raise ValueError("mask_playback must be loop or hold.")
        if sigmas.numel() < 2 or float(sigmas[-1].item()) != 0.0:
            raise ValueError("H3 flow continuation requires a sigma schedule ending at 0.")
        if resume_state is not None and previous_latent is not None:
            raise ValueError("Connect either resume_state or previous_latent, not both.")

        video, audio = av_streams(latent_image)
        window = frame_count(video)
        if audio.shape[-1] != audio_tick(window):
            raise ValueError("Use a native H3 AV latent for latent_image.")

        need_context = cycles > 1 or resume_state is not None or previous_latent is not None
        context = fit_flow_context(context_frames, window) if (window >= 22 and need_context) else context_frames
        lock_frames, lock_v = fit_locked_prefix(locked_frames, context) if need_context else (0, 0)

        state = None
        external_seed_history = False
        if resume_state is not None:
            validate_state(resume_state)
            prev_v, _ = av_streams(resume_state["latent"])
            if prev_v.shape[:2] + prev_v.shape[3:] != video.shape[:2] + video.shape[3:]:
                raise ValueError("Keep the checkpoint's canvas size when continuing.")
            if (resume_state["window_frames"], resume_state["context_frames"], resume_state["mask_playback"]) != (
                window, context, mask_playback
            ):
                raise ValueError("Keep the saved window, context_frames, and mask_playback when resuming.")
            state = resume_state.copy()
        elif previous_latent is not None:
            prev_v, prev_a = av_streams(previous_latent)
            prev_frames = frame_count(prev_v)
            if prev_a.shape[-1] != audio_tick(prev_frames):
                raise ValueError("previous_latent audio ticks do not match its video frame count.")
            if prev_v.shape[:2] + prev_v.shape[3:] != video.shape[:2] + video.shape[3:]:
                raise ValueError("previous_latent must match latent_image's canvas size.")
            if prev_frames < context:
                raise ValueError(f"previous_latent has {prev_frames} frames, fewer than context_frames={context}.")
            state = {
                "latent": previous_latent,
                "frames": prev_frames,
                "completed_cycles": 0,
                "window_frames": window,
                "context_frames": context,
                "mask_playback": mask_playback,
                "initial_frames": prev_frames,
            }
            external_seed_history = True

        completed = state["completed_cycles"] if state else 0

        if kind == "regional":
            original_sources = guider.sources
            mask_space = guider.mask_space
        elif kind == "masked":
            original_sources = guider.original_conds["positive"][:guider.condition_count]
            mask_space = guider.mask_space
        else:
            original_sources = guider.original_conds["positive"]
            mask_space = "frames"

        loop_all = any(source.get(SCHEDULE_KEY, {}).get("loop_all", False) for source in original_sources)
        if loop_all and external_seed_history:
            raise ValueError("loop_all cannot be combined with previous_latent.")
        if loop_all and cycles < 2:
            raise ValueError("Loop all needs at least two cycles. Connect the FLF chain's cycles output.")
        if state and state.get("loop_closed") and cycles > completed:
            raise ValueError("This loop checkpoint is already closed.")

        closing_window = max(window, 2 * context + 29) if loop_all else window
        if cycles > completed:
            original_sources = prepare_prompt_blends(original_sources, cycles, window, context)
        scheduled = any(source.get(SCHEDULE_KEY) for source in original_sources)
        if external_seed_history and scheduled:
            raise ValueError("Use resume_state rather than previous_latent when continuing a multi-cycle schedule.")

        contexts = None
        if scheduled:
            if kind == "regional":
                contexts = guider.original_conds["positive"][0]["cross_attn"].split(guider.lengths, dim=1)
            else:
                contexts = [source["cross_attn"] for source in original_sources]

        sources = (
            resize_source_masks(original_sources, video, window, mask_space)
            if (kind in ("regional", "masked") and cycles > max(1, completed))
            else None
        )

        flow_sampler = _FlowContinuationSamplerImpl(solver=solver)
        has_negative = kind == "cfg" and bool(guider.original_conds.get("negative")) and getattr(guider, "cfg", 1.0) != 1.0
        cache_text = (kind != "masked") and (not has_negative)

        report = [
            f"Flow continuation ({solver}): window {window}f, context {context}f ({video_latent_t(context)}v latents), "
            f"locked {lock_frames}f ({lock_v}v), ramp {ramp_curve} [{ramp_start_denoise:.2f} -> {ramp_end_denoise:.2f}], "
            f"audio {audio_ramp_mode}, cycles {completed} -> {max(cycles, completed)}.",
            "Per-token Diffusion-Forcing ODE (no KSamplerX0Inpaint output averaging).",
        ]

        steps = sigmas.numel() - 1
        progress = comfy.utils.ProgressBar(max(0, cycles - completed) * steps)
        current_guider = copy.copy(guider)
        current_guider.original_conds = guider.original_conds.copy()
        current_guider.model_patcher = guider.model_patcher.clone()
        current_guider.model_patcher.model_options = comfy.model_patcher.create_model_options_clone(guider.model_options)
        current_guider.model_options = current_guider.model_patcher.model_options

        with ContinuationPreparation(current_guider.model_patcher, video, audio, max(window, closing_window), cache_text=cache_text) as preparation:
            for index in range(completed, cycles):
                comfy.model_management.throw_exception_if_processing_interrupted()
                started = perf_counter()
                has_history = state is not None
                start = state["frames"] - context if has_history else 0
                closing = loop_all and index == cycles - 1
                cycle_window = closing_window if closing else window

                plan = None
                suffix_plan = None
                if has_history:
                    if closing:
                        loop_template = {"samples": comfy.nested_tensor.NestedTensor((
                            video.new_zeros((*video.shape[:2], video_latent_t(cycle_window), *video.shape[3:])),
                            audio,
                        ))}
                    else:
                        loop_template = latent_image
                    target, plan = build_flow_prefix_target(
                        loop_template,
                        state["latent"],
                        start,
                        cycle_window,
                        context,
                        locked_frames,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=ramp_start_denoise,
                        ramp_end_denoise=ramp_end_denoise,
                        audio_ramp_mode=audio_ramp_mode,
                    )
                    if closing:
                        suffix_plan = apply_flow_loop_suffix(
                            target,
                            state["latent"],
                            context,
                            locked_frames,
                            ramp_curve=ramp_curve,
                            ramp_start_denoise=ramp_start_denoise,
                            ramp_end_denoise=ramp_end_denoise,
                            audio_ramp_mode=audio_ramp_mode,
                        )
                else:
                    target = latent_image

                prompt_choices = None
                if scheduled:
                    metadata = (
                        window_sources(sources, start, cycle_window, mask_space, mask_playback)
                        if (has_history and sources is not None)
                        else original_sources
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
                    clock_fn = (
                        partial(audio_tick_offset_only, start_frame=start)
                        if (external_seed_history and not scheduled)
                        else partial(offset_positions, start_frame=start)
                    )
                    current_guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock", clock_fn)

                current_noise = copy.copy(noise)
                current_noise.seed = (noise.seed + index) % (2**64)

                def callback(step, x0, x, total_steps):
                    progress.update_absolute((index - completed) * steps + step + 1)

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
                    open_v_err, open_a_err = check_flow_loop_suffix(state["latent"], result, context, suffix_plan)
                    errors = f"; locked-opening max error video={open_v_err:.3g}, audio={open_a_err:.3g}"
                if has_history and plan is not None:
                    result, v_err, a_err = stitch_flow_future(state["latent"], result, plan)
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
                    "locked_frames": lock_frames,
                    "ramp_curve": ramp_curve,
                    "ramp_start_denoise": float(ramp_start_denoise),
                    "ramp_end_denoise": float(ramp_end_denoise),
                    "audio_ramp_mode": audio_ramp_mode,
                    "solver": solver,
                }
                if external_seed_history:
                    new_state["initial_frames"] = state["initial_frames"]
                if closing:
                    new_state.update(loop_closed=True, loop_window_frames=cycle_window, loop_trim_frames=context)
                state = new_state

                if not external_seed_history:
                    validate_state(state)

                save_started = perf_counter()
                checkpoint = (
                    save_state(state, checkpoint_prefix, prompt, extra_pnginfo)
                    if (save_checkpoints and not external_seed_history)
                    else None
                )
                saved = perf_counter() - save_started
                carry = (sample_started - started) + (save_started - sample_finished)
                line = (
                    f"Cycle {index + 1}: start frame {start}; total {state['frames']}f / {state['frames'] / FPS:.3f}s{errors}"
                    f"; sampling {sample_finished - sample_started:.3f}s, carry/merge {carry:.3f}s"
                )
                if checkpoint:
                    line += f", checkpoint {saved:.3f}s\n{checkpoint}"
                if prompt_choices is not None:
                    line += "; prompts " + ", ".join(f"{b + 1}={ch}" for b, ch in enumerate(prompt_choices))
                report.append(line)
                logging.info("[H3 flow continuation] %s", line)

        return (state["latent"], state, "\n".join(report))
