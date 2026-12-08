import math

import torch
import torch.nn.functional as F

import comfy.audio
import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import latent_preview
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, MiniMaxH3Model
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, adapt_canvas

CATEGORY = "MiniMax H3 Experiments/rf_inversion"
RF_META_KEY = "h3_rf_inversion"
AUDIO_HOP_LENGTH = 800
AUDIO_SAMPLE_RATE = 32000


def _av_streams(latent, label="H3 AV latent"):
    samples = latent["samples"]
    if not isinstance(samples, comfy.nested_tensor.NestedTensor):
        raise ValueError(f"{label} must be a joint MiniMax H3 video+audio NestedTensor latent.")
    tensors = samples.unbind()
    if len(tensors) != 2:
        raise ValueError(f"{label} must contain exactly two streams (video and audio).")
    video, audio = tensors
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(f"{label} video stream must have shape [B, 24, T, H, W], got {tuple(video.shape)}.")
    if audio.ndim != 4 or audio.shape[1] != 32 or audio.shape[2] != 2:
        raise ValueError(f"{label} audio stream must have shape [B, 32, 2, T_a], got {tuple(audio.shape)}.")
    return video, audio


def _check_h3_guider(guider):
    model = guider.model_patcher.get_model_object("diffusion_model")
    if not isinstance(model, MiniMaxH3Model):
        raise ValueError("H3 RF Inversion samplers require a native MiniMax H3 model.")
    return model


def _audio_scale_for_guider(guider):
    ms = guider.model_patcher.get_model_object("model_sampling")
    return float(getattr(ms, "audio_scale", 1.0))


def _snap_down_frames(count):
    if count < 5:
        raise ValueError(f"MiniMax H3 requires at least 5 frames, got {count}.")
    while count % 17 != 5:
        count -= 1
    return count


def _round_multiple(value, multiple=CANVAS_MULTIPLE):
    return max(multiple, round(value / multiple) * multiple)


def _resolve_canvas(in_w, in_h, width, height, resize_mode):
    if width > 0 and height > 0:
        return _round_multiple(width), _round_multiple(height)
    if width > 0:
        w = _round_multiple(width)
        h = _round_multiple(w * in_h / in_w)
        return w, h
    if height > 0:
        h = _round_multiple(height)
        w = _round_multiple(h * in_w / in_h)
        return w, h
    if resize_mode == "fit_area":
        return adapt_canvas(in_w, in_h)
    return _round_multiple(in_w), _round_multiple(in_h)


def _resize_frames(images, width, height, resize_mode):
    if images.shape[2] == width and images.shape[1] == height:
        return images[..., :3]
    crop = "center" if resize_mode == "center_crop" else "disabled"
    samples = images[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _read_audio_input(audio):
    if audio is None:
        return None
    try:
        waveform = audio["waveform"]
        sr = int(audio["sample_rate"])
    except Exception as exc:
        # VHS_LoadVideo returns a LazyAudioMap even for silent MP4s and raises on access.
        if type(audio).__name__ == "LazyAudioMap" and "failed to extract audio" in str(exc):
            return None
        raise
    if waveform is None or waveform.numel() == 0 or waveform.shape[-1] == 0:
        return None
    return waveform[:1].float(), sr


def _encode_audio_stream(audio_vae, audio, audio_t, missing_audio):
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE))
    target_samples = audio_t * AUDIO_HOP_LENGTH
    loaded = _read_audio_input(audio)
    if loaded is None:
        if missing_audio == "zero_latent":
            return torch.zeros((1, 32, 2, audio_t), dtype=torch.float32,
                               device=comfy.model_management.intermediate_device())
        waveform = torch.zeros((1, 2, target_samples), dtype=torch.float32)
    else:
        waveform, sr = loaded
        if sr != vae_sr:
            waveform = comfy.audio.resample(waveform, sr, vae_sr)
        if waveform.shape[1] == 1:
            waveform = waveform.repeat(1, 2, 1)
        elif waveform.shape[1] > 2:
            waveform = waveform[:, :2]
        length = waveform.shape[-1]
        if length < target_samples:
            waveform = F.pad(waveform, (0, target_samples - length))
        elif length > target_samples:
            waveform = waveform[..., :target_samples]
    encoded = audio_vae.encode(waveform.movedim(1, -1))
    if encoded.shape[-1] > audio_t:
        encoded = encoded[..., :audio_t].contiguous()
    elif encoded.shape[-1] < audio_t:
        encoded = F.pad(encoded, (0, audio_t - encoded.shape[-1]))
    return encoded


def build_rf_sigmas(steps, schedule="cosine", sigma_shift=3.0, max_sigma=1.0, model=None):
    if steps < 2:
        raise ValueError("steps must be at least 2.")
    if not (0.0 < max_sigma <= 1.0):
        raise ValueError("max_sigma must be in (0, 1].")
    if sigma_shift <= 0.0:
        raise ValueError("sigma_shift must be positive.")

    if schedule == "model":
        if model is None:
            raise ValueError("schedule='model' requires the model input to be connected.")
        ms = model.get_model_object("model_sampling")
        sigmas = comfy.samplers.simple_scheduler(ms, steps).to(torch.float64)
        if max_sigma < 1.0 and float(sigmas[0]) > 0.0:
            sigmas = sigmas * (max_sigma / float(sigmas[0]))
        sigmas[-1] = 0.0
        return sigmas.to(torch.float32)

    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    if schedule == "linear":
        sigmas = u * max_sigma
    elif schedule == "shifted":
        if max_sigma < 1.0:
            u_max = max_sigma / (sigma_shift + max_sigma * (1.0 - sigma_shift))
            u = torch.linspace(u_max, 0.0, steps + 1, dtype=torch.float64)
        sigmas = (sigma_shift * u) / (1.0 + (sigma_shift - 1.0) * u)
    elif schedule == "cosine":
        c = 0.5 * (1.0 - torch.cos(math.pi * u))
        if sigma_shift != 1.0:
            c = (sigma_shift * c) / (1.0 + (sigma_shift - 1.0) * c)
        sigmas = c * max_sigma
    else:
        raise ValueError(f"Unsupported schedule: {schedule}")

    sigmas[0] = float(max_sigma)
    sigmas[-1] = 0.0
    return sigmas.to(torch.float32)


def validate_decreasing_sigmas(sigmas):
    s = sigmas.detach().to(dtype=torch.float64, device="cpu")
    if s.ndim != 1 or len(s) < 2 or not torch.isfinite(s).all():
        raise ValueError("sigmas must be a finite 1D tensor with at least 2 entries.")
    if float(s[-1]) < 0.0 or float(s[0]) > 1.0 + 1e-5 or not bool((s[:-1] > s[1:]).all()):
        raise ValueError("sigmas must be strictly decreasing within [0, 1].")
    return s


def window_weight(progress, base_weight, start, end, curve="constant"):
    if base_weight <= 0.0 or end <= start:
        return 0.0
    if progress < start or progress >= end:
        return 0.0
    tau = (progress - start) / (end - start)
    if curve == "constant":
        factor = 1.0
    elif curve == "linear_decay":
        factor = 1.0 - tau
    elif curve == "cosine_decay":
        factor = 0.5 * (1.0 + math.cos(math.pi * tau))
    else:
        raise ValueError(f"Unsupported curve: {curve}")
    return float(base_weight * factor)


def _blend_streams(v_model, u_anchor, w_video, w_audio, video_elements):
    if w_video == 0.0 and w_audio == 0.0:
        return v_model
    if w_video == w_audio:
        return torch.lerp(v_model, u_anchor, w_video)
    out = v_model.clone()
    if w_video != 0.0:
        out[..., :video_elements] = torch.lerp(v_model[..., :video_elements], u_anchor[..., :video_elements], w_video)
    if w_audio != 0.0:
        out[..., video_elements:] = torch.lerp(v_model[..., video_elements:], u_anchor[..., video_elements:], w_audio)
    return out


def _predict_velocity(model_wrap, x, sigma, extra_args, sigma_eps):
    sigma_eval = max(float(sigma), float(sigma_eps))
    s_in = x.new_full((x.shape[0],), sigma_eval)
    denoised = model_wrap(x, s_in, **extra_args)
    velocity = (x - denoised) / sigma_eval
    return velocity, denoised


def _seeded_like(tensor, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return torch.randn(tensor.shape, generator=gen, dtype=torch.float32, device="cpu").to(
        device=tensor.device, dtype=tensor.dtype
    )


def slerp_tensors(a, b, weight, mode="slerp"):
    w = float(weight)
    if w <= 0.0:
        return a.clone()
    if w >= 1.0:
        return b.to(a).clone()
    af = a.float()
    bf = b.to(device=a.device, dtype=torch.float32)
    if mode == "lerp":
        return torch.lerp(af, bf, w).to(a.dtype)
    na = torch.linalg.vector_norm(af)
    nb = torch.linalg.vector_norm(bf)
    if float(na) < 1e-8 or float(nb) < 1e-8:
        return torch.lerp(af, bf, w).to(a.dtype)
    target_norm = (1.0 - w) * na + w * nb
    if mode == "norm_lerp":
        blended = torch.lerp(af, bf, w)
        bn = torch.linalg.vector_norm(blended)
        if float(bn) < 1e-8:
            return blended.to(a.dtype)
        return (blended * (target_norm / bn)).to(a.dtype)
    if mode != "slerp":
        raise ValueError(f"Unsupported mix mode: {mode}")
    ua = af / na
    ub = bf / nb
    dot = torch.clamp((ua * ub).sum(), -1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs()) < 1e-4:
        blended = torch.lerp(ua, ub, w)
        bn = torch.linalg.vector_norm(blended)
        if float(bn) < 1e-8:
            return torch.lerp(af, bf, w).to(a.dtype)
        unit = blended / bn
    else:
        unit = (torch.sin((1.0 - w) * omega) * ua + torch.sin(w * omega) * ub) / sin_omega
    return (unit * target_norm).to(a.dtype)


def _temporal_curve_values(latent_t, curve, const_weight, start, end):
    if curve == "constant" or latent_t <= 1:
        return [float(const_weight)] * latent_t
    # Center each latent slot along H3's 1,4,4,4,4 frame grid so the ramp tracks video time.
    centers = []
    pos = 0.0
    for k in range(latent_t):
        span = float(FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)])
        centers.append(pos + 0.5 * span)
        pos += span
    c0, c1 = centers[0], centers[-1]
    denom = max(c1 - c0, 1e-6)
    weights = []
    for c in centers:
        u = (c - c0) / denom
        if curve == "linear":
            t = u
        elif curve == "ease_in_out":
            t = 0.5 * (1.0 - math.cos(math.pi * u))
        elif curve == "sine":
            t = math.sin(math.pi * u)
        else:
            raise ValueError(f"Unsupported temporal curve: {curve}")
        weights.append(float(start + (end - start) * t))
    return weights


class _RFInvertSamplerImpl(comfy.samplers.Sampler):
    def __init__(self, solver, gamma, audio_gamma, gamma_start, gamma_end, sigma_eps):
        self.solver = solver
        self.gamma = float(gamma)
        self.audio_gamma = float(audio_gamma)
        self.gamma_start = float(gamma_start)
        self.gamma_end = float(gamma_end)
        self.sigma_eps = float(sigma_eps)
        self.nfe = 0
        self.final_carried = None

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        # CFGGuider already applied process_latent_in to latent_image (so audio is scaled by audio_scale)
        # and left noise unscaled (standard N(0, I) reference target z_ref).
        latent_shapes = model_wrap.inner_model.latent_shapes
        video_elements = math.prod(latent_shapes[0][1:])
        sigmas_asc = sigmas.flip(0)
        total_steps = len(sigmas_asc) - 1

        x = latent_image.to(torch.float32).clone()
        z_ref = noise.to(torch.float32)
        self.nfe = 0

        def controlled_velocity(state, sigma_val, progress):
            v_model, denoised = _predict_velocity(model_wrap, state, sigma_val, extra_args, self.sigma_eps)
            self.nfe += 1
            wv = window_weight(progress, self.gamma, self.gamma_start, self.gamma_end, "constant")
            wa = window_weight(progress, self.audio_gamma, self.gamma_start, self.gamma_end, "constant")
            if (wv > 0.0 or wa > 0.0) and (1.0 - sigma_val) > 1e-4:
                u_inv = (z_ref - state) / (1.0 - sigma_val)
                v_ctrl = _blend_streams(v_model, u_inv, wv, wa, video_elements)
            else:
                v_ctrl = v_model
            return v_ctrl, denoised

        cached_v = None
        for i in range(total_steps):
            comfy.model_management.throw_exception_if_processing_interrupted()
            s_cur = float(sigmas_asc[i])
            s_next = float(sigmas_asc[i + 1])
            dt = s_next - s_cur  # positive: stepping from data toward noise
            p_cur = i / total_steps
            p_mid = (i + 0.5) / total_steps

            if self.solver == "euler":
                v_ctrl, denoised = controlled_velocity(x, s_cur, p_cur)
                x = x + dt * v_ctrl
            elif self.solver == "fireflow":
                if cached_v is None:
                    cached_v, _ = controlled_velocity(x, s_cur, p_cur)
                x_mid = x + (0.5 * dt) * cached_v
                s_mid = s_cur + 0.5 * dt
                v_mid, denoised = controlled_velocity(x_mid, s_mid, p_mid)
                x = x + dt * v_mid
                cached_v = v_mid
            elif self.solver == "heun":
                v_1, denoised = controlled_velocity(x, s_cur, p_cur)
                x_pred = x + dt * v_1
                if (1.0 - s_next) <= 1e-4 and (self.gamma > 0.0 or self.audio_gamma > 0.0):
                    x = x_pred
                else:
                    v_2, _ = controlled_velocity(x_pred, s_next, (i + 1) / total_steps)
                    x = x + (0.5 * dt) * (v_1 + v_2)
            else:
                raise ValueError(f"Unsupported solver: {self.solver}")

            if callback is not None:
                callback(i, denoised, x, total_steps)

        # Preserve exact carried state (unscaled z_1 at sigma=1.0) past CFGGuider's process_latent_out.
        self.final_carried = x.detach().clone()
        return model_wrap.inner_model.process_latent_in(x)


class _RFEditSamplerImpl(comfy.samplers.Sampler):
    def __init__(self, solver, eta, audio_eta, eta_start, eta_end, eta_curve, sigma_eps, has_anchor):
        self.solver = solver
        self.eta = float(eta)
        self.audio_eta = float(audio_eta)
        self.eta_start = float(eta_start)
        self.eta_end = float(eta_end)
        self.eta_curve = eta_curve
        self.sigma_eps = float(sigma_eps)
        self.has_anchor = bool(has_anchor)
        self.nfe = 0

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        # noise carries the starting inverted state x(sigma_max) untouched by process_latent_in.
        # latent_image carries anchor x_0 already scaled by process_latent_in (audio * audio_scale).
        latent_shapes = model_wrap.inner_model.latent_shapes
        video_elements = math.prod(latent_shapes[0][1:])
        total_steps = len(sigmas) - 1

        x = noise.to(torch.float32).clone()
        anchor = latent_image.to(torch.float32) if self.has_anchor else None
        self.nfe = 0

        def controlled_velocity(state, sigma_val, progress):
            v_model, denoised = _predict_velocity(model_wrap, state, sigma_val, extra_args, self.sigma_eps)
            self.nfe += 1
            if anchor is None or sigma_val <= 1e-4:
                return v_model, denoised
            wv = window_weight(progress, self.eta, self.eta_start, self.eta_end, self.eta_curve)
            wa = window_weight(progress, self.audio_eta, self.eta_start, self.eta_end, self.eta_curve)
            if wv > 0.0 or wa > 0.0:
                u_edit = (state - anchor) / sigma_val
                v_ctrl = _blend_streams(v_model, u_edit, wv, wa, video_elements)
            else:
                v_ctrl = v_model
            return v_ctrl, denoised

        cached_v = None
        for i in range(total_steps):
            comfy.model_management.throw_exception_if_processing_interrupted()
            s_cur = float(sigmas[i])
            s_next = float(sigmas[i + 1])
            dt = s_next - s_cur  # negative: stepping from noise toward data
            p_cur = i / total_steps
            p_mid = (i + 0.5) / total_steps

            if self.solver == "euler":
                v_ctrl, denoised = controlled_velocity(x, s_cur, p_cur)
                x = x + dt * v_ctrl
            elif self.solver == "fireflow":
                if cached_v is None:
                    cached_v, _ = controlled_velocity(x, s_cur, p_cur)
                x_mid = x + (0.5 * dt) * cached_v
                s_mid = s_cur + 0.5 * dt
                v_mid, denoised = controlled_velocity(x_mid, s_mid, p_mid)
                x = x + dt * v_mid
                cached_v = v_mid
            elif self.solver == "heun":
                v_1, denoised = controlled_velocity(x, s_cur, p_cur)
                x_pred = x + dt * v_1
                if s_next <= 1e-4:
                    x = x_pred
                else:
                    v_2, _ = controlled_velocity(x_pred, s_next, (i + 1) / total_steps)
                    x = x + (0.5 * dt) * (v_1 + v_2)
            else:
                raise ValueError(f"Unsupported solver: {self.solver}")

            if callback is not None:
                callback(i, denoised, x, total_steps)

        # Return carried clean state (video x_0, audio_scale * audio x_0); CFGGuider calls process_latent_out.
        return x


class H3EncodeAVLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExperimentsEncodeAVLatent",
            display_name="H3 Encode AV Latent (Beta)",
            category=CATEGORY,
            description="Resize and snap any video (+ optional audio) to MiniMax H3's 17k+5 frame grid and /32 canvas, then encode into a joint H3 AV latent.",
            inputs=[
                io.Image.Input("images", tooltip="Source video frames at 24 fps (at least 5 frames)."),
                io.Vae.Input("video_vae", tooltip="MiniMax H3 Video VAE."),
                io.Vae.Input("audio_vae", tooltip="MiniMax H3 Audio VAE."),
                io.Int.Input("width", default=640, min=0, max=4096, step=32,
                             tooltip="Target width (/32). Set 0 to preserve source aspect/size."),
                io.Int.Input("height", default=0, min=0, max=4096, step=32,
                             tooltip="Target height (/32). 0 automatically preserves the source video's aspect ratio."),
                io.Int.Input("max_frames", default=124, min=5, max=3600, step=1,
                             tooltip="Maximum frame count, snapped down to H3's 17k+5 grid (5, 22, 39, 56, 73, 90, 107, 124...)."),
                io.Combo.Input("resize_mode", options=["center_crop", "stretch", "fit_area"], default="center_crop",
                               tooltip="How to fit source frames to target dimensions. fit_area uses H3's 768x1344 area cap when width/height are 0."),
                io.Combo.Input("missing_audio", options=["encode_silence", "zero_latent"], default="encode_silence",
                               tooltip="What to encode when no audio input is connected. encode_silence matches H3's true silent audio latent distribution."),
                io.Audio.Input("audio", optional=True, tooltip="Optional soundtrack for the source video (resampled to 32 kHz stereo and fitted to the snapped frame duration)."),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="frames"),
            ],
        )

    @classmethod
    def execute(cls, images, video_vae, audio_vae, width=640, height=0, max_frames=124,
                resize_mode="center_crop", missing_audio="encode_silence", audio=None) -> io.NodeOutput:
        if images.ndim != 4:
            raise ValueError(f"Expected images [T, H, W, C], got shape {tuple(images.shape)}.")
        frames = _snap_down_frames(min(int(images.shape[0]), int(max_frames)))
        in_h, in_w = int(images.shape[1]), int(images.shape[2])
        tw, th = _resolve_canvas(in_w, in_h, int(width), int(height), resize_mode)
        fitted = _resize_frames(images[:frames], tw, th, resize_mode)

        video_latent = video_vae.encode(fitted)
        if video_latent.ndim != 5 or video_latent.shape[1] != 24:
            raise ValueError(f"Expected MiniMax H3 video VAE latent [B, 24, T, H, W], got {tuple(video_latent.shape)}.")
        audio_t = round(frames * 5.0 / 3.0)
        audio_latent = _encode_audio_stream(audio_vae, audio, audio_t, missing_audio)
        if audio_latent.ndim != 4 or audio_latent.shape[1] != 32 or audio_latent.shape[2] != 2:
            raise ValueError(f"Expected MiniMax H3 audio VAE latent [B, 32, 2, T_a], got {tuple(audio_latent.shape)}.")

        packed = comfy.nested_tensor.NestedTensor((
            video_latent.to(device=comfy.model_management.intermediate_device()),
            audio_latent.to(device=comfy.model_management.intermediate_device()),
        ))
        return io.NodeOutput({"samples": packed}, tw, th, frames)


class H3RFInversionSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExperimentsRFInversionSigmas",
            display_name="H3 RF Inversion Sigmas (Beta)",
            category=CATEGORY,
            description="Generate a decreasing rectified-flow sigma schedule for H3 RF-Inversion. Use 'model' (H3's native shift=12 schedule) for best motion fidelity; connect the model input.",
            inputs=[
                io.Int.Input("steps", default=28, min=2, max=200, step=1),
                io.Combo.Input("schedule", options=["model", "shifted", "cosine", "linear"], default="model"),
                io.Float.Input("sigma_shift", default=12.0, min=0.1, max=30.0, step=0.1,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Flow time-shift applied to 'shifted' and 'cosine' schedules (H3 native shift is 12.0; ignored when schedule='model')."),
                io.Float.Input("max_sigma", default=1.0, min=0.05, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="1.0 for full inversion to pure noise; lower values (e.g. 0.85) stop inversion early for tighter preservation."),
                io.Model.Input("model", optional=True, tooltip="Only needed when schedule is set to 'model'."),
            ],
            outputs=[
                io.Sigmas.Output(display_name="sigmas"),
                io.String.Output(display_name="summary"),
            ],
        )

    @classmethod
    def execute(cls, steps=28, schedule="model", sigma_shift=12.0, max_sigma=1.0, model=None) -> io.NodeOutput:
        sigmas = build_rf_sigmas(int(steps), schedule, float(sigma_shift), float(max_sigma), model=model)
        mid = len(sigmas) // 2
        summary = (
            f"schedule={schedule}, steps={int(steps)}, shift={sigma_shift:g}, max_sigma={max_sigma:g} | "
            f"head={sigmas[0]:.4f}, {sigmas[1]:.4f} .. mid={sigmas[mid]:.4f} .. tail={sigmas[-2]:.4f}, {sigmas[-1]:.4f}"
        )
        return io.NodeOutput(sigmas, summary)


class H3RFInvertSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExperimentsRFInvertSampler",
            display_name="H3 RF Invert Sampler (Beta)",
            category=CATEGORY,
            description="Invert a real or generated H3 AV latent into H3's native noise space using reverse Rectified Flow ODE (FireFlow / Euler / Heun) with optional RF-Inversion Gaussian controller (gamma). Use base non-turbo H3.",
            inputs=[
                io.Guider.Input("guider", tooltip="BasicGuider or CFGGuider on base non-turbo H3 (source prompt or empty prompt)."),
                io.Sigmas.Input("sigmas", tooltip="Decreasing sigma schedule (walked in reverse 0 -> max_sigma). Connect H3 RF Inversion Sigmas."),
                io.Latent.Input("latent", tooltip="Clean joint H3 AV latent (x_0) from H3 Encode AV Latent."),
                io.Combo.Input("solver", options=["fireflow", "euler", "heun"], default="fireflow",
                               tooltip="fireflow gives 2nd-order accuracy at ~1 NFE/step; heun is 2 NFE/step; euler is 1st-order baseline."),
                io.Float.Input("gamma", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Video RF-Inversion controller strength toward Gaussian noise. 0 = pure ODE inversion (best motion fidelity on H3's native shift=12 schedule); 0.15-0.35 softens layout lock; 1.0 = pure SDEdit noise."),
                io.Float.Input("audio_gamma", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Audio RF-Inversion controller strength toward Gaussian noise."),
                io.Float.Input("gamma_start", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Inversion progress (0=clean, 1=noise) where gamma turns on."),
                io.Float.Input("gamma_end", default=1.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Inversion progress (0=clean, 1=noise) where gamma turns off."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed for the Gaussian reference noise used when gamma > 0."),
                io.Float.Input("sigma_eps", default=0.0005, min=0.0001, max=0.05, step=0.0001, advanced=True,
                               tooltip="Safe minimum evaluation sigma replacing exact 0.0 on the first reverse step."),
            ],
            outputs=[
                io.Latent.Output(display_name="inverted_latent"),
                io.Latent.Output(display_name="anchor_latent"),
                io.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(cls, guider, sigmas, latent, solver="fireflow", gamma=0.0, audio_gamma=0.0,
                gamma_start=0.0, gamma_end=1.0, seed=0, sigma_eps=0.0005) -> io.NodeOutput:
        _check_h3_guider(guider)
        sigmas_cpu = validate_decreasing_sigmas(sigmas).to(torch.float32)
        video_x0, audio_x0 = _av_streams(latent, "H3 RF Invert input latent")
        z_ref = comfy.nested_tensor.NestedTensor((
            _seeded_like(video_x0, seed),
            _seeded_like(audio_x0, seed + 1),
        ))
        sampler = _RFInvertSamplerImpl(solver, gamma, audio_gamma, gamma_start, gamma_end, sigma_eps)
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas_cpu.shape[-1] - 1)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
        audio_scale = _audio_scale_for_guider(guider)

        result = guider.sample(
            z_ref, latent["samples"], sampler, sigmas_cpu,
            denoise_mask=None, callback=callback, disable_pbar=disable_pbar, seed=int(seed),
        )
        inv_video, inv_audio = result.unbind()
        inv_video = inv_video.to(device=comfy.model_management.intermediate_device())
        inv_audio = inv_audio.to(device=comfy.model_management.intermediate_device())

        meta = {
            "sigma": float(sigmas_cpu[0]),
            "audio_scale": audio_scale,
            "solver": solver,
            "steps": int(len(sigmas_cpu) - 1),
            "gamma": float(gamma),
            "audio_gamma": float(audio_gamma),
            "seed": int(seed),
        }
        inverted = {
            "samples": comfy.nested_tensor.NestedTensor((inv_video, inv_audio)),
            RF_META_KEY: meta,
        }
        anchor = {"samples": comfy.nested_tensor.NestedTensor((video_x0.clone(), audio_x0.clone()))}
        stats = (
            f"Invert {solver}: steps={meta['steps']}, nfe={sampler.nfe}, sigma_max={meta['sigma']:.4f}, "
            f"gamma=({gamma:.2f}, audio={audio_gamma:.2f}) | "
            f"z1_video mean={inv_video.float().mean():.4f} std={inv_video.float().std():.4f} | "
            f"z1_audio mean={inv_audio.float().mean():.4f} std={inv_audio.float().std():.4f}"
        )
        return io.NodeOutput(inverted, anchor, stats)


class H3RFEditSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExperimentsRFEditSampler",
            display_name="H3 RF Edit / Motion Transfer Sampler (Beta)",
            category=CATEGORY,
            description="Forward Rectified Flow ODE from an inverted H3 AV latent with RF-Inversion trajectory guidance (eta) toward the source anchor. Use Ref2VA target reference or new prompt/LoRA for motion transfer and editing.",
            inputs=[
                io.Guider.Input("guider", tooltip="Target BasicGuider or CFGGuider (e.g. Ref2VA with Target Video/Image + prompt, or FL2VA with edit prompt/LoRA)."),
                io.Sigmas.Input("sigmas", tooltip="Decreasing sigma schedule (max_sigma -> 0.0). Match H3 RF Inversion Sigmas for round-trip fidelity."),
                io.Latent.Input("inverted_latent", tooltip="Inverted H3 AV latent from H3 RF Invert Sampler or H3 AV Latent Mix / SLERP."),
                io.Combo.Input("solver", options=["fireflow", "euler", "heun"], default="fireflow"),
                io.Float.Input("eta", default=0.65, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Video trajectory guidance toward anchor_latent during [eta_start, eta_end]. 0 = pure free ODE from z_1; 0.4-0.8 locks source motion/layout while early steps run."),
                io.Float.Input("eta_start", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Forward denoising progress (0=noise, 1=clean) where eta turns on."),
                io.Float.Input("eta_end", default=0.45, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Forward denoising progress (0=noise, 1=clean) where eta turns off. On schedule='model', 0.35-0.45 transfers motion while letting target appearance take over."),
                io.Combo.Input("eta_curve", options=["cosine_decay", "constant", "linear_decay"], default="cosine_decay",
                               tooltip="How eta tapers inside [eta_start, eta_end]."),
                io.Combo.Input("audio_mode", options=["fresh_noise", "keep_inverted", "blend_noise"], default="fresh_noise",
                               tooltip="fresh_noise: generate new audio for the target scene while transferring visual motion; keep_inverted: reuse source inverted audio; blend_noise: SLERP between them."),
                io.Float.Input("audio_eta", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Audio trajectory guidance toward anchor_latent during [eta_start, eta_end]. Set >0 with keep_inverted to preserve source audio."),
                io.Float.Input("audio_noise_mix", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Used only when audio_mode='blend_noise': 0 = inverted audio, 1 = fresh noise."),
                io.Float.Input("video_noise_jitter", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Optional SLERP mix of fresh random noise into the inverted video z_1 before forward denoising (0 = exact inverted z_1; 0.1-0.25 loosens rigid layout)."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed for fresh audio noise and optional video_noise_jitter."),
                io.Latent.Input("anchor_latent", optional=True,
                                tooltip="Clean source H3 AV latent (x_0) from H3 RF Invert Sampler. Required when eta > 0 or audio_eta > 0."),
                io.Float.Input("sigma_eps", default=0.0005, min=0.0001, max=0.05, step=0.0001, advanced=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(cls, guider, sigmas, inverted_latent, solver="fireflow", eta=0.65,
                eta_start=0.0, eta_end=0.45, eta_curve="cosine_decay", audio_mode="fresh_noise",
                audio_eta=0.0, audio_noise_mix=0.5, video_noise_jitter=0.0, seed=0,
                anchor_latent=None, sigma_eps=0.0005) -> io.NodeOutput:
        _check_h3_guider(guider)
        sigmas_cpu = validate_decreasing_sigmas(sigmas).to(torch.float32)
        start_sigma = float(sigmas_cpu[0])
        inv_video, inv_audio = _av_streams(inverted_latent, "H3 RF Edit inverted_latent")
        audio_scale = _audio_scale_for_guider(guider)

        meta = inverted_latent.get(RF_META_KEY)
        if meta is not None and abs(meta.get("sigma", start_sigma) - start_sigma) > 1e-3:
            raise ValueError(
                f"Forward sigmas start at {start_sigma:.4f}, but inverted_latent was inverted to sigma={meta['sigma']:.4f}. "
                "Use matching max_sigma on H3 RF Inversion Sigmas."
            )
        if (meta is not None and start_sigma < 1.0 - 1e-4 and audio_mode != "fresh_noise"
                and abs(meta.get("audio_scale", audio_scale) - audio_scale) > 1e-4):
            raise ValueError(
                f"Partial inversion (sigma={start_sigma:.4f}) recorded audio_scale={meta['audio_scale']:.4g}, "
                f"but the forward model uses audio_scale={audio_scale:.4g}. Match MiniMaxH3SigmaShift, "
                "use max_sigma=1.0, or set audio_mode='fresh_noise'."
            )

        needs_anchor = (float(eta) > 0.0 or float(audio_eta) > 0.0) and float(eta_end) > float(eta_start)
        if needs_anchor and anchor_latent is None:
            raise ValueError("anchor_latent is required when eta > 0 or audio_eta > 0.")

        if anchor_latent is not None:
            anc_video, anc_audio = _av_streams(anchor_latent, "H3 RF Edit anchor_latent")
            if anc_video.shape != inv_video.shape or anc_audio.shape != inv_audio.shape:
                raise ValueError("anchor_latent and inverted_latent must have identical video and audio shapes.")
            anchor_samples = comfy.nested_tensor.NestedTensor((anc_video, anc_audio))
        else:
            anchor_samples = comfy.nested_tensor.NestedTensor((torch.zeros_like(inv_video), torch.zeros_like(inv_audio)))

        start_video = inv_video.clone()
        if video_noise_jitter > 0.0:
            v_noise = _seeded_like(start_video, seed)
            if start_sigma < 1.0 - 1e-4 and anchor_latent is not None:
                v_noise = (1.0 - start_sigma) * anc_video.to(v_noise) + start_sigma * v_noise
            start_video = slerp_tensors(start_video, v_noise, video_noise_jitter, mode="slerp")

        if audio_mode == "keep_inverted":
            start_audio = inv_audio.clone()
        elif audio_mode == "fresh_noise":
            a_noise = _seeded_like(inv_audio, seed + 1)
            if start_sigma < 1.0 - 1e-4 and anchor_latent is not None:
                a_noise = (1.0 - start_sigma) * (audio_scale * anc_audio.to(a_noise)) + start_sigma * a_noise
            start_audio = a_noise
        elif audio_mode == "blend_noise":
            a_noise = _seeded_like(inv_audio, seed + 1)
            if start_sigma < 1.0 - 1e-4 and anchor_latent is not None:
                a_noise = (1.0 - start_sigma) * (audio_scale * anc_audio.to(a_noise)) + start_sigma * a_noise
            start_audio = slerp_tensors(inv_audio, a_noise, audio_noise_mix, mode="slerp")
        else:
            raise ValueError(f"Unsupported audio_mode: {audio_mode}")

        start_state = comfy.nested_tensor.NestedTensor((start_video, start_audio))
        sampler = _RFEditSamplerImpl(
            solver, eta, audio_eta, eta_start, eta_end, eta_curve, sigma_eps,
            has_anchor=(anchor_latent is not None),
        )
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas_cpu.shape[-1] - 1)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        result = guider.sample(
            start_state, anchor_samples, sampler, sigmas_cpu,
            denoise_mask=None, callback=callback, disable_pbar=disable_pbar, seed=int(seed),
        )
        out_video, out_audio = result.unbind()
        output = {
            "samples": comfy.nested_tensor.NestedTensor((
                out_video.to(device=comfy.model_management.intermediate_device()),
                out_audio.to(device=comfy.model_management.intermediate_device()),
            ))
        }
        stats = (
            f"Forward {solver}: steps={len(sigmas_cpu) - 1}, nfe={sampler.nfe}, sigma_start={start_sigma:.4f}, "
            f"eta=({eta:.2f}, audio={audio_eta:.2f}) on [{eta_start:.2f}, {eta_end:.2f}] ({eta_curve}), "
            f"audio_mode={audio_mode}, jitter={video_noise_jitter:.2f}"
        )
        return io.NodeOutput(output, stats)


class H3AVLatentMix(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExperimentsAVLatentMix",
            display_name="H3 AV Latent Mix / SLERP (Beta)",
            category=CATEGORY,
            description="Blend two matching H3 AV latents (inverted z_1 noise latents or clean x_0 anchors) using variance-preserving SLERP, norm-matched lerp, or linear lerp, with optional temporal video curve.",
            inputs=[
                io.Latent.Input("latent_a"),
                io.Latent.Input("latent_b"),
                io.Float.Input("video_mix", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="0 = latent_a, 1 = latent_b. Used when temporal_curve='constant'."),
                io.Float.Input("audio_mix", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="0 = latent_a audio, 1 = latent_b audio."),
                io.Combo.Input("mode", options=["slerp", "norm_lerp", "lerp"], default="slerp",
                               tooltip="slerp preserves Gaussian variance on inverted z_1 noise tensors; lerp is plain linear interpolation."),
                io.Combo.Input("temporal_curve", options=["constant", "linear", "ease_in_out", "sine"], default="constant",
                               tooltip="Optional mix progression across video time (uses curve_start -> curve_end instead of video_mix)."),
                io.Float.Input("curve_start", default=0.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Starting B weight for animated temporal curves."),
                io.Float.Input("curve_end", default=1.0, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.slider,
                               tooltip="Ending/peak B weight for animated temporal curves."),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, latent_a, latent_b, video_mix=0.5, audio_mix=0.5, mode="slerp",
                temporal_curve="constant", curve_start=0.0, curve_end=1.0) -> io.NodeOutput:
        va, aa = _av_streams(latent_a, "latent_a")
        vb, ab = _av_streams(latent_b, "latent_b")
        if va.shape != vb.shape or aa.shape != ab.shape:
            raise ValueError(
                f"H3 AV Latent Mix requires matching shapes: video {tuple(va.shape)} vs {tuple(vb.shape)}, "
                f"audio {tuple(aa.shape)} vs {tuple(ab.shape)}."
            )

        meta_a = latent_a.get(RF_META_KEY)
        meta_b = latent_b.get(RF_META_KEY)
        merged_meta = None
        if meta_a is not None and meta_b is not None:
            if abs(meta_a.get("sigma", 1.0) - meta_b.get("sigma", 1.0)) > 1e-3:
                raise ValueError(
                    f"Cannot mix latents inverted to different sigmas ({meta_a.get('sigma')} vs {meta_b.get('sigma')})."
                )
            merged_meta = dict(meta_a)
            merged_meta["mixed"] = True
        elif meta_a is not None:
            merged_meta = dict(meta_a)
        elif meta_b is not None:
            merged_meta = dict(meta_b)

        if temporal_curve == "constant":
            v_out = slerp_tensors(va, vb, video_mix, mode=mode)
            v_desc = f"video_mix={video_mix:.2f}"
        else:
            weights = _temporal_curve_values(va.shape[2], temporal_curve, video_mix, curve_start, curve_end)
            slices = [slerp_tensors(va[:, :, t], vb[:, :, t], w, mode=mode) for t, w in enumerate(weights)]
            v_out = torch.stack(slices, dim=2)
            v_desc = f"curve={temporal_curve} [{weights[0]:.2f}..{weights[-1]:.2f}]"

        a_out = slerp_tensors(aa, ab, audio_mix, mode=mode)
        out = {"samples": comfy.nested_tensor.NestedTensor((v_out, a_out))}
        if merged_meta is not None:
            out[RF_META_KEY] = merged_meta
        report = (
            f"Mix ({mode}): {v_desc}, audio_mix={audio_mix:.2f} | "
            f"video std={v_out.float().std():.4f}, audio std={a_out.float().std():.4f}"
        )
        return io.NodeOutput(out, report)
