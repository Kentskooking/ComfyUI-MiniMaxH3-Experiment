import json
import math
import re
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.nested_tensor
import folder_paths
from comfy.cli_args import args
from comfy_api.latest import io

from ..sampling.continuation import STATE_FORMAT, audio_tick, av_streams, frame_count, output_path
from .bridge_clip import CLIP_FORMAT


SIDECAR_FORMAT = "h3_experiments_hires_sidecar_v1"
MOTION_CONTEXT_FORMAT = "h3_motion_context_av_v1"
LEGACY_FORMATS = (MOTION_CONTEXT_FORMAT, CLIP_FORMAT, STATE_FORMAT)
SIDECAR_SUFFIX = ".h3hires.safetensors"
CATEGORY = "MiniMax H3 Experiments/latent"
CHOOSE_SIDECAR = "Choose a sidecar"
DEFAULT_SUBDIR = "h3_hires"
_PORTABLE_COND_KEYS = ("minimax_token_tags", "pooled_output")


def sidecar_geometry(latent):
    video, audio = av_streams(latent)
    frames = frame_count(video)
    if audio.shape[-1] != audio_tick(frames):
        raise ValueError("H3 hires sidecar audio does not match the video timeline.")
    return frames, video.shape[-1] * 16, video.shape[-2] * 16


def _validate_pass2_sigmas(pass2_sigmas):
    if not isinstance(pass2_sigmas, torch.Tensor) or pass2_sigmas.ndim != 1 or pass2_sigmas.numel() < 2:
        raise ValueError("pass2_sigmas must be a 1D SIGMAS tensor with at least 2 entries.")
    if not torch.isfinite(pass2_sigmas).all() or bool((pass2_sigmas < 0).any()):
        raise ValueError("pass2_sigmas must contain finite non-negative sigma values.")
    return [float(v) for v in pass2_sigmas.detach().cpu().tolist()]


def _pack_conditioning(positive, tensors):
    if not isinstance(positive, (list, tuple)) or len(positive) == 0:
        raise ValueError("positive conditioning must be a non-empty ComfyUI CONDITIONING list.")
    stripped = []
    for index, entry in enumerate(positive):
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) < 2
            or not isinstance(entry[0], torch.Tensor)
            or not isinstance(entry[1], dict)
        ):
            raise ValueError(f"Unsupported conditioning entry at index {index}.")
        tensors[f"cond_{index}_cross_attn"] = entry[0].detach().to(device="cpu", copy=True).contiguous()
        meta = entry[1]
        tags = meta.get("minimax_token_tags")
        if isinstance(tags, torch.Tensor):
            tensors[f"cond_{index}_token_tags"] = tags.detach().to(device="cpu", copy=True).contiguous()
        pooled = meta.get("pooled_output")
        if isinstance(pooled, torch.Tensor):
            tensors[f"cond_{index}_pooled_output"] = pooled.detach().to(device="cpu", copy=True).contiguous()
        for key in meta:
            if key not in _PORTABLE_COND_KEYS and key not in stripped:
                stripped.append(key)
    return len(positive), stripped


def _unpack_conditioning(stored, keys, count):
    if count <= 0:
        return None
    result = []
    for index in range(count):
        cross_key = f"cond_{index}_cross_attn"
        if cross_key not in keys:
            raise ValueError(f"Corrupt H3 hires sidecar: missing {cross_key}.")
        meta = {}
        tags_key = f"cond_{index}_token_tags"
        if tags_key in keys:
            meta["minimax_token_tags"] = stored.get_tensor(tags_key)
        pooled_key = f"cond_{index}_pooled_output"
        if pooled_key in keys:
            meta["pooled_output"] = stored.get_tensor(pooled_key)
        result.append([stored.get_tensor(cross_key), meta])
    return result


def _next_sidecar_path(prefix):
    pattern = re.compile(rf"^{re.escape(prefix.name)}_(\d+)_?{re.escape(SIDECAR_SUFFIX)}$")
    highest = 0
    if prefix.parent.is_dir():
        for existing in prefix.parent.iterdir():
            match = pattern.match(existing.name)
            if match:
                highest = max(highest, int(match.group(1)))
    counter = highest + 1
    while True:
        candidate = prefix.with_name(f"{prefix.name}_{counter:05d}_{SIDECAR_SUFFIX}")
        if not candidate.exists():
            return candidate
        counter += 1


def _format_info(rel_path, frames, width, height, split_sigma, sigmas_list, cond_summary, seed, note, file_bytes, fmt=SIDECAR_FORMAT):
    parts = [
        f"{rel_path}",
        f"{frames}f",
        f"{width}x{height}",
        f"split_sigma={split_sigma:.4f}",
    ]
    if sigmas_list:
        parts.append(f"pass2_steps={len(sigmas_list) - 1}")
    parts.append(cond_summary)
    if seed:
        parts.append(f"seed={seed}")
    if fmt != SIDECAR_FORMAT:
        parts.append(f"format={fmt}")
    parts.append(f"{file_bytes / (1024 * 1024):.2f} MB")
    if note:
        parts.append(f"note={note}")
    return " · ".join(parts)


def save_hires_sidecar(
    latent,
    filename_prefix="h3_hires/draft",
    split_sigma=0.814,
    positive=None,
    pass2_sigmas=None,
    audio_latent=None,
    seed=0,
    note="",
    prompt=None,
    extra_pnginfo=None,
):
    frames, width, height = sidecar_geometry(latent)
    video, audio = av_streams(latent)
    audio_paired = False
    if audio_latent is not None:
        _, alt_audio = av_streams(audio_latent)
        if tuple(alt_audio.shape) != tuple(audio.shape):
            raise ValueError(
                f"audio_latent audio shape {tuple(alt_audio.shape)} does not match latent audio shape {tuple(audio.shape)}."
            )
        audio = alt_audio
        audio_paired = True

    if pass2_sigmas is not None:
        sigmas_list = _validate_pass2_sigmas(pass2_sigmas)
        effective_sigma = float(sigmas_list[0])
    else:
        effective_sigma = float(split_sigma)
        if not math.isfinite(effective_sigma) or not (0.0 <= effective_sigma <= 1.0):
            raise ValueError(f"split_sigma must be finite and within [0.0, 1.0], got {split_sigma!r}.")
        sigmas_list = []

    tensors = {
        "video": video.detach().to(device="cpu", copy=True).contiguous(),
        "audio": audio.detach().to(device="cpu", copy=True).contiguous(),
    }
    cond_count = 0
    stripped_keys = []
    if positive is not None:
        cond_count, stripped_keys = _pack_conditioning(positive, tensors)

    prefix = output_path(filename_prefix)
    root = Path(folder_paths.get_output_directory()).resolve()
    if ":" in str(prefix.relative_to(root)):
        raise ValueError("Choose a standard filename under ComfyUI/output.")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    target = _next_sidecar_path(prefix)
    temporary = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")

    metadata = {
        "format": SIDECAR_FORMAT,
        "frames": str(frames),
        "width": str(width),
        "height": str(height),
        "split_sigma": repr(effective_sigma),
        "pass2_sigmas": json.dumps(sigmas_list, allow_nan=False),
        "cond_count": str(cond_count),
        "stripped_cond_keys": json.dumps(stripped_keys),
        "audio_paired": "1" if audio_paired else "0",
        "seed": str(int(seed)),
        "note": str(note or ""),
    }
    if not args.disable_metadata:
        if prompt is not None:
            metadata["prompt"] = json.dumps(prompt)
        if extra_pnginfo is not None and "workflow" in extra_pnginfo:
            metadata["workflow"] = json.dumps(extra_pnginfo["workflow"])

    try:
        save_file(tensors, str(temporary), metadata=metadata)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)

    rel_path = target.relative_to(root).as_posix()
    if cond_count:
        tok_count = int(tensors["cond_0_cross_attn"].shape[1]) if tensors["cond_0_cross_attn"].ndim >= 2 else 0
        cond_summary = f"Qwen cond saved ({tok_count} tok)"
        if stripped_keys:
            cond_summary += f" [stripped: {', '.join(stripped_keys)}]"
    else:
        cond_summary = "Qwen cond: none"

    info = _format_info(
        rel_path,
        frames,
        width,
        height,
        effective_sigma,
        sigmas_list,
        cond_summary,
        int(seed),
        str(note or ""),
        target.stat().st_size,
    )
    if audio_paired:
        out_latent = latent.copy()
        out_latent["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    else:
        out_latent = latent
    return out_latent, rel_path, info


def resolve_sidecar_path(sidecar_file, sidecar_path):
    value = (sidecar_path or "").strip() or sidecar_file
    if not value or value == CHOOSE_SIDECAR:
        raise ValueError("Choose an H3 hires sidecar or enter its path.")
    name, directory = folder_paths.annotated_filepath(value)
    path = Path(name)
    if not path.is_absolute() or directory is not None:
        path = Path(folder_paths.get_annotated_filepath(value, default_dir=folder_paths.get_output_directory()))
    path = path.resolve()
    for get_directory in (folder_paths.get_output_directory, folder_paths.get_input_directory):
        root = Path(get_directory()).resolve()
        if path.is_relative_to(root) and ":" not in str(path.relative_to(root)) and path.suffix.lower() == ".safetensors":
            return path
    raise ValueError("Choose a .safetensors sidecar inside the ComfyUI output or input folder.")


def list_output_sidecars():
    output_root = Path(folder_paths.get_output_directory()).resolve()
    candidates = []
    default_dir = output_root / DEFAULT_SUBDIR
    if default_dir.is_dir():
        candidates.extend(default_dir.rglob(f"*{SIDECAR_SUFFIX}"))
    if output_root.is_dir():
        candidates.extend(output_root.glob(f"*{SIDECAR_SUFFIX}"))
    valid = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.is_file() or not resolved.is_relative_to(output_root):
            continue
        rel = resolved.relative_to(output_root)
        if ":" in str(rel):
            continue
        seen.add(resolved)
        valid.append((resolved.stat().st_mtime_ns, rel.as_posix()))
    valid.sort(key=lambda item: (-item[0], item[1]))
    return [rel for _, rel in valid]


def load_hires_sidecar(path):
    if not path.is_file():
        raise ValueError(f"H3 hires sidecar not found: {path.name}")
    with safe_open(str(path), framework="pt", device="cpu") as stored:
        keys = set(stored.keys())
        meta = stored.metadata() or {}
        fmt = meta.get("format", "")
        if fmt != SIDECAR_FORMAT and fmt not in LEGACY_FORMATS:
            raise ValueError(f"Unsupported H3 sidecar format {fmt!r} in {path.name}.")
        if "video" not in keys or "audio" not in keys:
            raise ValueError(f"H3 sidecar {path.name} is missing video/audio streams.")
        video = stored.get_tensor("video")
        audio = stored.get_tensor("audio")
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}
        frames, width, height = sidecar_geometry(latent)

        if fmt == SIDECAR_FORMAT:
            if (meta.get("frames"), meta.get("width"), meta.get("height")) != (str(frames), str(width), str(height)):
                raise ValueError("H3 hires sidecar metadata does not match its latent tensor dimensions.")
            split_sigma = float(meta.get("split_sigma", "0.0"))
            sigmas_list = json.loads(meta.get("pass2_sigmas", "[]"))
            if sigmas_list:
                sigmas_tensor = torch.tensor(sigmas_list, dtype=torch.float32)
            elif split_sigma > 0.0:
                sigmas_tensor = torch.tensor([split_sigma, 0.0], dtype=torch.float32)
            else:
                sigmas_tensor = torch.empty(0, dtype=torch.float32)
            cond_count = int(meta.get("cond_count", "0"))
            positive = _unpack_conditioning(stored, keys, cond_count)
            seed = int(meta.get("seed", "0"))
            note = meta.get("note", "")
        else:
            split_sigma = 0.0
            sigmas_list = []
            sigmas_tensor = torch.empty(0, dtype=torch.float32)
            positive = None
            seed = 0
            note = ""

    output_root = Path(folder_paths.get_output_directory()).resolve()
    rel_label = path.relative_to(output_root).as_posix() if path.is_relative_to(output_root) else path.name
    if positive is not None:
        tok_count = int(positive[0][0].shape[1]) if positive[0][0].ndim >= 2 else 0
        cond_summary = f"Qwen cond loaded ({tok_count} tok)"
    else:
        cond_summary = "Qwen cond: not saved"

    info = _format_info(
        rel_label,
        frames,
        width,
        height,
        split_sigma,
        sigmas_list,
        cond_summary,
        seed,
        note,
        path.stat().st_size,
        fmt=fmt,
    )
    return latent, positive, sigmas_tensor, split_sigma, width, height, frames, info


class H3SaveHiresSidecar(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsSaveHiresSidecar",
            display_name="H3 Save Hires Sidecar (Beta)",
            search_aliases=["save h3 latent", "h3 hires sidecar", "save denoised latent"],
            category=CATEGORY,
            description=(
                "Save an H3 AV latent (typically SamplerCustomAdvanced denoised_output at a mid-trajectory split "
                "or a full Flow Continuation latent) with optional resolution-independent Qwen conditioning and "
                "Pass 2 sigmas for deferred high-res refinement."
            ),
            inputs=[
                io.Latent.Input(
                    "latent",
                    tooltip="Native H3 AV latent to save (e.g. SamplerCustomAdvanced slot 1 denoised_output at step 11, or finished Flow Continuation latent).",
                ),
                io.String.Input(
                    "filename_prefix",
                    default=f"{DEFAULT_SUBDIR}/draft",
                    tooltip="Prefix inside ComfyUI/output. Saves numbered .h3hires.safetensors sidecars.",
                ),
                io.Float.Input(
                    "split_sigma",
                    default=0.814,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    round=0.0001,
                    tooltip="Noise level of the saved trajectory point (0.814 for I2V - Surreal Step 11, 0.0 for finished latents). Overridden automatically when pass2_sigmas is connected.",
                ),
                io.Conditioning.Input(
                    "positive",
                    optional=True,
                    tooltip="Optional Pass 1 Qwen conditioning. Saves cross_attn and minimax_token_tags while stripping low-res minimax_keyframes so Pass 2 can re-anchor full-res guides without reloading Qwen3-VL.",
                ),
                io.Sigmas.Input(
                    "pass2_sigmas",
                    optional=True,
                    tooltip="Optional Pass 2 sigma schedule (e.g. SplitSigmas low_sigmas or ManualSigmas) recorded in the sidecar.",
                ),
                io.Latent.Input(
                    "audio_latent",
                    optional=True,
                    tooltip="Optional finished H3 AV latent whose audio stream replaces latent's audio stream in the sidecar (pairs mid-trajectory video denoised_output with fully denoised draft audio).",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    optional=True,
                    tooltip="Optional draft seed recorded in sidecar metadata for traceability.",
                ),
                io.String.Input(
                    "note",
                    default="",
                    multiline=False,
                    optional=True,
                    tooltip="Optional label, source image name, or prompt note saved in sidecar metadata.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="sidecar_path"),
                io.String.Output(display_name="info"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        latent,
        filename_prefix=f"{DEFAULT_SUBDIR}/draft",
        split_sigma=0.814,
        positive=None,
        pass2_sigmas=None,
        audio_latent=None,
        seed=0,
        note="",
    ):
        out_latent, rel_path, info = save_hires_sidecar(
            latent,
            filename_prefix=filename_prefix,
            split_sigma=split_sigma,
            positive=positive,
            pass2_sigmas=pass2_sigmas,
            audio_latent=audio_latent,
            seed=seed,
            note=note,
            prompt=cls.hidden.prompt,
            extra_pnginfo=cls.hidden.extra_pnginfo,
        )
        return io.NodeOutput(out_latent, rel_path, info, ui={"text": [info]})


class H3LoadHiresSidecar(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsLoadHiresSidecar",
            display_name="H3 Load Hires Sidecar (Beta)",
            search_aliases=["load h3 latent", "h3 hires sidecar", "load denoised latent"],
            category=CATEGORY,
            description=(
                "Load a saved H3 hires sidecar (or legacy H3 Motion Context / Bridge / Continuation safetensors) "
                "as a native NestedTensor AV latent ready for MiniMaxH3LatentUpscaleWithModel and MiniMaxH3AddGuide."
            ),
            inputs=[
                io.Combo.Input(
                    "sidecar_file",
                    options=[CHOOSE_SIDECAR, *list_output_sidecars()],
                    default=CHOOSE_SIDECAR,
                    tooltip="Pick a saved .h3hires.safetensors sidecar from ComfyUI/output/h3_hires (newest first).",
                ),
                io.String.Input(
                    "sidecar_path",
                    default="",
                    tooltip="Optional explicit path overriding the picker. Relative paths resolve under ComfyUI/output (use [input] for ComfyUI/input). Also loads H3 Motion Context, Bridge, and Continuation safetensors.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Conditioning.Output(display_name="positive"),
                io.Sigmas.Output(display_name="pass2_sigmas"),
                io.Float.Output(display_name="split_sigma"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="frames"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def validate_inputs(cls, sidecar_file=CHOOSE_SIDECAR, sidecar_path=None):
        if sidecar_path is None:
            return True
        try:
            path = resolve_sidecar_path(sidecar_file, sidecar_path)
        except ValueError as error:
            return str(error)
        if not path.is_file():
            return f"H3 hires sidecar not found: {path.name}"
        return True

    @classmethod
    def fingerprint_inputs(cls, sidecar_file=CHOOSE_SIDECAR, sidecar_path=None):
        if sidecar_path is None:
            return float("NaN")
        path = resolve_sidecar_path(sidecar_file, sidecar_path)
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)

    @classmethod
    def execute(cls, sidecar_file, sidecar_path=""):
        path = resolve_sidecar_path(sidecar_file, sidecar_path)
        latent, positive, pass2_sigmas, split_sigma, width, height, frames, info = load_hires_sidecar(path)
        return io.NodeOutput(latent, positive, pass2_sigmas, split_sigma, width, height, frames, info)
