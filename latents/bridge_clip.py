import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

import comfy.nested_tensor
import folder_paths
from comfy.cli_args import args
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_api.latest import InputImpl, Types, io, ui
from comfy_extras.nodes_minimax_h3 import FPS

from ..file_io import annotated_path, file_errors, file_fingerprint
from ..sampling.continuation import STATE_FORMAT, audio_tick, av_streams, frame_count, output_path, validate_state


CLIP_FORMAT = "h3_experiments_clip_v1"
CLIP_SUFFIX = ".h3.safetensors"
CATEGORY = "MiniMax H3 Experiments/bridge"
CHOOSE_CLIP = "Choose a clip"
H3Clip = io.Custom("H3_EXPERIMENTS_CLIP")


def vae_identity(vae, model_type):
    if type(vae.first_stage_model) is not model_type:
        raise ValueError(f"Use a native {model_type.__name__} checkpoint for the H3 bridge.")
    loader = vae.patcher.cached_patcher_init
    if loader is None:
        raise ValueError("Load the H3 VAE from a checkpoint with the native Load VAE node.")
    path = Path(loader[1][0])
    return [path.name, path.stat().st_size]


def video_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def clip_geometry(latent):
    video, audio = av_streams(latent)
    frames = frame_count(video)
    if audio.shape[-1] != audio_tick(frames):
        raise ValueError("H3 clip audio does not match the video timeline.")
    return frames, video.shape[-1] * 16, video.shape[-2] * 16


def verify_media(video, geometry):
    frames, width, height = geometry
    if (video.get_frame_rate(), video.get_frame_count(), video.get_dimensions()) != (FPS, frames, (width, height)):
        raise ValueError("The selected video does not match the H3 sidecar's frame rate, frame count or canvas.")


def guide_latents(vae, images):
    return [vae.encode(images[i:i + 1, ..., :3]).cpu().contiguous() for i in range(2)]


class H3SaveBridgeClip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsSaveBridgeClip",
            display_name="H3 Save Bridge Clip (Beta)",
            category=CATEGORY,
            description="Save the rendered MP4 beside its full H3 video/audio latents and first/last still guides.",
            inputs=[
                io.Video.Input("video", tooltip="Connect Create Video at 24 fps using the decoded H3 video and audio."),
                io.Latent.Input("latent", tooltip="Connect the same final joint latent that feeds both decoders."),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.String.Input("filename_prefix", default="h3_bridge/source/clip"),
            ],
            outputs=[H3Clip.Output(display_name="clip")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, video, latent, video_vae, audio_vae, filename_prefix):
        return save_bridge_clip(video, latent, video_vae, audio_vae, filename_prefix,
                                cls.hidden.prompt, cls.hidden.extra_pnginfo)


@file_errors("save the H3 bridge clip and sidecar")
def save_bridge_clip(video, latent, video_vae, audio_vae, filename_prefix, prompt=None, extra_pnginfo=None):
    frames, width, height = clip_geometry(latent)
    identity = [vae_identity(video_vae, MiniMaxH3VideoVAE), vae_identity(audio_vae, MiniMaxH3AudioVAE)]
    verify_media(video, (frames, width, height))
    components = video.get_components()
    if components.audio is None:
        raise ValueError("Connect the decoded H3 audio to Create Video to save a joint AV clip.")
    images = components.images[[0, -1], ..., :3]
    first_guide, last_guide = guide_latents(video_vae, images)
    samples, audio = av_streams(latent)
    tensors = {"video": samples.cpu().contiguous(), "audio": audio.cpu().contiguous(),
               "first_guide": first_guide, "last_guide": last_guide,
               "endpoints": images.clamp(0, 1).mul(255).round().to(device="cpu", dtype=torch.uint8).contiguous()}

    prefix = output_path(filename_prefix)
    root = Path(folder_paths.get_output_directory()).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    target = prefix.with_name(f"{prefix.name}_{uuid4().hex[:12]}.mp4")
    sidecar = target.with_suffix(CLIP_SUFFIX)
    metadata = {}
    if not args.disable_metadata:
        metadata.update(extra_pnginfo or {})
        if prompt is not None:
            metadata["prompt"] = prompt

    with TemporaryDirectory(prefix=".h3-", dir=target.parent) as temporary:
        staged_video = Path(temporary) / target.name
        staged_sidecar = Path(temporary) / "sidecar.tmp"
        video.save_to(str(staged_video), format=Types.VideoContainer.MP4,
                      codec=Types.VideoCodec.H264, metadata=metadata or None)
        verify_media(InputImpl.VideoFromFile(str(staged_video)), (frames, width, height))
        save_file(tensors, str(staged_sidecar), metadata={
            "format": CLIP_FORMAT, "frames": str(frames), "fps": str(int(FPS)),
            "width": str(width), "height": str(height), "vaes": json.dumps(identity),
            "mp4_sha256": video_digest(staged_video),
        })
        staged_sidecar.rename(sidecar)
        try:
            staged_video.rename(target)
        except OSError:
            sidecar.unlink(missing_ok=True)
            raise
    preview = ui.PreviewVideo([ui.SavedResult(target.name, target.parent.relative_to(root).as_posix(), io.FolderType.output)])
    saved_clip = {"latent": {"samples": comfy.nested_tensor.NestedTensor((tensors["video"], tensors["audio"]))},
                  "geometry": (frames, width, height), "video": InputImpl.VideoFromFile(str(target)),
                  "name": target.name, "vaes": identity, "endpoints": tensors["endpoints"],
                  "guides": (first_guide, last_guide)}
    paths = {"video": target.relative_to(root).as_posix(), "sidecar": sidecar.relative_to(root).as_posix()}
    return io.NodeOutput(saved_clip, ui={**preview.as_dict(), "h3_clip": [paths]})


def resolve_clip_path(value, suffix, default_dir):
    path = annotated_path(value, default_dir)
    for get_directory, kind in ((folder_paths.get_output_directory, io.FolderType.output),
                                (folder_paths.get_input_directory, io.FolderType.input)):
        root = Path(get_directory()).resolve()
        if path.is_relative_to(root) and ":" not in str(path.relative_to(root)) and path.suffix.lower() == suffix:
            return path, root, kind
    raise ValueError(f"Choose a {suffix} file inside the ComfyUI input or output folder.")


def find_output_sidecar(video):
    output = Path(folder_paths.get_output_directory()).resolve()
    expected_name = video.with_suffix(CLIP_SUFFIX).name
    digest = video_digest(video)
    candidates = sorted(output.rglob(f"*{CLIP_SUFFIX}"), key=lambda path: (path.name != expected_name, path))
    for candidate in candidates:
        candidate = candidate.resolve()
        if not candidate.is_relative_to(output) or ":" in str(candidate.relative_to(output)):
            continue
        try:
            with safe_open(str(candidate), framework="pt", device="cpu") as stored:
                meta = stored.metadata() or {}
        except (OSError, SafetensorError):
            continue
        if meta.get("format") == CLIP_FORMAT and meta.get("mp4_sha256") == digest:
            return candidate
    return None


@file_errors("locate the H3 clip and matching sidecar")
def selected_paths(video_file, video_path, sidecar_path):
    value = video_path.strip() or video_file
    if value == CHOOSE_CLIP:
        raise ValueError("Choose an H3 source video or enter its path.")
    default_dir = folder_paths.get_output_directory() if video_path.strip() else folder_paths.get_input_directory()
    path, root, kind = resolve_clip_path(value, ".mp4", default_dir)
    if sidecar_path.strip():
        sidecar, _, _ = resolve_clip_path(sidecar_path.strip(), ".safetensors", str(root))
    else:
        sidecar, _, _ = resolve_clip_path(str(path.with_suffix(CLIP_SUFFIX)), ".safetensors", str(root))
        if kind == io.FolderType.input and path.is_file() and not sidecar.is_file():
            sidecar = find_output_sidecar(path) or sidecar
    return path, sidecar, root, kind


@file_errors("load the H3 bridge clip and sidecar")
def load_clip(path, sidecar, manual):
    if not path.is_file():
        raise ValueError(f"Video file not found: {path.name}")
    if not sidecar.is_file():
        raise ValueError(f"Missing H3 sidecar {sidecar.name}. Keep it beside the MP4 or enter its path.")
    video_file = InputImpl.VideoFromFile(str(path))
    with safe_open(str(sidecar), framework="pt", device="cpu") as stored:
        meta = stored.metadata() or {}
        legacy = meta.get("format") == STATE_FORMAT
        if meta.get("format") != CLIP_FORMAT and not (legacy and manual):
            raise ValueError("Choose a paired H3 clip sidecar or manually select a matching continuation checkpoint.")
        if not legacy and meta.get("mp4_sha256") != video_digest(path):
            raise ValueError("The sidecar belongs to a different MP4. Select the sidecar for this exact export.")
        latent = {"samples": comfy.nested_tensor.NestedTensor((stored.get_tensor("video"), stored.get_tensor("audio")))}
        frames, width, height = clip_geometry(latent)
        verify_media(video_file, (frames, width, height))
        clip = {"latent": latent, "geometry": (frames, width, height), "video": video_file, "name": path.name}
        if legacy:
            state = json.loads(meta["state"])
            validate_state({**state, "latent": latent})
            if state.get("loop_closed"):
                raise ValueError("Select a continuation checkpoint before loop closure for a matching untrimmed MP4.")
        else:
            if (meta.get("frames"), meta.get("width"), meta.get("height"), meta.get("fps")) != (
                    str(frames), str(width), str(height), str(int(FPS))):
                raise ValueError("The H3 sidecar metadata does not match its latent tensors.")
            endpoints = stored.get_tensor("endpoints")
            guides = (stored.get_tensor("first_guide"), stored.get_tensor("last_guide"))
            if endpoints.shape != (2, height, width, 3) or endpoints.dtype != torch.uint8 or any(
                    guide.shape != (1, 24, 1, height // 16, width // 16) or not guide.is_floating_point() for guide in guides):
                raise ValueError("The H3 sidecar's still guides do not match its video canvas.")
            clip.update(vaes=json.loads(meta["vaes"]), endpoints=endpoints, guides=guides)
    return clip


class H3LoadBridgeClip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        input_root = Path(folder_paths.get_input_directory())
        output_root = Path(folder_paths.get_output_directory())
        input_files = sorted(path.name for path in input_root.glob("*.mp4") if path.is_file())
        output_files = sorted(f"{path.relative_to(output_root).as_posix()} [output]"
                              for path in (output_root / "h3_bridge" / "source").rglob("*.mp4"))
        return io.Schema(
            node_id="H3ExperimentsLoadBridgeClip",
            display_name="H3 Load Bridge Clip (Beta)",
            category=CATEGORY,
            description="Load an H3 source MP4 and its sidecar. Uploaded copies automatically match their original output sidecar by hash.",
            inputs=[
                io.Combo.Input("video_file", options=[CHOOSE_CLIP, *output_files, *input_files], upload=io.UploadType.video),
                io.String.Input("video_path", default="", tooltip="Optional path instead of the picker. Relative paths start in output. Use [input] for a relative input path."),
                io.String.Input("sidecar_path", default="", tooltip="Leave blank for automatic lookup beside the MP4 or in output for uploaded copies. Set a path to use a specific sidecar or a matching legacy checkpoint."),
            ],
            outputs=[H3Clip.Output(), io.String.Output(display_name="status")],
            has_intermediate_output=True,
        )

    @classmethod
    def validate_inputs(cls, video_file, video_path, sidecar_path):
        try:
            path, sidecar, _, _ = selected_paths(video_file, video_path, sidecar_path)
        except (ValueError, OSError) as error:
            return str(error)
        if not path.is_file():
            return f"Video file not found: {path.name}"
        if not sidecar.is_file():
            return f"Missing H3 sidecar {sidecar.name}. Use the original paired export or provide the sidecar path."
        return True

    @classmethod
    @file_errors("read the H3 bridge clip and sidecar")
    def fingerprint_inputs(cls, video_file, video_path, sidecar_path):
        path, sidecar, _, _ = selected_paths(video_file, video_path, sidecar_path)
        return [file_fingerprint(file) for file in (path, sidecar)]

    @classmethod
    def execute(cls, video_file, video_path, sidecar_path):
        path, sidecar, root, kind = selected_paths(video_file, video_path, sidecar_path)
        clip = load_clip(path, sidecar, manual=bool(sidecar_path.strip()))
        frames, width, height = clip["geometry"]
        source = "Paired sidecar verified" if "guides" in clip else "Manual legacy checkpoint (matched by timeline and canvas)"
        status = f"{source}: {path.name} · {frames} frames at 24 fps · {width}×{height}"
        subfolder = path.parent.relative_to(root)
        preview = ui.PreviewVideo([ui.SavedResult(path.name, "" if subfolder == Path(".") else subfolder.as_posix(), kind)])
        return io.NodeOutput(clip, status, ui={**preview.as_dict(), "h3_clip": [status]})
