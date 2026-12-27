import json
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

import comfy.nested_tensor
import folder_paths

from ..latents.bridge_clip import CLIP_SUFFIX, clip_geometry, resolve_clip_path
from .continuation import av_streams


STREAMS = (("video", 2), ("audio", -1))


def piece_path(filename, manifest_path):
    # Saved source sidecars live in output. Only the edit pieces live beside the session manifest.
    if filename.endswith(CLIP_SUFFIX):
        return resolve_clip_path(filename, ".safetensors", folder_paths.get_output_directory())[0]
    root = manifest_path.parent.resolve()
    candidate = (root / filename).resolve()
    if candidate.is_relative_to(root) and candidate.suffix == ".safetensors" and ":" not in str(candidate.relative_to(root)):
        return candidate
    if Path(filename).is_absolute():
        return resolve_clip_path(filename, ".safetensors", folder_paths.get_output_directory())[0]
    raise ValueError("Review pieces must stay inside this session or the ComfyUI input/output folders.")


def assemble(manifest, path):
    streams = []
    for name, dimension in STREAMS:
        pieces = []
        for segment in manifest["segments"]:
            for part in segment[name]:
                with safe_open(str(piece_path(part["file"], path)), framework="pt", device="cpu") as stored:
                    tensor = stored.get_slice(name)
                    index = [slice(None)] * len(tensor.get_shape())
                    index[dimension] = slice(part["start"], part["end"])
                    pieces.append(tensor[tuple(index)])
        streams.append(torch.cat(pieces, dim=dimension))
    latent = {"samples": comfy.nested_tensor.NestedTensor(tuple(streams))}
    if clip_geometry(latent) != tuple(manifest["geometry"]):
        raise ValueError("The review piece manifest does not match its AV timeline.")
    return latent


def splice(parts, start, end, replacement):
    prefix, suffix, cursor = [], [], 0
    for part in parts:
        length = part["end"] - part["start"]
        left = max(0, min(length, start - cursor))
        right = max(0, min(length, end - cursor))
        if left:
            prefix.append({**part, "end": part["start"] + left})
        if right < length:
            suffix.append({**part, "start": part["start"] + right})
        cursor += length
    return prefix + [replacement] + suffix


def store_changes(segment, before, after, path):
    changed, tensors = {}, {}
    for (name, dimension), old, new in zip(STREAMS, before, after):
        new = new.cpu()
        if old is None or old.dtype != new.dtype:
            ranges = [(0, new.shape[dimension])]
        else:
            old = old.cpu()
            new_bytes = new.movedim(dimension, 0).contiguous().view(torch.uint8).flatten(1)
            old_bytes = old.movedim(dimension, 0).contiguous().view(torch.uint8).flatten(1)
            rows = (new_bytes != old_bytes).any(dim=1).nonzero().flatten()
            if not rows.numel():
                continue
            ranges = []
            for row in rows.tolist():
                if ranges and ranges[-1][1] == row:
                    ranges[-1] = (ranges[-1][0], row + 1)
                else:
                    ranges.append((row, row + 1))
        changed[name] = ranges
        tensors[name] = torch.cat([new.narrow(dimension, start, end - start) for start, end in ranges], dim=dimension).contiguous()
    if not changed:
        return segment
    filename = f"pieces/{uuid4().hex}.safetensors"
    target = piece_path(filename, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".tmp")
    try:
        save_file(tensors, str(staged))
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    result = dict(segment)
    for name, ranges in changed.items():
        offset = 0
        for start, end in ranges:
            result[name] = splice(result[name], start, end, {"file": filename, "start": offset, "end": offset + end - start})
            offset += end - start
    return result


def segment_streams(streams, segment):
    return tuple(tensor.narrow(dimension, segment[f"{name}_start"], segment[f"{name}_end"] - segment[f"{name}_start"])
                 for (name, dimension), tensor in zip(STREAMS, streams))


def source_parts(segment, reference):
    clip, filename = reference
    before = av_streams(clip["latent"])
    return {**segment, **{name: [{"file": filename, "start": 0, "end": tensor.shape[dimension]}]
                         for (name, dimension), tensor in zip(STREAMS, before)}}, before


def save_initial(latent, vaes, segments, references, path):
    streams, saved = av_streams(latent), []
    try:
        for segment in segments:
            part = {key: segment[key] for key in ("id", "video_start", "video_end", "audio_start", "audio_end")}
            if segment["id"] in references:
                part, before = source_parts(part, references[segment["id"]])
            else:
                part.update(video=[], audio=[])
                before = (None, None)
            saved.append(store_changes(part, before, segment_streams(streams, segment), path))
    except (OSError, SafetensorError):
        prune_unreferenced(path)
        raise
    return dict(vaes=vaes, geometry=clip_geometry(latent), segments=saved)


def save_changes(latent, previous_latent, manifest, path, replacements):
    old_streams, new_streams = av_streams(previous_latent), av_streams(latent)
    saved = []
    try:
        for segment in manifest["segments"]:
            if segment["id"] in replacements:
                part, before = source_parts(segment, replacements[segment["id"]])
            else:
                part, before = segment, segment_streams(old_streams, segment)
            saved.append(store_changes(part, before, segment_streams(new_streams, segment), path))
    except (OSError, SafetensorError):
        prune_unreferenced(path)
        raise
    return {**manifest, "segments": saved}


def prune_unreferenced(path):
    state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    used = {piece_path(part["file"], path) for version in ("original", "current")
            for segment in state.get(version, {}).get("segments", []) for name, _ in STREAMS for part in segment[name]}
    root = path.parent.resolve()
    for candidate in (root / "pieces").glob("*.safetensors"):
        if (len(candidate.stem) == 32 and all(c in "0123456789abcdef" for c in candidate.stem)
                and candidate.resolve().is_relative_to(root) and candidate.resolve() not in used):
            candidate.unlink()


def write_state(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    try:
        staged.write_text(json.dumps(state, indent=2), encoding="utf-8")
        staged.replace(path)
    except OSError:
        prune_unreferenced(path)
        raise
    finally:
        staged.unlink(missing_ok=True)
    prune_unreferenced(path)
