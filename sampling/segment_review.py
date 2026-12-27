import copy
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid4

import torch

import comfy.nested_tensor
import folder_paths
import nodes
from comfy_api.latest import io
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_extras.nodes_audio import VAEDecodeAudio
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t
from comfy_extras.nodes_video import CreateVideo

from ..conditioning.flf_motion import H3FLFMotionContinuity
from ..conditioning.prompt_schedule import SCHEDULE_KEY
from ..file_io import file_errors
from ..latents.bridge_clip import CATEGORY, CLIP_SUFFIX, clip_geometry, guide_latents, load_clip, resolve_clip_path, save_bridge_clip
from .bridge import H3AssembleBridge, H3PrepareBridge, bridge_context, bridge_edit
from .clip_chain import H3LatentBridgeChainSampler, check_batch, pair_indices, sample_window
from .continuation import audio_tick, av_streams
from .segment_storage import assemble, save_changes, save_initial, write_state


PROCESS_SESSION = uuid4().hex
REVIEW_FORMAT = "h3_segment_review_v2"
H3ReviewData = io.Custom("H3_EXPERIMENTS_REVIEW_DATA")
BRIDGE_FIELDS = ("motion_prompt", "gap_frames", "bind_frames", "editable_tail", "editable_head", "edit_profile",
                 "context_a_frames", "context_b_frames", "endpoint_inset_frames")


def request_data(raw):
    request = json.loads(raw)
    request["session"] = UUID(request["session"]).hex
    request["id"] = UUID(request["id"]).hex
    return request


def state_path(request):
    root = Path(folder_paths.get_temp_directory()).resolve()
    path = (root / "h3_segment_review" / PROCESS_SESSION / UUID(request["session"]).hex / "current.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("The review cache must stay inside ComfyUI/temp.")
    return path


def read_clip(path):
    video, _, _ = resolve_clip_path(path, ".mp4", folder_paths.get_output_directory())
    sidecar, _, _ = resolve_clip_path(str(video.with_suffix(CLIP_SUFFIX)), ".safetensors", folder_paths.get_output_directory())
    return load_clip(video, sidecar, False)


def timeline(sources, bridges):
    segments, cursor = [], 0
    for i, source in enumerate(sources):
        end = cursor + source["frames"]
        segments.append({"id": f"source:{i}", "label": f"Source {i + 1}", "kind": "source", "index": i,
            "start": cursor, "end": end, "frames": source["frames"], "seed": source["seed"],
            "video_start": cursor // 17 * 5, "video_end": video_latent_t(end),
            "audio_start": audio_tick(end) - audio_tick(source["frames"]), "audio_end": audio_tick(end)})
        cursor = end
        if i < len(bridges):
            bridge = bridges[i]
            segments.append({"id": f"bridge:{i}", "label": f"Bridge {i + 1}", "kind": "bridge", "index": i,
                "start": cursor, "end": cursor + bridge["frames"], "frames": bridge["frames"],
                "video_start": video_latent_t(cursor), "video_end": (cursor + bridge["frames"]) // 17 * 5,
                "audio_start": audio_tick(cursor),
                "audio_end": audio_tick(cursor + bridge["frames"] + sources[i + 1]["frames"]) - audio_tick(sources[i + 1]["frames"]),
                "seed": bridge["seed"], "settings": bridge.get("settings", {}), "repair_sides": bridge.get("repair_sides", [])})
            cursor += bridge["frames"]
    return segments


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def affected_joins(segments, settings, selected):
    by_id = {s["id"]: s for s in segments}
    if not selected or any(key not in by_id for key in selected):
        raise ValueError("Select one or more segments from this run.")
    writes, reads = {}, {}
    for s in segments:
        if s["kind"] == "source":
            writes[s["id"]] = (s["start"], s["end"])
            continue
        a, b = by_id[f"source:{s['index']}"], by_id[f"source:{s['index'] + 1}"]
        ac = bridge_context(settings["context_a_frames"], a["end"])
        bc = bridge_context(settings["context_b_frames"], b["frames"], allow_zero=True)
        bw = bc or bridge_context(90 if settings["editable_head"] > 39 else 39, b["frames"])
        tail = bridge_edit(settings["editable_tail"], ac, tail=True)[0]
        head = bridge_edit(settings["editable_head"], bw, tail=False)[0]
        writes[s["id"]] = (s["start"] - tail, s["end"] + head)
        # Include the endpoint even when B motion context is disabled.
        prior = {**settings, **s["settings"]}
        read_a = bridge_context(prior["context_a_frames"], a["end"])
        read_b = bridge_context(prior["context_b_frames"], b["frames"], allow_zero=True)
        reads[s["id"]] = {"a": (s["start"] - read_a, s["start"]), "b": (s["end"], s["end"] + max(1, read_b))}
    planned = set(selected)
    repairs = {key: [side for side, window in sides.items() if any(overlaps(window, writes[s]) for s in planned)]
               for key, sides in reads.items() if key not in planned}
    return planned, {key: sides for key, sides in repairs.items() if sides}


def source_slice(full, segment):
    video, audio = av_streams(full)
    return {"samples": comfy.nested_tensor.NestedTensor((
        video[:, :, segment["video_start"]:segment["video_end"]].clone(),
        audio[..., segment["audio_start"]:segment["audio_end"]].clone()))}


def replace_source(full, segment, replacement):
    if clip_geometry(replacement) != (segment["frames"], *clip_geometry(full)[1:]):
        raise ValueError("Source duration or canvas changed. Run the sampler again to create a new chain.")
    video, audio = av_streams(full)
    rv, ra = av_streams(replacement)
    return {"samples": comfy.nested_tensor.NestedTensor((
        torch.cat((video[:, :, :segment["video_start"]], rv.to(video), video[:, :, segment["video_end"]:]), dim=2),
        torch.cat((audio[..., :segment["audio_start"]], ra.to(audio), audio[..., segment["audio_end"]:]), dim=-1)))}


def refresh_clip(latent, reference, video_vae, bind):
    video, _ = av_streams(latent)
    rows = video_latent_t(reference["geometry"][0])
    images = nodes.VAEDecode().decode(video_vae, {"samples": video[:, :, -rows:].clone()})[0][[0, -1], ..., :3]
    guides = guide_latents(video_vae, images) if bind else (None, None)
    return {**reference, "latent": latent, "geometry": clip_geometry(latent), "guides": guides,
            "endpoints": images.clamp(0, 1).mul(255).round().to(device="cpu", dtype=torch.uint8)}


def bridge_window(full, segments, index, references, clip, video_vae, audio_vae, settings):
    a, b = segments[index * 2], segments[index * 2 + 2]
    video, audio = av_streams(full)
    prefix = {"samples": comfy.nested_tensor.NestedTensor((video[:, :, :a["video_end"]].clone(), audio[..., :a["audio_end"]].clone()))}
    left = refresh_clip(prefix, references[index], video_vae, settings["bind_frames"])
    right = refresh_clip(source_slice(full, b), references[index + 1], video_vae, settings["bind_frames"])
    positive, target, plan, _ = H3PrepareBridge.execute(left, right, clip, video_vae, audio_vae,
        **{key: settings[key] for key in BRIDGE_FIELDS if key != "endpoint_inset_frames"}).result
    if plan.total_frames != b["end"]:
        raise ValueError("Bridge duration changed. Run the sampler again to create a new chain.")
    if settings["bind_frames"] and settings["endpoint_inset_frames"]:
        positive = H3FLFMotionContinuity.execute(positive, settings["endpoint_inset_frames"]).result[0]
    return positive, target, plan


def replace_bridge(full, sampled, plan, b_segment):
    joined = H3AssembleBridge.execute(sampled, plan).result[0]
    video, audio = av_streams(full)
    jv, ja = av_streams(joined)
    result = {"samples": comfy.nested_tensor.NestedTensor((
        torch.cat((jv.to(video), video[:, :, b_segment["video_end"]:]), dim=2),
        torch.cat((ja.to(audio), audio[..., b_segment["audio_end"]:]), dim=-1)))}
    clip_geometry(result)
    return result


def repair_window(full, target, plan, a, b, sides):
    video, audio = av_streams(full)
    tv, ta = av_streams(target)
    video_start = a["video_end"] - video_latent_t(plan.a_context)
    audio_start = audio_tick(a["end"] - plan.a_context)
    samples = (video[:, :, video_start:video_start + tv.shape[2]].clone(),
               audio[..., audio_start:audio_start + ta.shape[-1]].clone())
    middle_row = (a["video_end"] + b["video_start"]) // 2
    middle_frame = middle_row // len(FRAME_PER_TOKEN) * sum(FRAME_PER_TOKEN) + sum(FRAME_PER_TOKEN[:middle_row % len(FRAME_PER_TOKEN)])
    boundaries = ((a["video_end"] - video_start, middle_row - video_start, b["video_start"] - video_start),
                  (a["audio_end"] - audio_start, audio_tick(middle_frame) - audio_start, b["audio_start"] - audio_start))
    masks = [torch.zeros_like(mask) for mask in target["noise_mask"].tensors]
    for mask, dimension, (start, middle, end) in zip(masks, (2, -1), boundaries):
        mask = mask.movedim(dimension, -1)
        if len(sides) == 2:
            mask[..., start:end] = 1
        elif sides == ["a"]:
            mask[..., start:middle] = torch.linspace(1, 0, middle - start + 1, device=mask.device, dtype=mask.dtype)[:-1]
        else:
            mask[..., middle:end] = torch.linspace(0, 1, end - middle + 1, device=mask.device, dtype=mask.dtype)[1:]
    return {"samples": comfy.nested_tensor.NestedTensor(samples), "noise_mask": comfy.nested_tensor.NestedTensor(masks)}


def preserve_locked(sampled, target):
    return {"samples": comfy.nested_tensor.NestedTensor(tuple(
        torch.where(mask.to(result.device) != 0, result, original.to(result))
        for result, original, mask in zip(av_streams(sampled), av_streams(target), target["noise_mask"].tensors)))}


def reroll_seed(request_id, segment_id, previous):
    seed = int.from_bytes(hashlib.sha256(f"{request_id}:{segment_id}".encode()).digest()[:8], "big")
    return (seed + 1) % (2 ** 64) if str(seed) == str(previous) else seed


def sample_seed(model, positive, noise, sampler, sigmas, latent, seed):
    local_noise = copy.copy(noise)
    local_noise.seed = seed
    return sample_window(model, positive, local_noise, sampler, sigmas, latent, 0)


def save_result(latent, video_vae, audio_vae, prefix, prompt, metadata):
    images = nodes.VAEDecode().decode(video_vae, latent)[0]
    audio = VAEDecodeAudio.execute(audio_vae, latent).result[0]
    video = CreateVideo.execute(images, FPS, audio).result[0]
    return save_bridge_clip(video, latent, video_vae, audio_vae, prefix, prompt, metadata)


def source_record(clip, paths, index, seed):
    return {**paths, "index": index, "seed": str(seed) if seed is not None else None, "frames": clip["geometry"][0]}


def review_payload(state, request, settings):
    segments = timeline(state["sources"], state["bridges"])
    for s in segments:
        if s["kind"] == "bridge":
            s["context_start"] = max(0, s["start"] - max(17, settings["context_a_frames"], settings["editable_tail"]))
            s["context_end"] = min(segments[-1]["end"], s["end"] + max(17, settings["context_b_frames"], settings["editable_head"]))
        else:
            s["context_start"], s["context_end"] = s["start"], s["end"]
    return {"session": request["session"], "request_id": state["request_id"], "segments": segments, "fps": FPS,
            "report": state["report"], "settings": settings}


def current_clip(state, path):
    current = state["current"]
    latent = assemble(current, path)
    return {"latent": latent, "geometry": clip_geometry(latent), "vaes": current["vaes"], "name": "current review timeline"}


def source_schedule(positive):
    schedule = positive[0][1].get(SCHEDULE_KEY)
    if not schedule or not schedule.get("frame_chain") or schedule.get("loop_all"):
        raise ValueError("Connect H3 FLF Continuation Schedule with Loop all off.")
    entries = schedule["entries"]
    if len(entries) % 2 == 0:
        raise ValueError("Use separate image pairs (an even number of images) for segment review.")
    return entries, pair_indices(len(entries), "separate_pairs")


def requested_review(prompt, sampler_id, indices, latent, settings):
    for node in (prompt or {}).values():
        if node["class_type"] != "H3ExperimentsSegmentReview":
            continue
        inputs = node["inputs"]
        if inputs.get("review_data") != [str(sampler_id), 1] or not inputs.get("request_json"):
            continue
        request = request_data(inputs["request_json"])
        path = state_path(request)
        if not path.is_file():
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["request_id"] == request["id"] or not request.get("selected"):
            continue
        current = current_clip(state, path)
        if ([s["index"] for s in state["sources"]] != indices
                or clip_geometry(latent) != (state["sources"][0]["frames"], *current["geometry"][1:])
                or any(b["frames"] != settings["gap_frames"] for b in state["bridges"])):
            continue
        original = current_clip({**state, "current": state["original"]}, path)
        return original["latent"], request["session"]
    return None


class H3SegmentChainSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        fields = copy.deepcopy(H3LatentBridgeChainSampler.define_schema().inputs[1:])
        return io.Schema(node_id="H3ExperimentsSegmentChainSampler", display_name="H3 Segment Chain Sampler (Beta)", category=CATEGORY,
            description="Generate a separate-pair chain. The full AV latent feeds normal decode/save nodes. Review data enables optional downstream segment rerolls without changing this sampler's result.",
            inputs=[io.Model.Input("source_model"), io.Noise.Input("source_noise"), io.Sampler.Input("source_sampler"),
                io.Sigmas.Input("source_sigmas"), io.Conditioning.Input("source_positive"), io.Latent.Input("source_latent")] + fields + [
                io.String.Input("filename_prefix", default="h3_bridge/chains/review/source", tooltip="Prefix for source clips and their sidecars. The complete video is saved by downstream nodes.")],
            outputs=[io.Latent.Output(display_name="full AV sequence"), H3ReviewData.Output(display_name="review data")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo, io.Hidden.unique_id])

    @classmethod
    @file_errors("create the H3 segment review")
    def execute(cls, source_model, source_noise, source_sampler, source_sigmas, source_positive, source_latent,
                model, noise, sampler, sigmas, clip, video_vae, audio_vae, motion_prompt, gap_frames, bind_frames,
                editable_tail, editable_head, edit_profile, context_a_frames=39, context_b_frames=39, endpoint_inset_frames=0,
                filename_prefix="h3_bridge/chains/review/source"):
        settings = dict(motion_prompt=motion_prompt, gap_frames=12 + 17 * max(0, (gap_frames - 12 + 8) // 17),
            bind_frames=bind_frames, editable_tail=editable_tail, editable_head=editable_head, edit_profile=edit_profile,
            context_a_frames=context_a_frames, context_b_frames=context_b_frames, endpoint_inset_frames=endpoint_inset_frames)
        sampling = dict(source_model=source_model, source_noise=source_noise, source_sampler=source_sampler,
            source_sigmas=source_sigmas, source_positive=source_positive, source_latent=source_latent,
            model=model, noise=noise, sampler=sampler, sigmas=sigmas, clip=clip, video_vae=video_vae, audio_vae=audio_vae,
            filename_prefix=filename_prefix)
        metadata, prompt = cls.hidden.extra_pnginfo or {}, cls.hidden.prompt
        entries, indices = source_schedule(source_positive)
        requested = requested_review(prompt, cls.hidden.unique_id, indices, source_latent, settings)
        if requested is not None:
            original, session = requested
            return io.NodeOutput(original, dict(session=session, sampling=sampling, settings=settings))
        clips, sources = [], []
        for index in indices:
            seed = (source_noise.seed + index) % (2 ** 64)
            sampled = sample_seed(source_model, [entries[index]], source_noise, source_sampler, source_sigmas, source_latent, seed)
            source_metadata = {**metadata, "h3_review_segment": {"images": [index + 1, index + 2], "seed": str(seed)}}
            saved = save_result(sampled, video_vae, audio_vae, f"{filename_prefix}_{index + 1:03d}", prompt, source_metadata)
            clips.append(saved.result[0])
            sources.append(source_record(saved.result[0], saved.ui["h3_clip"][0], index, seed))
        full, _ = H3LatentBridgeChainSampler.execute(dict(pairing="separate_pairs", indices=indices, clips=clips),
            model, noise, sampler, sigmas, clip, video_vae, audio_vae, **settings).result
        request = dict(session=uuid4().hex, id=uuid4().hex)
        path = state_path(request)
        bridges = [dict(frames=settings["gap_frames"], seed=str((noise.seed + i) % (2 ** 64)), settings=settings)
                   for i in range(len(clips) - 1)]
        manifest = save_initial(full, clips[0]["vaes"], timeline(sources, bridges),
            {f"source:{i}": (c, s["sidecar"]) for i, (c, s) in enumerate(zip(clips, sources))}, path)
        state = dict(format=REVIEW_FORMAT, request_id=request["id"], sources=sources, bridges=bridges,
            current=manifest, original=manifest, settings=settings,
            report=f"Generated {len(clips)} sources and {len(clips) - 1} bridges.")
        write_state(state, path)
        return io.NodeOutput(full, dict(session=request["session"], sampling=sampling, settings=settings))


class H3SegmentReview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ExperimentsSegmentReview", display_name="H3 Segment Review (Beta)", category=CATEGORY,
            description="Review and reroll the current sampler run. Affected bridge sides repair automatically without cascading. Connect this latent output to normal AV decoders and a video output node for previews and saving.",
            inputs=[H3ReviewData.Input("review_data"), io.String.Input("request_json", default="", socketless=True)],
            outputs=[io.Latent.Output(display_name="full AV sequence")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo], is_output_node=True)

    @classmethod
    @file_errors("update the H3 segment review")
    def execute(cls, review_data, request_json=""):
        session = review_data["session"]
        path = state_path(dict(session=session))
        if not path.is_file():
            raise ValueError("This review session expired. Run the sampler again to create a new chain.")
        state = json.loads(path.read_text(encoding="utf-8"))
        request = request_data(request_json) if request_json else dict(session=session, id=state["request_id"])
        if request["session"] != session:
            request = dict(session=session, id=state["request_id"])
        current = current_clip(state, path)
        settings, p = review_data["settings"], review_data["sampling"]
        if request["id"] == state["request_id"]:
            return io.NodeOutput(current["latent"], ui={"h3_segment_review": [review_payload(state, request, settings)]})
        references = [read_clip(s["video"]) for s in state["sources"]]
        check_batch(dict(pairing="separate_pairs", clips=[current, *references]), "separate_pairs", p["video_vae"], p["audio_vae"])
        segments = timeline(state["sources"], state["bridges"])
        planned, repairs = affected_joins(segments, settings, request.get("selected", []))
        full, changed, replacements = current["latent"], [], {}
        metadata, prompt = cls.hidden.extra_pnginfo or {}, cls.hidden.prompt
        for s in segments[::2]:
            if s["id"] not in planned:
                continue
            entries, _ = source_schedule(p["source_positive"])
            seed = reroll_seed(request["id"], s["id"], s["seed"])
            index = state["sources"][s["index"]]["index"]
            sampled = sample_seed(p["source_model"], [entries[index]], p["source_noise"], p["source_sampler"],
                                  p["source_sigmas"], p["source_latent"], seed)
            full = replace_source(full, s, sampled)
            source_metadata = {**metadata, "h3_review_segment": {"images": [index + 1, index + 2], "seed": str(seed)}}
            saved = save_result(sampled, p["video_vae"], p["audio_vae"], f"{p['filename_prefix']}_{index + 1:03d}", prompt, source_metadata)
            references[s["index"]] = saved.result[0]
            state["sources"][s["index"]] = source_record(saved.result[0], saved.ui["h3_clip"][0], index, seed)
            replacements[s["id"]] = (saved.result[0], saved.ui["h3_clip"][0]["sidecar"])
            changed.append(s["label"])
        operations = [s for s in segments[1::2] if s["id"] in planned] + [s for s in segments[1::2] if s["id"] in repairs]
        for s in operations:
            sides = repairs.get(s["id"], [])
            operation_settings = {**settings, "editable_tail": 0, "editable_head": 0} if sides else settings
            positive, target, plan = bridge_window(full, segments, s["index"], references, p["clip"], p["video_vae"], p["audio_vae"], operation_settings)
            if sides:
                target = repair_window(full, target, plan, segments[s["index"] * 2], segments[s["index"] * 2 + 2], sides)
            seed = reroll_seed(request["id"], s["id"], s["seed"])
            sampled = sample_seed(p["model"], positive, p["noise"], p["sampler"], p["sigmas"], target, seed)
            if sides:
                sampled = preserve_locked(sampled, target)
            full = replace_bridge(full, sampled, plan, segments[s["index"] * 2 + 2])
            state["bridges"][s["index"]].update(seed=str(seed), settings=settings, repair_sides=sides)
            changed.append(s["label"] + (" (repair " + "/".join("start" if side == "a" else "end" for side in sides) + ")" if sides else ""))
        state.update(request_id=request["id"], current=save_changes(full, current["latent"], state["current"], path, replacements),
                     report=f"Updated: {', '.join(changed)}. Other latent regions preserved.")
        write_state(state, path)
        return io.NodeOutput(full, ui={"h3_segment_review": [review_payload(state, request, settings)]})
