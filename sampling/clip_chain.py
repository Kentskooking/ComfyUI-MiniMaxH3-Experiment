import copy
import json
import logging
from uuid import uuid4

import torch

import comfy.model_management
import comfy.nested_tensor
import nodes
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_api.latest import io
from comfy_extras.nodes_audio import VAEDecodeAudio
from comfy_extras.nodes_custom_sampler import BasicGuider, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t
from comfy_extras.nodes_video import CreateVideo

from ..conditioning.flf_motion import H3FLFMotionContinuity
from ..conditioning.prompt_schedule import SCHEDULE_KEY
from ..latents.bridge_clip import CATEGORY, clip_geometry, load_clip, save_bridge_clip, vae_identity
from .bridge import H3AssembleBridge, H3PrepareBridge, bridge_context, bridge_edit
from .continuation import audio_tick, av_streams, output_path
from .seam_refinement import H3PrepareAVSeamRefinement, connector_edit, mask_edge, prepare_seams


H3ClipBatch = io.Custom("H3_EXPERIMENTS_CLIP_BATCH")
BATCH_FORMAT = "h3_flf_clip_batch_v1"


def pair_indices(transitions, pairing):
    if transitions < 1:
        raise ValueError("Use an FLF schedule with at least two images.")
    if pairing == "adjacent":
        return list(range(transitions))
    if pairing != "separate_pairs":
        raise ValueError("Choose adjacent or separate_pairs.")
    indices = list(range(0, transitions, 2))
    if indices[-1] != transitions - 1:
        indices.append(transitions - 1)
    return indices


def batch_path(value):
    path = output_path(value)
    if any(":" in part for part in path.parts[1:]):
        raise ValueError("Choose a standard batch filename inside ComfyUI/output.")
    return path


def sample_window(model, positive, noise, sampler, sigmas, latent, index):
    comfy.model_management.throw_exception_if_processing_interrupted()
    local_noise = copy.copy(noise)
    local_noise.seed = (noise.seed + index) % (2 ** 64)
    guider = BasicGuider.execute(model, positive).result[0]
    return SamplerCustomAdvanced.execute(local_noise, guider, sampler, sigmas, latent).result[0]


def sampler_inputs():
    return [io.Model.Input("model"), io.Noise.Input("noise"), io.Sampler.Input("sampler"), io.Sigmas.Input("sigmas")]


def check_batch(batch, pairing, video_vae, audio_vae):
    if batch["pairing"] != pairing:
        raise ValueError(f"Use a {pairing} FLF clip batch for this chain sampler.")
    clips = batch["clips"]
    identity = [vae_identity(video_vae, MiniMaxH3VideoVAE), vae_identity(audio_vae, MiniMaxH3AudioVAE)]
    geometry = clip_geometry(clips[0]["latent"])
    for clip in clips:
        if clip["vaes"] != identity:
            raise ValueError(f"Load the original video/audio VAEs for {clip['name']}.")
        if clip_geometry(clip["latent"])[1:] != geometry[1:]:
            raise ValueError("Use one H3 canvas for all clips in the chain.")


class H3FLFClipBatchSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsFLFClipBatchSampler", display_name="H3 FLF Clip Batch Sampler (Beta)", category=CATEGORY,
            description="Generate independent native first/last-frame clips from an FLF schedule. Save every clip and its sidecar before the joining pass.",
            inputs=sampler_inputs() + [io.Conditioning.Input("positive"), io.Latent.Input("latent"),
                io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                io.Combo.Input("pairing", options=["adjacent", "separate_pairs"]),
                io.String.Input("filename_prefix", default="h3_bridge/chains/source")],
            outputs=[H3ClipBatch.Output(display_name="clip batch"), io.String.Output(display_name="batch manifest")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo], is_output_node=True)

    @classmethod
    def execute(cls, model, noise, sampler, sigmas, positive, latent, video_vae, audio_vae, pairing, filename_prefix):
        schedule = positive[0][1].get(SCHEDULE_KEY)
        if not schedule or not schedule.get("frame_chain") or schedule.get("loop_all"):
            raise ValueError("Connect H3 FLF Continuation Schedule with Loop all off.")
        entries = schedule["entries"]
        indices = pair_indices(len(entries), pairing)
        prefix = batch_path(filename_prefix)
        manifest = prefix.with_name(f"{prefix.name}_{uuid4().hex[:12]}.h3batch.json")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        record = {"format": BATCH_FORMAT, "pairing": pairing, "transitions": len(entries), "complete": False, "clips": []}
        clips, previews = [], []
        for ordinal, index in enumerate(indices):
            logging.info("H3 FLF source %s/%s: images %s to %s", ordinal + 1, len(indices), index + 1, index + 2)
            sampled = sample_window(model, [entries[index]], noise, sampler, sigmas, latent, index)
            images = nodes.VAEDecode().decode(video_vae, sampled)[0]
            audio = VAEDecodeAudio.execute(audio_vae, sampled).result[0]
            video = CreateVideo.execute(images, FPS, audio).result[0]
            seed = (noise.seed + index) % (2 ** 64)
            metadata = {**(cls.hidden.extra_pnginfo or {}), "h3_chain_clip": {"images": [index + 1, index + 2], "seed": seed}}
            saved = save_bridge_clip(video, sampled, video_vae, audio_vae, f"{prefix}_{index + 1:03d}_to_{index + 2:03d}",
                                     cls.hidden.prompt, metadata)
            clips.append(saved.result[0])
            paths = saved.ui["h3_clip"][0]
            record["clips"].append({"transition": index, "seed": seed, **paths})
            record["complete"] = ordinal == len(indices) - 1
            staged = manifest.with_suffix(".tmp")
            staged.write_text(json.dumps(record, indent=2), encoding="utf-8")
            staged.replace(manifest)
            previews.extend(saved.ui.get("images", []))
            del images, audio, video, sampled
        batch = {"pairing": pairing, "indices": indices, "clips": clips}
        return io.NodeOutput(batch, str(manifest), ui={"images": previews, "animated": (True,), "h3_batch": [str(manifest)]})


class H3LoadFLFClipBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ExperimentsLoadFLFClipBatch", display_name="H3 Load FLF Clip Batch (Beta)", category=CATEGORY,
            inputs=[io.String.Input("manifest_path", default="h3_bridge/chains/source.h3batch.json")],
            outputs=[H3ClipBatch.Output(display_name="clip batch")])

    @classmethod
    def fingerprint_inputs(cls, manifest_path):
        return float("nan")

    @classmethod
    def execute(cls, manifest_path):
        record = json.loads(batch_path(manifest_path).read_text(encoding="utf-8"))
        if record.get("format") != BATCH_FORMAT or not record.get("complete"):
            raise ValueError("Choose a completed H3 FLF clip batch manifest.")
        indices = pair_indices(record["transitions"], record["pairing"])
        if [item["transition"] for item in record["clips"]] != indices:
            raise ValueError("The batch manifest is missing or reordering source clips.")
        clips = [load_clip(batch_path(item["video"]), batch_path(item["sidecar"]), False) for item in record["clips"]]
        return io.NodeOutput({"pairing": record["pairing"], "indices": indices, "clips": clips})


def prepare_pair(a, b, a_tail, b_head, profile, context_a, context_b):
    """Join two adjacent FLF clips with one native 5-frame endpoint overlap."""
    af, width, height = clip_geometry(a)
    bf, bw, bh = clip_geometry(b)
    if (width, height) != (bw, bh):
        raise ValueError("Use one H3 canvas for the chain.")
    ac, bc = bridge_context(context_a, af), bridge_context(context_b, bf)
    av, aa = av_streams(a)
    bv, ba = av_streams(b)
    total = af + bf - 5
    b_ticks = audio_tick(total) - aa.shape[-1]
    full = (torch.cat((av, bv[:, :, 2:].to(av.device)), dim=2),
            torch.cat((aa, ba[..., -b_ticks:].to(aa.device)), dim=-1))
    starts = (av.shape[2] - video_latent_t(ac), audio_tick(af - ac))
    stops = (av.shape[2] + video_latent_t(bc) - 2, audio_tick(total) - ba.shape[-1] + audio_tick(bc))
    windows, masks = [], []
    tail_frames, tail_rows = bridge_edit(a_tail, ac, tail=True)
    b_spans = [FRAME_PER_TOKEN[i % 5] for i in range(2, video_latent_t(bc))]
    head_frames, head_rows = connector_edit(max(0, b_head - 5), b_spans, head=True)
    for dimension, source, start, stop, a_end, tail, head in zip(
            (2, -1), full, starts, stops, (av.shape[2], aa.shape[-1]),
            (tail_rows, aa.shape[-1] - audio_tick(af - tail_frames)), (head_rows, audio_tick(head_frames))):
        stream = source.movedim(dimension, -1)[..., start:stop].clone()
        mask = torch.zeros_like(stream)
        split = a_end - start
        a_spans = [FRAME_PER_TOKEN[i % 5] for i in range(split)] if dimension == 2 else [1] * split
        spans = b_spans if dimension == 2 else [1] * (stream.shape[-1] - split)
        mask_edge(mask[..., :split], a_spans, min(tail, split), head=False, profile=profile)
        mask_edge(mask[..., split:], spans, min(head, len(spans)), head=True, profile=profile)
        windows.append(stream.movedim(-1, dimension).contiguous())
        masks.append(mask.movedim(-1, dimension).contiguous())
    target = {"samples": comfy.nested_tensor.NestedTensor(windows), "noise_mask": comfy.nested_tensor.NestedTensor(masks)}
    return target, (full, starts, stops)


def assemble_pair(sampled, target, plan):
    full, starts, stops = plan
    result = []
    for dim, source, start, stop, value, original, mask in zip(
            (2, -1), full, starts, stops, av_streams(sampled), av_streams(target), target["noise_mask"].tensors):
        locked = mask == 0
        if not torch.allclose(value[locked], original.to(value)[locked], rtol=1e-5, atol=1e-5):
            raise RuntimeError("Sampling changed protected H3 chain context.")
        output = source.to(value).clone().movedim(dim, -1)
        output[..., start:stop] = value.movedim(dim, -1)
        result.append(output.movedim(-1, dim).contiguous())
    latent = {"samples": comfy.nested_tensor.NestedTensor(result)}
    clip_geometry(latent)
    return latent


class H3FLFSeamChainSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        edits = copy.deepcopy(H3PrepareAVSeamRefinement.define_schema().inputs[5:])
        for field in edits:
            if field.id.startswith(("editable_", "context_")):
                field.default = 90
        return io.Schema(node_id="H3ExperimentsFLFSeamChainSampler", display_name="H3 FLF Seam Chain Sampler (Beta)", category=CATEGORY,
            description="Refine alternating clips in an adjacent FLF batch. Each next join carries the complete previously refined prefix.",
            inputs=[H3ClipBatch.Input("clip_batch")] + sampler_inputs() + [io.Conditioning.Input("positive"),
                io.Vae.Input("video_vae"), io.Vae.Input("audio_vae")] + edits,
            outputs=[io.Latent.Output(display_name="full AV sequence"), io.String.Output(display_name="chain report")])

    @classmethod
    def execute(cls, clip_batch, model, noise, sampler, sigmas, positive, video_vae, audio_vae,
                editable_a_tail, editable_c_head, editable_c_tail, editable_b_head, edit_profile,
                context_a_frames=90, context_b_frames=90):
        check_batch(clip_batch, "adjacent", video_vae, audio_vae)
        clips = clip_batch["clips"]
        current = clips[0]["latent"]
        report = []
        for index in range(1, len(clips), 2):
            logging.info("H3 seam chain: refining transition %s/%s", index + 1, len(clips))
            if index + 1 < len(clips):
                target, plan, _, edits = prepare_seams(current, clips[index]["latent"], clips[index + 1]["latent"],
                    editable_a_tail, editable_c_head, editable_c_tail, editable_b_head, edit_profile, context_a_frames, context_b_frames)
                sampled = sample_window(model, positive, noise, sampler, sigmas, target, len(report))
                current = H3AssembleBridge.execute(sampled, plan).result[0]
                report.append(f"Refined clip {index + 1} between the accumulated prefix and clip {index + 2}; edits {edits}")
            else:
                target, plan = prepare_pair(current, clips[index]["latent"], editable_a_tail, editable_b_head,
                                            edit_profile, context_a_frames, context_b_frames)
                sampled = sample_window(model, positive, noise, sampler, sigmas, target, len(report))
                current = assemble_pair(sampled, target, plan)
                report.append(f"Refined final adjacent seam to clip {index + 1}; 5-frame endpoint overlap")
        report.append(f"Output: {clip_geometry(current)[0]} frames at {FPS} fps; seed increments once per refinement")
        return io.NodeOutput(current, "\n".join(report))


def updated_tail_clip(latent, previous, video_vae):
    video, _ = av_streams(latent)
    rows = video_latent_t(previous["geometry"][0])
    # Decode the updated final source span, not the ever-growing prefix.
    image = nodes.VAEDecode().decode(video_vae, {"samples": video[:, :, -rows:].clone()})[0][-1:].clone()
    last_guide = video_vae.encode(image[..., :3]).cpu().contiguous()
    endpoints = previous["endpoints"].clone()
    endpoints[1:] = image[..., :3].clamp(0, 1).mul(255).round().to(device="cpu", dtype=torch.uint8)
    return {**previous, "latent": latent, "geometry": clip_geometry(latent), "endpoints": endpoints,
            "guides": (previous["guides"][0], last_guide)}


class H3LatentBridgeChainSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        bridge_fields = copy.deepcopy(H3PrepareBridge.define_schema().inputs[5:])
        return io.Schema(node_id="H3ExperimentsLatentBridgeChainSampler", display_name="H3 Latent Bridge Chain Sampler (Beta)", category=CATEGORY,
            description="Bridge separately generated image-pair clips with the existing two-sided AV bridge method. No trim removes the new bridge frames.",
            inputs=[H3ClipBatch.Input("clip_batch")] + sampler_inputs() + [io.Clip.Input("clip"),
                io.Vae.Input("video_vae"), io.Vae.Input("audio_vae")] + bridge_fields + [
                io.Int.Input("endpoint_inset_frames", default=0, min=-9996, max=9996, step=17,
                             tooltip="Same signed still-guide offset as H3 FLF Motion Continuity. Used only with Bind frames on.")],
            outputs=[io.Latent.Output(display_name="full AV sequence"), io.String.Output(display_name="chain report")])

    @classmethod
    def execute(cls, clip_batch, model, noise, sampler, sigmas, clip, video_vae, audio_vae, motion_prompt, gap_frames,
                bind_frames, editable_tail, editable_head, edit_profile, context_a_frames=39, context_b_frames=39,
                endpoint_inset_frames=0):
        check_batch(clip_batch, "separate_pairs", video_vae, audio_vae)
        clips, indices = clip_batch["clips"], clip_batch["indices"]
        current = clips[0]
        report = []
        for index, following in enumerate(clips[1:], start=1):
            logging.info("H3 latent bridge chain: join %s/%s", index, len(clips) - 1)
            if indices[index] == indices[index - 1] + 1:
                target, plan = prepare_pair(current["latent"], following["latent"], editable_tail, editable_head,
                                            edit_profile, context_a_frames, context_b_frames or 39)
                positive = clip.encode_from_tokens_scheduled(clip.tokenize(motion_prompt))
                sampled = sample_window(model, positive, noise, sampler, sigmas, target, index - 1)
                full = assemble_pair(sampled, target, plan)
                report.append(f"Join {index}: final shared-image seam; 5-frame endpoint overlap")
            else:
                positive, target, plan, details = H3PrepareBridge.execute(current, following, clip, video_vae, audio_vae,
                    motion_prompt, gap_frames, bind_frames, editable_tail, editable_head, edit_profile,
                    context_a_frames, context_b_frames).result
                if bind_frames and endpoint_inset_frames:
                    positive = H3FLFMotionContinuity.execute(positive, endpoint_inset_frames).result[0]
                sampled = sample_window(model, positive, noise, sampler, sigmas, target, index - 1)
                full = H3AssembleBridge.execute(sampled, plan).result[0]
                report.append(f"Join {index}: {details}")
            if index < len(clips) - 1:
                current = updated_tail_clip(full, following, video_vae)
            else:
                current = {"latent": full}
        report.append(f"Output: {clip_geometry(current['latent'])[0]} frames at {FPS} fps; seed increments once per join")
        return io.NodeOutput(current["latent"], "\n".join(report))
