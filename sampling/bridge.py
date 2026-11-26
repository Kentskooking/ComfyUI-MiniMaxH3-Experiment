from dataclasses import dataclass
from itertools import accumulate

import torch

import comfy.nested_tensor
import node_helpers
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t

from ..latents.bridge_clip import CATEGORY, H3Clip, clip_geometry, vae_identity
from .continuation import audio_tick, av_streams, carry_prefix, carry_suffix


MIN_CONTEXT = 39
MAX_CONTEXT = 90
MIN_GAP = 12
H3Bridge = io.Custom("H3_EXPERIMENTS_BRIDGE")


@dataclass(frozen=True)
class BridgePlan:
    a: dict
    b: dict
    window_frames: int
    window_audio_ticks: int
    total_frames: int
    a_context: int
    b_context: int
    b_window: int
    tail_edit: tuple[int, int]
    head_edit: tuple[int, int]


def bridge_context(requested, source_frames, *, allow_zero=False):
    choices = (0, MIN_CONTEXT, MAX_CONTEXT) if allow_zero else (MIN_CONTEXT, MAX_CONTEXT)
    return min((value for value in choices if value <= source_frames),
               key=lambda value: abs(value - requested))


def bridge_edit(requested, context, *, tail):
    spans = [FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)] for row in range(video_latent_t(context))]
    boundaries = accumulate(reversed(spans) if tail else spans, initial=0)
    rows, edit = min(enumerate(boundaries), key=lambda boundary: abs(boundary[1] - requested))
    return edit, rows


def prepare_window(a, b, gap_frames, editable_tail, editable_head, edit_profile,
                   context_a_frames=MIN_CONTEXT, context_b_frames=MIN_CONTEXT):
    a_video, a_audio = av_streams(a)
    b_video, b_audio = av_streams(b)
    a_frames, width, height = clip_geometry(a)
    b_frames, b_width, b_height = clip_geometry(b)
    if (width, height) != (b_width, b_height):
        raise ValueError("Use the same H3 canvas for both bridge clips.")
    if min(a_frames, b_frames) < MIN_CONTEXT:
        raise ValueError(f"Each bridge clip must have at least {MIN_CONTEXT} frames of H3 context.")

    a_context = bridge_context(context_a_frames, a_frames)
    b_context = bridge_context(context_b_frames, b_frames, allow_zero=True)
    # Keep a native-sized suffix for sampling and discard it beyond the edited head.
    b_window = b_context or bridge_context(MAX_CONTEXT if editable_head > MIN_CONTEXT else MIN_CONTEXT, b_frames)
    tail_frames, tail_rows = bridge_edit(editable_tail, a_context, tail=True)
    head_frames, head_rows = bridge_edit(editable_head, b_window, tail=False)
    gap = MIN_GAP + 17 * max(0, (gap_frames - MIN_GAP + 8) // 17)
    window = a_context + gap + b_window
    total = a_frames + gap + b_frames
    start = a_frames - a_context
    # Keep B's original audio ticks intact. The rounding correction, at most one
    # tick, changes the length of the new middle audio rather than any source samples.
    b_start_tick = audio_tick(total) - audio_tick(b_frames)
    window_ticks = b_start_tick + audio_tick(b_window) - audio_tick(start)
    target_template = {"samples": comfy.nested_tensor.NestedTensor((
        a_video.new_empty((1, 24, video_latent_t(window), *a_video.shape[3:]),
                          dtype=torch.promote_types(a_video.dtype, b_video.dtype)),
        a_audio.to(dtype=torch.promote_types(a_audio.dtype, b_audio.dtype)),
    ))}
    target = carry_prefix(target_template, a, start, window, a_context, tail_frames, 1., edit_profile,
                          audio_window_ticks=window_ticks)
    if b_context:
        carry_suffix(target, b, b_context, head_frames, 1., edit_profile, audio_origin_frame=0)

    plan = BridgePlan(a, b, window, window_ticks, total, a_context, b_context, b_window,
                      (tail_rows, audio_tick(a_frames) - audio_tick(a_frames - tail_frames)),
                      (head_rows, audio_tick(head_frames)))
    return target, plan, gap, tail_frames, head_frames


def endpoint(clip, index, vae, bind):
    if "guides" in clip:
        return clip["endpoints"][index:index + 1].float().div_(255), clip["guides"][index] if bind else None
    images = clip["video"].get_components().images
    image = (images[:1] if index == 0 else images[-1:])[..., :3].clone()
    return image, vae.encode(image) if bind else None


class H3PrepareBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsPrepareBridge",
            display_name="H3 Prepare AV Bridge (Beta)",
            category=CATEGORY,
            description="Build one native H3 sampling window with AV context on each side. Set B context to zero to use only its endpoint image.",
            inputs=[
                H3Clip.Input("clip_a"),
                H3Clip.Input("clip_b"),
                io.Clip.Input("clip"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.String.Input("motion_prompt", multiline=True),
                io.Int.Input("gap_frames", display_name="added frames", default=29, min=MIN_GAP, max=2147483531, step=17,
                             tooltip="New frames between A and B. H3 allows 12, 29, 46, 63, … frames in addition to the carried context."),
                io.Boolean.Input("bind_frames", default=False, display_name="Bind frames",
                                 tooltip="Add timed H3 still guides at A's last frame and B's first frame. The prompt encoder uses both images in either mode."),
                io.Int.Input("editable_tail", display_name="editable A tail", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Snaps to H3 tail boundaries within the selected A context. Zero locks the whole A context."),
                io.Int.Input("editable_head", display_name="editable B head", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Snaps to H3 head boundaries. With B context off, this many opening frames are regenerated from noise; ramp does not preserve B's original head."),
                io.Combo.Input("edit_profile", options=["ramp", "flat"]),
                io.Int.Input("context_a_frames", display_name="Context aware A frames", default=MIN_CONTEXT,
                             min=MIN_CONTEXT, max=MAX_CONTEXT, step=MAX_CONTEXT - MIN_CONTEXT, optional=True,
                             tooltip="How many frames from A's tail H3 can see. Snaps to 39 or 90, depending on source length."),
                io.Int.Input("context_b_frames", display_name="Context aware B frames", default=MIN_CONTEXT,
                             min=0, max=MAX_CONTEXT, step=1, optional=True,
                             tooltip="Snaps to 0, 39 or 90. Zero hides all B video/audio motion context while keeping its first-image conditioning. Enable Bind frames to keep its timed still guide."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="bridge window"),
                     H3Bridge.Output(display_name="join plan"), io.String.Output(display_name="duration report")],
        )

    @classmethod
    def execute(cls, clip_a, clip_b, clip, video_vae, audio_vae, motion_prompt, gap_frames,
                bind_frames, editable_tail, editable_head, edit_profile,
                context_a_frames=MIN_CONTEXT, context_b_frames=MIN_CONTEXT):
        identity = [vae_identity(video_vae, MiniMaxH3VideoVAE), vae_identity(audio_vae, MiniMaxH3AudioVAE)]
        for source in (clip_a, clip_b):
            if "vaes" in source and source["vaes"] != identity:
                raise ValueError(f"Use the original video/audio VAE checkpoints recorded for {source['name']}.")
        if edit_profile not in ("ramp", "flat"):
            raise ValueError("Choose ramp or flat for the H3 bridge edit profile.")
        target, plan, gap, tail, head = prepare_window(clip_a["latent"], clip_b["latent"], gap_frames,
                                                       editable_tail, editable_head, edit_profile,
                                                       context_a_frames, context_b_frames)
        a_image, a_guide = endpoint(clip_a, 1, video_vae, bind_frames)
        b_image, b_guide = endpoint(clip_b, 0, video_vae, bind_frames)
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(motion_prompt, images=[a_image, b_image]))
        if bind_frames:
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": [
                {"resolved_frame_index": plan.a_context - 1, "latent": a_guide},
                {"resolved_frame_index": plan.a_context + gap, "latent": b_guide},
            ]})
        a_frames = clip_a["geometry"][0]
        b_frames = clip_b["geometry"][0]
        b_report = (f"Editable B head: {head} of {plan.b_context} frames" if plan.b_context else
                    f"B context: 0 frames · Editable B head: {head} frames regenerated from noise")
        report = (f"A: {clip_a['name']} ({a_frames} frames)\nB: {clip_b['name']} ({b_frames} frames)\n"
                  f"Added: {gap} frames ({gap / FPS:.3f} s) · Sampling window: {plan.window_frames} frames\n"
                  f"Editable A tail: {tail} of {plan.a_context} frames · {b_report} · {edit_profile}\n"
                  f"Output: {plan.total_frames} frames ({plan.total_frames / FPS:.3f} s) · "
                  f"Frame binding {'on' if bind_frames else 'off'}")
        return io.NodeOutput(positive, target, plan, report)


def join_stream(a, sampled, b, a_context, b_context, tail, head, dimension, modality, *, protect_b=True):
    a = a.movedim(dimension, -1)
    s = sampled.movedim(dimension, -1)
    b = b.movedim(dimension, -1)
    fixed_a = a_context - tail
    fixed_b_end = s.shape[-1] - b_context + head
    if not (torch.allclose(s[..., :fixed_a], a[..., -a_context:][..., :fixed_a].to(s),
                           rtol=1e-5, atol=1e-5)
            and (not protect_b or torch.allclose(s[..., fixed_b_end:], b[..., head:b_context].to(s), rtol=1e-5, atol=1e-5))):
        raise RuntimeError(f"Sampling changed the protected H3 {modality} context. Use the prepared window and its denoise mask.")
    return torch.cat((a[..., :a.shape[-1] - tail].to(s.device),
                      s[..., fixed_a:fixed_b_end],
                      b[..., head:].to(s.device)), dim=-1).movedim(-1, dimension).contiguous()


class H3AssembleBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsAssembleBridge",
            display_name="H3 Assemble AV Bridge (Beta)",
            category=CATEGORY,
            description="Replace the edited overlap and join the entire A, bridge and B latents for one video/audio decode.",
            inputs=[io.Latent.Input("sampled_window"), H3Bridge.Input("join_plan")],
            outputs=[io.Latent.Output(display_name="full AV sequence")],
        )

    @classmethod
    def execute(cls, sampled_window, join_plan):
        plan = join_plan
        a_video, a_audio = av_streams(plan.a)
        b_video, b_audio = av_streams(plan.b)
        video, audio = av_streams(sampled_window)
        if video.shape != (1, 24, video_latent_t(plan.window_frames), *a_video.shape[3:]) or audio.shape[-1] != plan.window_audio_ticks:
            raise ValueError("The sampled H3 bridge does not match the prepared window.")
        latent = {"samples": comfy.nested_tensor.NestedTensor((
            join_stream(a_video, video, b_video, video_latent_t(plan.a_context), video_latent_t(plan.b_window),
                        plan.tail_edit[0], plan.head_edit[0], 2, "video", protect_b=bool(plan.b_context)),
            join_stream(a_audio, audio, b_audio, audio_tick(plan.a_context), audio_tick(plan.b_window),
                        plan.tail_edit[1], plan.head_edit[1], -1, "audio", protect_b=bool(plan.b_context)),
        ))}
        if clip_geometry(latent)[0] != plan.total_frames:
            raise RuntimeError("The assembled H3 sequence does not match its planned length.")
        return io.NodeOutput(latent)
