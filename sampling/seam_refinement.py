from itertools import accumulate
import math

import torch

import comfy.nested_tensor
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t

from ..latents.bridge_clip import CATEGORY, H3Clip, clip_geometry, vae_identity
from .bridge import H3Bridge, MAX_CONTEXT, MIN_CONTEXT, bridge_context, endpoint, prepare_window
from .continuation import audio_tick, av_streams


class H3BridgeEndpointFrames(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsBridgeEndpointFrames",
            display_name="H3 Bridge Endpoint Frames (Beta)",
            category=CATEGORY,
            description="Extract A's last image and B's first image for native first/last-frame generation.",
            inputs=[H3Clip.Input("clip_a"), H3Clip.Input("clip_b")],
            outputs=[io.Image.Output(display_name="first_frame"), io.Image.Output(display_name="last_frame"),
                     io.Int.Output(display_name="width"), io.Int.Output(display_name="height")],
        )

    @classmethod
    def execute(cls, clip_a, clip_b):
        _, width, height = clip_geometry(clip_a["latent"])
        if clip_geometry(clip_b["latent"])[1:] != (width, height):
            raise ValueError("Use the same H3 canvas for A and B.")
        first, _ = endpoint(clip_a, 1, None, False)
        last, _ = endpoint(clip_b, 0, None, False)
        return io.NodeOutput(first, last, width, height)


def connector_edit(requested, spans, *, head):
    boundaries = accumulate(spans if head else reversed(spans), initial=0)
    rows, frames = min(enumerate(boundaries), key=lambda item: abs(item[1] - requested))
    return frames, rows


def mask_edge(mask, spans, rows, *, head, profile):
    if not rows:
        return
    selected = spans[:rows] if head else spans[-rows:]
    total, cursor = sum(selected), 0
    for offset, span in enumerate(selected):
        progress = (cursor + span / 2) / total
        weight = 1. if profile == "flat" else math.ceil((1 - progress if head else progress) * 4) / 4
        index = offset if head else len(spans) - rows + offset
        mask[..., index].clamp_min_(weight)
        cursor += span


def prepare_seams(a, connector, b, editable_a_tail, editable_c_head, editable_c_tail, editable_b_head,
                  edit_profile, context_a_frames, context_b_frames):
    c_frames, width, height = clip_geometry(connector)
    if clip_geometry(a)[1:] != (width, height) or clip_geometry(b)[1:] != (width, height):
        raise ValueError("Use the same H3 canvas for A, C and B.")
    if c_frames < 22:
        raise ValueError("Generate at least 22 connector frames to retain an interior after the two 5-frame endpoint overlaps.")
    if edit_profile not in ("flat", "ramp"):
        raise ValueError("Choose ramp or flat for seam refinement.")
    b_context = bridge_context(context_b_frames, clip_geometry(b)[0])
    target, plan, gap, a_tail, b_head = prepare_window(
        a, b, c_frames - 10, editable_a_tail, editable_b_head, edit_profile, context_a_frames, b_context)
    video, audio = av_streams(target)
    c_video, c_audio = av_streams(connector)
    video = video.to(dtype=torch.promote_types(video.dtype, c_video.dtype))
    audio = audio.to(dtype=torch.promote_types(audio.dtype, c_audio.dtype))
    target["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    vm, am = target["noise_mask"].tensors
    av, bv = video_latent_t(plan.a_context), video_latent_t(plan.b_context)
    aa, ba = audio_tick(plan.a_context), audio_tick(plan.b_context)
    # Removing two latent rows (5 frames) at each end preserves C's 1,4,4,4,4 phase.
    video[:, :, av:-bv] = c_video[:, :, 2:-2].to(video)
    audio_count = audio.shape[-1] - aa - ba
    audio[..., aa:-ba] = c_audio[..., audio_tick(5):audio_tick(5) + audio_count].to(audio)
    cvm, cam = vm[:, :, av:-bv].movedim(2, -1), am[..., aa:-ba]
    cvm.zero_()
    cam.zero_()
    spans = [FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)] for row in range(2, c_video.shape[2] - 2)]
    c_head, head_rows = connector_edit(editable_c_head, spans, head=True)
    c_tail, tail_rows = connector_edit(editable_c_tail, spans, head=False)
    for frames, rows, head in ((c_head, head_rows, True), (c_tail, tail_rows, False)):
        mask_edge(cvm, spans, rows, head=head, profile=edit_profile)
        ticks = min(audio_count, audio_tick(frames))
        mask_edge(cam, [1] * audio_count, ticks, head=head, profile=edit_profile)
    return target, plan, gap, (a_tail, c_head, c_tail, b_head)


class H3PrepareAVSeamRefinement(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsPrepareAVSeamRefinement",
            display_name="H3 Prepare AV Seam Refinement (Beta)",
            category=CATEGORY,
            description="Initialize A-C-B refinement from three existing AV clips. Only masked seam regions can change; there is no empty gap.",
            inputs=[
                H3Clip.Input("clip_a"), H3Clip.Input("connector_c"), H3Clip.Input("clip_b"),
                io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                io.Int.Input("editable_a_tail", display_name="editable A tail", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Frames at the end of A to refine. Snaps to H3 latent boundaries within A context."),
                io.Int.Input("editable_c_head", display_name="editable C head", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Frames at the start of C's retained interior to refine. Snaps to its H3 latent boundaries."),
                io.Int.Input("editable_c_tail", display_name="editable C tail", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Frames at the end of C's retained interior to refine. Overlapping C edits use the stronger mask."),
                io.Int.Input("editable_b_head", display_name="editable B head", default=17, min=0, max=MAX_CONTEXT,
                             tooltip="Frames at the start of B to refine. Snaps to H3 latent boundaries within B context."),
                io.Combo.Input("edit_profile", options=["ramp", "flat"]),
                io.Int.Input("context_a_frames", display_name="Context aware A frames", default=MIN_CONTEXT, min=MIN_CONTEXT, max=MAX_CONTEXT,
                             step=MAX_CONTEXT - MIN_CONTEXT, tooltip="A's visible motion context: 39 or 90 frames."),
                io.Int.Input("context_b_frames", display_name="Context aware B frames", default=MIN_CONTEXT, min=MIN_CONTEXT, max=MAX_CONTEXT,
                             step=MAX_CONTEXT - MIN_CONTEXT, tooltip="B's visible motion context: 39 or 90 frames."),
            ],
            outputs=[io.Latent.Output(display_name="refinement window"), H3Bridge.Output(display_name="join plan"),
                     io.String.Output(display_name="duration report")],
        )

    @classmethod
    def execute(cls, clip_a, connector_c, clip_b, video_vae, audio_vae,
                editable_a_tail, editable_c_head, editable_c_tail, editable_b_head, edit_profile,
                context_a_frames=MIN_CONTEXT, context_b_frames=MIN_CONTEXT):
        identity = [vae_identity(video_vae, MiniMaxH3VideoVAE), vae_identity(audio_vae, MiniMaxH3AudioVAE)]
        for source in (clip_a, connector_c, clip_b):
            if "vaes" in source and source["vaes"] != identity:
                raise ValueError(f"Use the original video/audio VAE checkpoints recorded for {source['name']}.")
        target, plan, gap, edits = prepare_seams(
            clip_a["latent"], connector_c["latent"], clip_b["latent"], editable_a_tail, editable_c_head,
            editable_c_tail, editable_b_head, edit_profile, context_a_frames, context_b_frames)
        report = (f"C: {connector_c['name']} ({connector_c['geometry'][0]} frames)\n"
                  f"Endpoint overlaps: 5 frames at each end of C; retained connector: {gap} frames\n"
                  f"Editable A tail / C head / C tail / B head: {' / '.join(map(str, edits))} frames · {edit_profile}\n"
                  f"A / B context: {plan.a_context} / {plan.b_context} frames · Sampling window: {plan.window_frames} frames\n"
                  f"Output: {plan.total_frames} frames ({plan.total_frames / FPS:.3f} s)\n"
                  "All samples start from A, C or B. Set refinement denoise on BasicScheduler; zero edits preserve the assembled latents.")
        return io.NodeOutput(target, plan, report)
