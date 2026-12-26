import json
import unittest

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.conditioning import video_flow as vf
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import video_flow_sampler as vfs
from h3_guider_test.timeline.loop_output import H3LoopOutputTrim


class _FakeVideoVAE:
    """Deterministic lightweight MiniMax H3 video VAE mock matching [1, 24, T, H/32, W/32]."""

    def encode(self, frames):
        n = int(frames.shape[0])
        h = max(1, int(frames.shape[1]) // 32)
        w = max(1, int(frames.shape[2]) // 32)
        t = 1 if n == 1 else video_latent_t(n)
        # Stamp mean pixel signal per slot so every clip & frame is uniquely identifiable.
        out = torch.zeros((1, 24, t, h, w), dtype=torch.float32)
        for slot in range(t):
            src_idx = min(n - 1, slot * 4)
            out[:, :, slot] = float(frames[src_idx].mean().item()) + 0.01 * slot
        return out


class _FakeAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        # waveform is [B, samples, 2]
        ticks = max(1, int(waveform.shape[1]) // 800)
        mean_val = float(waveform.abs().mean().item())
        return torch.full((1, 32, 2, ticks), 0.1 + mean_val, dtype=torch.float32)


class _FakeCLIP:
    def __init__(self, cond_emb):
        self.cond_emb = cond_emb
        self.calls = []

    def tokenize(self, text, images=None):
        frames = [float(img.mean().item()) for img in (images or [])]
        self.calls.append((text, frames))
        return {"text": text, "frames": frames}

    def encode_from_tokens_scheduled(self, tokens):
        return [[self.cond_emb.clone(), {"pooled_output": torch.zeros((1, 4)), "text_preview": tokens["text"]}]]


def _make_video(frames, base_value, h=128, w=192):
    """Create [F, H, W, 3] tensor where frame i has constant intensity base_value + i * 0.001."""
    vals = torch.tensor([base_value + i * 0.001 for i in range(frames)], dtype=torch.float32)
    return vals.view(frames, 1, 1, 1).expand(frames, h, w, 3).clamp(0.0, 1.0).contiguous()


class VideoFlowTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.patcher = ModelPatcher(self.base, torch.device(harness.DEVICE), torch.device("cpu"))
        self.sigmas = torch.tensor([1.0, 0.5, 0.0])
        self.noise = Noise_RandomNoise(42)
        self.cond_emb = self.fixture.conditions[0][0]
        self.schedule = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsVideoFlowSchedule"]
        self.sampler = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsVideoFlowSampler"]()
        self.trim = H3LoopOutputTrim

    def _run_schedule(self, clips, prompts=None, audios=None, **kwargs):
        clip = _FakeCLIP(self.cond_emb)
        vae = _FakeVideoVAE()
        audio_vae = kwargs.pop("audio_vae", _FakeAudioVAE())
        count = len(clips)
        prompts = prompts or [f"bridge {i}->{i + 1}" for i in range(1, count)]
        ic = {
            "image_count": str(count),
            "images": {f"image_{i + 1}": img for i, img in enumerate(clips)},
            "reanchor_junction": kwargs.pop("reanchor_junction", False),
            **{f"prompt_{i + 1}": prompts[i] for i in range(count - 1)},
        }
        if audios:
            for i, aud in enumerate(audios):
                if aud is not None:
                    ic[f"audio_{i + 1}"] = aud
        out = self.schedule.execute(
            clip=clip,
            vae=vae,
            width=192,
            height=128,
            length=kwargs.pop("length", 73),
            image_count=ic,
            audio_vae=audio_vae,
            **kwargs,
        )
        pos, tmpl, cycles = out.result
        return clip, pos, tmpl, cycles

    def _guider(self, pos):
        g = Guider_Basic(self.patcher)
        g.set_conds(pos)
        return g

    def test_registration_and_schema_validation(self):
        self.assertIn("H3ExperimentsVideoFlowSchedule", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsVideoFlowSampler", harness.pack.NODE_CLASS_MAPPINGS)
        schema = self.schedule.define_schema()
        schema.finalize()
        schema.validate()
        self.assertEqual(vf.floor_h3_frames(58), 56)
        self.assertEqual(vf.floor_h3_frames(59), 56)
        self.assertEqual(vf.floor_h3_frames(53), 39)
        self.assertEqual(vf.floor_h3_frames(5), 5)

    def test_three_clip_video_chain_with_custom_lengths_and_locked_boundaries(self):
        c1 = _make_video(58, 0.10)  # floors to 56f (last frame index 55 -> 0.155)
        c2 = _make_video(59, 0.40)  # floors to 56f (first 0.400, last 0.455)
        c3 = _make_video(53, 0.70)  # floors to 39f (first 0.700)
        custom = json.dumps({"1": 73, "2": 124})
        clip, pos, tmpl, cycles = self._run_schedule(
            [c1, c2, c3],
            prompts=["Crane up to bag", "Hands lift bag"],
            trigger_word="AnimateDiff,",
            shared_audio_prompt="Gentle water flow",
            custom_lengths=True,
            custom_lengths_json=custom,
        )
        self.assertEqual(cycles, 2)
        self.assertEqual(len(clip.calls), 2)
        self.assertEqual(clip.calls[0][0], "AnimateDiff, Crane up to bag\n\nGentle water flow")
        self.assertAlmostEqual(clip.calls[0][1][0], 0.155, places=2)
        self.assertAlmostEqual(clip.calls[0][1][1], 0.400, places=2)
        self.assertAlmostEqual(clip.calls[1][1][0], 0.455, places=2)
        self.assertAlmostEqual(clip.calls[1][1][1], 0.700, places=2)

        output, state, report = self.sampler.sample(
            self.noise,
            self._guider(pos),
            self.sigmas,
            tmpl,
            cycles=cycles,
            context_frames=22,
            locked_frames=5,
        )
        # Bridge 1: 56 + (73 - 44) + 56 = 141f; Bridge 2: 141 + (124 - 44) + 39 = 260f.
        video, audio = c.av_streams(output)
        self.assertEqual(c.frame_count(video), 260)
        self.assertEqual(audio.shape[-1], c.audio_tick(260))
        self.assertEqual(state["frames"], 260)
        self.assertFalse(state["loop_closed"])
        self.assertIn("Bridge 1", report)
        self.assertIn("Bridge 2", report)

        # Untouched Clip 1 head and Clip 3 tail match their encoded real-clip latents identically.
        flow_meta = pos[0][1][vf.VIDEO_FLOW_KEY]
        c1_v, _ = c.av_streams(flow_meta["clips"][0]["latent"])
        c3_v, _ = c.av_streams(flow_meta["clips"][2]["latent"])
        torch.testing.assert_close(video[:, :, :10], c1_v[:, :, :10], rtol=0, atol=1e-5)
        torch.testing.assert_close(video[:, :, -5:], c3_v[:, :, -5:], rtol=0, atol=1e-5)

    def test_video_chain_loop_all_and_loop_output_trim(self):
        c1 = _make_video(56, 0.15)
        c2 = _make_video(39, 0.55)
        clip, pos, tmpl, cycles = self._run_schedule(
            [c1, c2],
            prompts=["Forward bridge"],
            loop_all=True,
            loop_prompt="Closing loop bridge",
            length=73,
        )
        self.assertEqual(cycles, 2)
        self.assertEqual(len(clip.calls), 2)
        # Loop prompt receives (Clip 2 last=f38, Clip 1 first=f0).
        self.assertAlmostEqual(clip.calls[1][1][0], 0.55 + 38 * 0.001, places=2)
        self.assertAlmostEqual(clip.calls[1][1][1], 0.15, places=2)

        output, state, _ = self.sampler.sample(
            self.noise,
            self._guider(pos),
            self.sigmas,
            tmpl,
            cycles=cycles,
            context_frames=22,
            locked_frames=5,
        )
        # Bridge 1: 56 + 29 + 39 = 124f; Closing bridge: (124 - 22) + 73 = 175f.
        video, audio = c.av_streams(output)
        self.assertEqual(c.frame_count(video), 175)
        self.assertEqual(audio.shape[-1], c.audio_tick(175))
        self.assertTrue(state["loop_closed"])
        self.assertEqual(state["loop_trim_frames"], 22)

        # Verify H3LoopOutputTrim trims the exact 22f duplicated opening context.
        decoded_imgs = torch.zeros((175, 16, 16, 3))
        decoded_aud = {"waveform": torch.zeros((1, 2, round(c.audio_tick(175) * 32000 / 40))), "sample_rate": 32000}
        trimmed_imgs, trimmed_aud, out_frames = self.trim.execute(decoded_imgs, state, decoded_aud).result
        self.assertEqual(out_frames, 153)
        self.assertEqual(trimmed_imgs.shape[0], 153)
        self.assertEqual(trimmed_aud["waveform"].shape[-1], round((c.audio_tick(175) - c.audio_tick(22)) * 32000 / 40))

    def test_asymmetric_short_clip_and_mixed_video_image_chains(self):
        # Asymmetric real video clips: 5f -> 56f (ctx_a=5, ctx_b=22).
        short_vid = _make_video(5, 0.2)
        long_vid = _make_video(56, 0.6)
        _, pos_a, tmpl_a, cyc_a = self._run_schedule([short_vid, long_vid], length=73)
        out_a, state_a, _ = self.sampler.sample(self.noise, self._guider(pos_a), self.sigmas, tmpl_a, cycles=cyc_a, context_frames=22, locked_frames=5)
        va, aa = c.av_streams(out_a)
        # window=73, ctx_a=5, ctx_b=22 -> gap=46 -> total = 5 + 46 + 56 = 107f.
        self.assertEqual(c.frame_count(va), 107)
        self.assertEqual(aa.shape[-1], c.audio_tick(107))
        self.assertEqual(state_a["frames"], 107)

        # Mixed: Still Image (1f) -> Real Video (39f) -> Still Image (1f)
        img1 = _make_video(1, 0.2)
        vid2 = _make_video(39, 0.5)
        img3 = _make_video(1, 0.8)
        _, pos_m, tmpl_m, cyc_m = self._run_schedule([img1, vid2, img3], length=73)
        out_m, state_m, report_m = self.sampler.sample(self.noise, self._guider(pos_m), self.sigmas, tmpl_m, cycles=cyc_m, context_frames=22, locked_frames=5)
        vm, am = c.av_streams(out_m)
        # Cycle 0 (img->vid): (73 - 22) + 39 = 90f; Cycle 1 (vid->img): (90 - 22) + 73 = 141f.
        self.assertEqual(c.frame_count(vm), 141)
        self.assertEqual(am.shape[-1], c.audio_tick(141))
        self.assertIn("img->vid", report_m)
        self.assertIn("chain->img", report_m)

        # Mixed: Real Video (39f) -> Still Image (1f) -> Real Video (39f)
        _, pos_v, tmpl_v, cyc_v = self._run_schedule([vid2, img1, vid2], length=73)
        out_v, _, _ = self.sampler.sample(self.noise, self._guider(pos_v), self.sigmas, tmpl_v, cycles=cyc_v, context_frames=22, locked_frames=5)
        vv, av = c.av_streams(out_v)
        # Cycle 0 (vid->img): (39 - 22) + 73 = 90f; Cycle 1 (chain->vid): 90 + (73 - 44) + 39 = 158f.
        self.assertEqual(c.frame_count(vv), 158)
        self.assertEqual(av.shape[-1], c.audio_tick(158))

    def test_video_flow_er_sde_solver(self):
        self.assertIn("er_sde", self.sampler.INPUT_TYPES()["required"]["solver"][0])
        c1 = _make_video(56, 0.25)
        c2 = _make_video(56, 0.75)
        _, pos, tmpl, cycles = self._run_schedule([c1, c2], length=73)
        sigmas = torch.tensor([1.0, 0.78, 0.55, 0.30, 0.12, 0.0])
        out, state, report = self.sampler.sample(
            self.noise,
            self._guider(pos),
            sigmas,
            tmpl,
            cycles=cycles,
            context_frames=22,
            locked_frames=5,
            solver="er_sde",
        )
        v, a = c.av_streams(out)
        self.assertEqual(state["frames"], 141)
        self.assertEqual(c.frame_count(v), 141)
        self.assertEqual(a.shape[-1], c.audio_tick(141))
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
        self.assertIn("lock err A(v=0, a=0) B(v=0, a=0)", report)

    def test_extend_final_clip_single_image_i2v_custom_lengths_and_loop_combo(self):
        # Optional inputs keep backward-compatible ordering: new extend_opening inputs append after extend_prompt.
        optional_keys = list(self.schedule.GET_NODE_INFO_V1()["input"]["optional"].keys())
        self.assertEqual(
            optional_keys[-5:],
            ["missing_audio", "extend_final_clip", "extend_prompt", "extend_opening_clip", "extend_opening_prompt"],
        )

        c1 = _make_video(56, 0.20)
        c2 = _make_video(56, 0.60)
        clip, pos, tmpl, cycles = self._run_schedule(
            [c1, c2],
            prompts=["bridge 1 to 2"],
            length=73,
            trigger_word="Anim2D, ",
            shared_audio_prompt="ambient room tone",
            extend_final_clip=True,
            extend_prompt="camera slowly pulls back",
            custom_lengths=True,
            custom_lengths_json='{"1": 73, "extend": 124}',
        )
        self.assertEqual(cycles, 2)
        self.assertEqual(len(clip.calls), 2)
        # Bridge gets 2 reference frames (c1 last, c2 first); extend gets 1 reference frame (c2 last).
        self.assertEqual(len(clip.calls[0][1]), 2)
        self.assertEqual(len(clip.calls[1][1]), 1)
        self.assertAlmostEqual(clip.calls[1][1][0], 0.60 + 55 * 0.001, places=2)
        self.assertEqual(clip.calls[0][0], "Anim2D, bridge 1 to 2\n\nambient room tone")
        self.assertEqual(clip.calls[1][0], "Anim2D, camera slowly pulls back\n\nambient room tone")

        out, state, report = self.sampler.sample(
            self.noise,
            self._guider(pos),
            self.sigmas,
            tmpl,
            cycles=cycles,
            context_frames=22,
            locked_frames=5,
            solver="er_sde",
        )
        v, a = c.av_streams(out)
        # Bridge 1: 56 + (73 - 44) + 56 = 141f; Extend: (141 - 22) + 124 = 243f (+102f new).
        self.assertEqual(state["frames"], 243)
        self.assertEqual(c.frame_count(v), 243)
        self.assertEqual(a.shape[-1], c.audio_tick(243))
        self.assertFalse(state["loop_closed"])
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
        self.assertIn("Extend 2 (after clip 2): extend (+102f new, ctxA=22f), win=124f", report)
        self.assertIn("lock err A(v=0, a=0)", report)

        # extend_final_clip and loop_all are mutually exclusive because loop_all cannot see the extend's end frame.
        with self.assertRaisesRegex(ValueError, "Cannot enable both loop_all and extend_opening_clip / extend_final_clip"):
            self._run_schedule(
                [c1, c2],
                prompts=["bridge 1 to 2"],
                length=73,
                extend_final_clip=True,
                extend_prompt="keep drifting right",
                loop_all=True,
                loop_prompt="return to clip 1",
            )

        # Extend after a final still-image anchor (mixed vid -> img -> extend).
        img_end = _make_video(1, 0.85)
        _, pos_img, tmpl_img, cycles_img = self._run_schedule(
            [c1, img_end],
            prompts=["vid to still"],
            length=73,
            extend_final_clip=True,
            extend_prompt="continue past still",
            reanchor_junction=True,
        )
        self.assertEqual(cycles_img, 2)
        out_img, state_img, _ = self.sampler.sample(
            self.noise,
            self._guider(pos_img),
            self.sigmas,
            tmpl_img,
            cycles=cycles_img,
            context_frames=22,
            locked_frames=5,
        )
        vi, ai = c.av_streams(out_img)
        # Cycle 0 (vid->img): (56 - 22) + 73 = 107f; Cycle 1 (extend): (107 - 22) + 73 = 158f.
        self.assertEqual(state_img["frames"], 158)
        self.assertEqual(c.frame_count(vi), 158)
        self.assertEqual(ai.shape[-1], c.audio_tick(158))

    def test_zero_bridge_window_seam_refinement_and_context_scaling(self):
        c1 = _make_video(56, 0.25)
        c2 = _make_video(56, 0.75)

        # Global bridge window = 0 with context_frames = 22 and 39:
        # increasing context_frames widens the rewritten seam (39f -> 73f) without changing total output duration (107f).
        for ctx, expected_win in ((22, 39), (39, 73)):
            for audio_mode in ("match_video", "locked_context", "free_after_locked"):
                with self.subTest(ctx=ctx, audio_mode=audio_mode):
                    _, pos, tmpl, cycles = self._run_schedule([c1, c2], length=0)
                    out, state, report = self.sampler.sample(
                        self.noise,
                        self._guider(pos),
                        self.sigmas,
                        tmpl,
                        cycles=cycles,
                        context_frames=ctx,
                        locked_frames=5,
                        audio_ramp_mode=audio_mode,
                        solver="er_sde" if ctx == 39 and audio_mode == "match_video" else "euler",
                    )
                    v, a = c.av_streams(out)
                    self.assertEqual(state["frames"], 107)
                    self.assertEqual(c.frame_count(v), 107)
                    self.assertEqual(a.shape[-1], c.audio_tick(107))
                    self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
                    self.assertIn(f"win={expected_win}f", report)
                    self.assertIn("lock err A(v=0, a=0) B(v=0, a=0)", report)

        # Zero-gap bridge (0) combined with custom extend length (124f).
        _, pos_ext, tmpl_ext, cyc_ext = self._run_schedule(
            [c1, c2],
            length=0,
            extend_final_clip=True,
            extend_prompt="keep moving",
            custom_lengths=True,
            custom_lengths_json='{"1": 0, "extend": 124}',
        )
        out_ext, state_ext, rep_ext = self.sampler.sample(
            self.noise, self._guider(pos_ext), self.sigmas, tmpl_ext,
            cycles=cyc_ext, context_frames=22, locked_frames=5,
        )
        ve, ae = c.av_streams(out_ext)
        # Bridge 1 (zero-gap): 107f; Extend (124f, ctx=22f): 107 - 22 + 124 = 209f.
        self.assertEqual(state_ext["frames"], 209)
        self.assertEqual(c.frame_count(ve), 209)
        self.assertEqual(ae.shape[-1], c.audio_tick(209))
        self.assertIn("zero-gap", rep_ext)
        self.assertIn("Extend 2", rep_ext)

        # Zero-gap with loop_all = True + H3LoopOutputTrim.
        _, pos_lp, tmpl_lp, cyc_lp = self._run_schedule([c1, c2], length=0, loop_all=True, loop_prompt="loop seam")
        out_lp, state_lp, rep_lp = self.sampler.sample(
            self.noise, self._guider(pos_lp), self.sigmas, tmpl_lp,
            cycles=cyc_lp, context_frames=22, locked_frames=5,
        )
        vl, al = c.av_streams(out_lp)
        # Bridge 1: 107f; Closing zero-gap seam (39f): (107 - 22) + 39 = 124f; trim 22f -> 102f.
        self.assertEqual(state_lp["frames"], 124)
        self.assertEqual(c.frame_count(vl), 124)
        self.assertEqual(al.shape[-1], c.audio_tick(124))
        self.assertTrue(state_lp["loop_closed"])
        self.assertEqual(state_lp["loop_trim_frames"], 22)
        self.assertIn("loop seam (zero-gap", rep_lp)

        # Both sides at 5f context with length=0 raises a clear ValueError.
        _, pos_bad, tmpl_bad, cyc_bad = self._run_schedule([c1, c2], length=0)
        with self.assertRaisesRegex(ValueError, "at least 22 context frames"):
            self.sampler.sample(
                self.noise, self._guider(pos_bad), self.sigmas, tmpl_bad,
                cycles=cyc_bad, context_frames=5, locked_frames=5,
            )

    def test_extend_opening_clip_alone_both_extends_still_clip1_and_loop_guard(self):
        c1 = _make_video(56, 0.20)  # first frame 0.200, last frame 0.255
        c2 = _make_video(56, 0.60)  # first frame 0.600, last frame 0.655

        # 1. Opening extend alone on video clips.
        clip, pos, tmpl, cycles = self._run_schedule(
            [c1, c2],
            prompts=["bridge 1 to 2"],
            length=73,
            trigger_word="Anim2D, ",
            shared_audio_prompt="soft wind",
            extend_opening_clip=True,
            extend_opening_prompt="camera pans into scene",
        )
        self.assertEqual(cycles, 2)
        self.assertEqual(len(clip.calls), 2)
        # Cycle 0 (extend_open) gets 1 reference frame (Clip 1 first frame = 0.200).
        self.assertEqual(len(clip.calls[0][1]), 1)
        self.assertAlmostEqual(clip.calls[0][1][0], 0.20, places=2)
        self.assertEqual(clip.calls[0][0], "Anim2D, camera pans into scene\n\nsoft wind")
        # Cycle 1 (bridge 1->2) gets 2 reference frames (c1 last, c2 first).
        self.assertEqual(len(clip.calls[1][1]), 2)
        self.assertEqual(clip.calls[1][0], "Anim2D, bridge 1 to 2\n\nsoft wind")

        out, state, report = self.sampler.sample(
            self.noise,
            self._guider(pos),
            self.sigmas,
            tmpl,
            cycles=cycles,
            context_frames=22,
            locked_frames=5,
            solver="er_sde",
        )
        v, a = c.av_streams(out)
        # Cycle 0 (extend_open): (73 - 22) + 56 = 107f; Cycle 1 (bridge): 107 + (73 - 44) + 56 = 192f.
        self.assertEqual(state["frames"], 192)
        self.assertEqual(c.frame_count(v), 192)
        self.assertEqual(a.shape[-1], c.audio_tick(192))
        self.assertFalse(state["loop_closed"])
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
        self.assertIn("Extend 1 (before clip 1): extend open (+51f before clip 56f, ctxB=22f), win=73f", report)
        self.assertIn("lock err B(v=0, a=0)", report)
        self.assertIn("Bridge 2 (clip 1->2)", report)

        # 2. Both extend_opening_clip AND extend_final_clip enabled with custom lengths + zero-gap interior seam.
        clip_both, pos_both, tmpl_both, cyc_both = self._run_schedule(
            [c1, c2],
            prompts=["seam 1 to 2"],
            length=0,
            extend_opening_clip=True,
            extend_opening_prompt="fade in before clip 1",
            extend_final_clip=True,
            extend_prompt="drift away after clip 2",
            custom_lengths=True,
            custom_lengths_json='{"extend_open": 73, "1": 0, "extend": 124}',
        )
        self.assertEqual(cyc_both, 3)
        self.assertEqual([len(call[1]) for call in clip_both.calls], [1, 2, 1])
        self.assertAlmostEqual(clip_both.calls[0][1][0], 0.20, places=2)
        self.assertAlmostEqual(clip_both.calls[2][1][0], 0.655, places=2)

        out_both, state_both, rep_both = self.sampler.sample(
            self.noise,
            self._guider(pos_both),
            self.sigmas,
            tmpl_both,
            cycles=cyc_both,
            context_frames=22,
            locked_frames=5,
        )
        vb, ab = c.av_streams(out_both)
        # Cycle 0 (extend_open 73f): 51 + 56 = 107f;
        # Cycle 1 (zero-gap seam): 107 - 5 + 56 = 158f;
        # Cycle 2 (extend_final 124f): (158 - 22) + 124 = 260f.
        self.assertEqual(state_both["frames"], 260)
        self.assertEqual(c.frame_count(vb), 260)
        self.assertEqual(ab.shape[-1], c.audio_tick(260))
        self.assertIn("Extend 1 (before clip 1)", rep_both)
        self.assertIn("zero-gap", rep_both)
        self.assertIn("Extend 3 (after clip 2)", rep_both)

        # 3. Opening extend when Clip 1 is a still image ([img1, vid2]).
        img_start = _make_video(1, 0.15)
        _, pos_img, tmpl_img, cyc_img = self._run_schedule(
            [img_start, c2],
            prompts=["from still into clip 2"],
            length=73,
            extend_opening_clip=True,
            extend_opening_prompt="approach still frame",
        )
        self.assertEqual(cyc_img, 2)
        out_img, state_img, rep_img = self.sampler.sample(
            self.noise,
            self._guider(pos_img),
            self.sigmas,
            tmpl_img,
            cycles=cyc_img,
            context_frames=22,
            locked_frames=5,
        )
        vi, ai = c.av_streams(out_img)
        # Cycle 0 (extend open->img): 73f; Cycle 1 (vid->vid bridge): 73 + (73 - 44) + 56 = 158f.
        self.assertEqual(state_img["frames"], 158)
        self.assertEqual(c.frame_count(vi), 158)
        self.assertEqual(ai.shape[-1], c.audio_tick(158))
        self.assertIn("extend open->img (73f)", rep_img)

        # 4. extend_opening_clip + loop_all raises ValueError.
        with self.assertRaisesRegex(ValueError, "Cannot enable both loop_all and extend_opening_clip / extend_final_clip"):
            self._run_schedule(
                [c1, c2],
                prompts=["bridge 1 to 2"],
                length=73,
                extend_opening_clip=True,
                extend_opening_prompt="intro",
                loop_all=True,
                loop_prompt="loop back",
            )


if __name__ == "__main__":
    unittest.main()
