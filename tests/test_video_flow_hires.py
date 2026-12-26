import unittest
from unittest.mock import patch

import test_masked_guider as harness
import test_regional_attention as regional_tests
import test_video_flow as vf_tests
import torch
import torch.nn.functional as F

import comfy.model_sampling
import comfy.utils
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.conditioning.video_flow import VIDEO_FLOW_KEY
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.sampling import video_flow_hires as vfh
from h3_guider_test.sampling import video_flow_sampler as vfs
from h3_guider_test.timeline.loop_output import H3LoopOutputTrim


class _TrackingVideoVAE:
    """Deterministic MiniMax H3 video VAE mock matching [1, 24, T, H/32, W/32]."""

    def __init__(self):
        self.calls = []

    def encode(self, frames):
        self.calls.append(tuple(frames.shape))
        n = int(frames.shape[0])
        h = max(1, int(frames.shape[1]) // 32)
        w = max(1, int(frames.shape[2]) // 32)
        t = 1 if n == 1 else video_latent_t(n)
        out = torch.zeros((1, 24, t, h, w), dtype=torch.float32)
        for slot in range(t):
            src_idx = min(n - 1, slot * 4)
            out[:, :, slot] = float(frames[src_idx].mean().item()) + 0.01 * slot
        return out


class _MockUpscaleInner:
    def __init__(self):
        self.calls = []

    def memory_required(self, shape, size):
        return 0

    def __call__(self, video, size):
        self.calls.append((tuple(video.shape), tuple(size)))
        return F.interpolate(video.float(), size=size, mode="trilinear", align_corners=False).to(video.dtype)


class _MockUpscaleModel:
    def __init__(self, device):
        self.model = _MockUpscaleInner()
        self.load_device = device

    def model_dtype(self):
        return torch.float32


class VideoFlowHiresTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.device = torch.device(harness.DEVICE)
        self.patcher = ModelPatcher(self.base, self.device, torch.device("cpu"))
        self.cond_emb = self.fixture.conditions[0][0]
        self.schedule = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsVideoFlowSchedule"]
        self.sampler = vfs.H3VideoFlowSampler()
        self.hires = vfh.H3VideoFlowHiresPass()
        self.upscaler = _MockUpscaleModel(self.device)

    def av_patcher(self):
        class _AVSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        ms = _AVSampling(self.base.model_config)
        ms.set_parameters(shift=7.0, audio_shift=3.0)
        patcher = self.patcher.clone()
        patcher.add_object_patch("model_sampling", ms)
        patcher.model_options = comfy.model_patcher.create_model_options_clone(patcher.model_options)
        to = patcher.model_options.setdefault("transformer_options", {})
        to["minimax_h3_sigma_shift_video"] = 7.0
        to["minimax_h3_sigma_shift_audio"] = 3.0
        return patcher

    def _run_schedule(self, clips, width=192, height=128, length=73, **kwargs):
        clip = vf_tests._FakeCLIP(self.cond_emb)
        vae = _TrackingVideoVAE()
        audio_vae = vf_tests._FakeAudioVAE()
        count = len(clips)
        ic = {
            "image_count": str(count),
            "images": {f"image_{i + 1}": img for i, img in enumerate(clips)},
            "reanchor_junction": False,
            **{f"prompt_{i + 1}": f"bridge {i + 1}" for i in range(count - 1)},
        }
        out = self.schedule.execute(
            clip=clip,
            vae=vae,
            width=width,
            height=height,
            length=length,
            image_count=ic,
            audio_vae=audio_vae,
            **kwargs,
        )
        pos, tmpl, cycles = out.result
        return clip, vae, pos, tmpl, cycles

    def test_registration_and_missing_split_capture_rejection(self):
        self.assertIn("H3ExperimentsVideoFlowHiresPass", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsVideoFlowHiresPass"],
            "H3 Video Flow Hires Pass (Beta)",
        )
        opt = vfs.H3VideoFlowSampler.INPUT_TYPES()["optional"]
        self.assertIn("capture_split_step", opt)
        self.assertEqual(opt["capture_split_step"][1]["default"], 0)

        c1 = vf_tests._make_video(56, 0.15, h=256, w=384)
        c2 = vf_tests._make_video(56, 0.65, h=256, w=384)
        _, vae, pos, tmpl, cycles = self._run_schedule([c1, c2], length=73)
        guider = Guider_Basic(self.av_patcher())
        guider.set_conds(pos)
        _, state_off, _ = self.sampler.sample(
            Noise_RandomNoise(1), guider, torch.tensor([1.0, 0.75, 0.0]), tmpl,
            cycles=cycles, context_frames=22, locked_frames=5, capture_split_step=0,
        )
        self.assertNotIn("split_hires", state_off)
        with self.assertRaisesRegex(ValueError, "capture_split_step"):
            self.hires.sample(
                Noise_RandomNoise(2), guider, torch.tensor([0.75, 0.0]),
                state_off, self.upscaler, vae,
            )

    def test_three_clip_loop_all_73f_bridges_4x_hires_reencodes_clips_zero_clip_reload_and_locks_audio(self):
        c1 = vf_tests._make_video(56, 0.12, h=256, w=384)
        c2 = vf_tests._make_video(56, 0.42, h=256, w=384)
        c3 = vf_tests._make_video(56, 0.72, h=256, w=384)
        clip, vae, pos, tmpl, cycles = self._run_schedule(
            [c1, c2, c3], width=192, height=128, length=73, loop_all=True, loop_prompt="loop back",
        )
        self.assertEqual(cycles, 3)

        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(pos)
        p1_out, p1_state, p1_report = self.sampler.sample(
            Noise_RandomNoise(10), guider1, torch.tensor([1.0, 0.88, 0.75, 0.43, 0.0]), tmpl,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=2,
        )
        p1_v, p1_a = c.av_streams(p1_out)
        self.assertIn("Split capture: step 2/4", p1_report)
        self.assertEqual(len(p1_state["split_hires"]["transitions"]), 3)
        self.assertTrue(p1_state["loop_closed"])
        self.assertEqual(p1_state["loop_trim_frames"], 22)

        # Clear trackers to prove Pass 2 makes ZERO CLIP calls and encodes all 3 clips at 2x (256x384)
        clip.calls.clear()
        vae.calls.clear()

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(pos)
        with patch("h3_guider_test.sampling.video_flow_hires.comfy.model_management.load_models_gpu"):
            p2_out, p2_state, p2_report = self.hires.sample(
                Noise_RandomNoise(20), guider2, torch.tensor([0.75, 0.43, 0.0]), p1_state,
                self.upscaler, vae, upscale_area_factor=4.0, solver="euler", audio_mode="lock_pass1",
            )

        self.assertEqual(len(clip.calls), 0)
        self.assertEqual(vae.calls, [(56, 256, 384, 3), (56, 256, 384, 3), (56, 256, 384, 3)])
        self.assertEqual(len(self.upscaler.model.calls), 3)
        # Pass 1 schedule clips untouched (still 4x6 low-res spatial shape)
        orig_c1_v, _ = c.av_streams(pos[0][1][VIDEO_FLOW_KEY]["clips"][0]["latent"])
        self.assertEqual(orig_c1_v.shape[-2:], (4, 6))

        p2_v, p2_a = c.av_streams(p2_out)
        self.assertEqual(p2_v.shape[-2:], (8, 12))
        self.assertEqual(c.frame_count(p2_v), c.frame_count(p1_v))
        self.assertEqual(p2_a.shape, p1_a.shape)
        # Bridged audio strictly locked to Pass 1's finished sigma=0 audio across all 3 clips & 3 bridges!
        torch.testing.assert_close(p2_a.cpu(), p1_a.cpu(), rtol=1e-4, atol=1e-4)
        self.assertTrue(p2_state["loop_closed"])
        self.assertEqual(p2_state["loop_trim_frames"], 22)
        self.assertEqual((p2_state["target_width"], p2_state["target_height"]), (384, 256))
        self.assertIn("3 clips/images re-encoded", p2_report)

        # Verify untouched interior of Clip 1 matches its newly encoded 2K latent bit-for-bit (8-bit quantized source)
        ref_vae = _TrackingVideoVAE()
        ref_c1 = ref_vae.encode(c1.mul(255.0).round().div(255.0))
        torch.testing.assert_close(p2_v[:, :, :10].cpu(), ref_c1[:, :, :10], rtol=1e-5, atol=1e-5)

        # Verify H3LoopOutputTrim compatibility
        dummy_frames = torch.zeros(p2_state["frames"], 256, 384, 3)
        trimmed, _, trimmed_n = H3LoopOutputTrim.execute(dummy_frames, p2_state).result
        self.assertEqual(trimmed.shape[0], p2_state["frames"] - 22)
        self.assertEqual(trimmed_n, p2_state["frames"] - 22)

    def test_spy_seeds_middle_bridge_from_upscaled_split_and_locks_2k_clip_ends(self):
        c1 = vf_tests._make_video(56, 0.15, h=256, w=384)
        c2 = vf_tests._make_video(56, 0.75, h=256, w=384)
        _, vae, pos, tmpl, cycles = self._run_schedule([c1, c2], width=192, height=128, length=73)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(pos)
        _, p1_state, _ = self.sampler.sample(
            Noise_RandomNoise(3), guider1, torch.tensor([1.0, 0.75, 0.0]), tmpl,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=1,
        )
        # Stamp distinctive marker into Bridge 1 captured split video latent
        p1_state["split_hires"]["transitions"][0]["video"].fill_(2.75)

        seen = []
        orig_sample = fc._FlowContinuationSamplerImpl.sample

        def spy_sample(self_s, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            shapes = model_wrap.inner_model.latent_shapes
            z_v, _ = comfy.utils.unpack_latents(latent_image.detach().cpu(), shapes)
            m_v, _ = comfy.utils.unpack_latents(denoise_mask.detach().cpu(), shapes)
            seen.append((z_v.clone(), m_v.clone()))
            return orig_sample(self_s, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(pos)
        with patch("h3_guider_test.sampling.video_flow_hires.comfy.model_management.load_models_gpu"), \
             patch.object(fc._FlowContinuationSamplerImpl, "sample", spy_sample):
            self.hires.sample(
                Noise_RandomNoise(4), guider2, torch.tensor([0.75, 0.0]), p1_state,
                self.upscaler, vae, upscale_area_factor=4.0, solver="euler",
            )

        self.assertEqual(len(seen), 1)
        z_v, m_v = seen[0]
        # 73f window -> 22 video latents: [:7] carried 2K Clip 1 tail, [7:15] middle body (2.75!), [15:] carried 2K Clip 2 head
        self.assertEqual(z_v.shape[2], video_latent_t(73))
        self.assertTrue((m_v[:, :, :2] == 0.0).all())
        self.assertTrue((m_v[:, :, 7:15] == 1.0).all())
        self.assertTrue((m_v[:, :, -2:] == 0.0).all())
        torch.testing.assert_close(z_v[:, :, 7:15], torch.full_like(z_v[:, :, 7:15], 2.75), rtol=1e-4, atol=1e-4)
        # Left & right locked ends hold exact 2K clips (not 2.75), while editable ramps crossfade monotonically toward 2.75!
        self.assertLess(float(z_v[:, :, :2].mean()), 1.0)
        self.assertLess(float(z_v[:, :, -2:].mean()), 1.5)
        left_ramp_means = [float(z_v[:, :, i].mean()) for i in range(2, 7)]
        right_ramp_means = [float(z_v[:, :, i].mean()) for i in range(15, 20)]
        self.assertEqual(left_ramp_means, sorted(left_ramp_means))
        self.assertEqual(right_ramp_means, sorted(right_ramp_means, reverse=True))
        self.assertGreater(left_ramp_means[-1], 2.0)
        self.assertGreater(right_ramp_means[0], 2.0)

    def test_zero_gap_seam_and_extend_open_final_and_match_video_audio(self):
        c1 = vf_tests._make_video(56, 0.20, h=256, w=384)
        c2 = vf_tests._make_video(56, 0.60, h=256, w=384)
        # Zero-gap seam test (length=0)
        _, vae, pos, tmpl, cycles = self._run_schedule([c1, c2], width=192, height=128, length=0)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(pos)
        p1_out, p1_state, _ = self.sampler.sample(
            Noise_RandomNoise(5), guider1, torch.tensor([1.0, 0.75, 0.0]), tmpl,
            cycles=cycles, context_frames=22, locked_frames=5, capture_split_step=1,
        )
        guider2 = Guider_Basic(patcher)
        guider2.set_conds(pos)
        with patch("h3_guider_test.sampling.video_flow_hires.comfy.model_management.load_models_gpu"):
            p2_out, p2_state, _ = self.hires.sample(
                Noise_RandomNoise(6), guider2, torch.tensor([0.75, 0.0]), p1_state,
                self.upscaler, vae, upscale_area_factor=4.0, audio_mode="match_video",
            )
        p2_v, _ = c.av_streams(p2_out)
        self.assertEqual(p2_v.shape[-2:], (8, 12))
        self.assertEqual(c.frame_count(p2_v), c.frame_count(c.av_streams(p1_out)[0]))

        # Extend opening + extend final test
        _, vae2, pos2, tmpl2, cycles2 = self._run_schedule(
            [c1, c2], width=192, height=128, length=73,
            extend_opening_clip=True, extend_final_clip=True,
        )
        self.assertEqual(cycles2, 3)
        guider3 = Guider_Basic(patcher)
        guider3.set_conds(pos2)
        p1_ext, p1_ext_state, _ = self.sampler.sample(
            Noise_RandomNoise(7), guider3, torch.tensor([1.0, 0.75, 0.0]), tmpl2,
            cycles=cycles2, context_frames=22, locked_frames=5, capture_split_step=1,
        )
        guider4 = Guider_Basic(patcher)
        guider4.set_conds(pos2)
        with patch("h3_guider_test.sampling.video_flow_hires.comfy.model_management.load_models_gpu"):
            p2_ext, p2_ext_state, _ = self.hires.sample(
                Noise_RandomNoise(8), guider4, torch.tensor([0.75, 0.0]), p1_ext_state,
                self.upscaler, vae2, upscale_area_factor=4.0, audio_mode="lock_pass1",
            )
        p2_ev, p2_ea = c.av_streams(p2_ext)
        self.assertEqual(p2_ev.shape[-2:], (8, 12))
        self.assertEqual(c.frame_count(p2_ev), c.frame_count(c.av_streams(p1_ext)[0]))
        torch.testing.assert_close(p2_ea.cpu(), c.av_streams(p1_ext)[1].cpu(), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
