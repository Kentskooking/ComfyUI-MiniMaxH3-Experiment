import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_continuation_i2v as image_tests
import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch
import torch.nn.functional as F

import comfy.model_sampling
import comfy.nested_tensor
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.conditioning.flf_chain import H3FLFContinuationSchedule
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.sampling import flow_hires as fh
from h3_guider_test.timeline.loop_output import H3LoopOutputTrim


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


class FlowHiresTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.device = torch.device(harness.DEVICE)
        self.patcher = ModelPatcher(self.base, self.device, torch.device("cpu"))
        self.clip = image_tests.ImageClip()
        self.vae = image_tests.VAE()
        self.pass1_node = fc.H3FlowContinuationSampler()
        self.hires_node = fh.H3FlowContinuationHiresPass()
        self.upscaler = _MockUpscaleModel(self.device)

    def av_patcher(self):
        class _AVSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        ms = _AVSampling(self.base.model_config)
        ms.set_parameters(shift=12.0, audio_shift=3.0)
        patcher = self.patcher.clone()
        patcher.add_object_patch("model_sampling", ms)
        patcher.model_options = comfy.model_patcher.create_model_options_clone(patcher.model_options)
        to = patcher.model_options.setdefault("transformer_options", {})
        to["minimax_h3_sigma_shift_video"] = 12.0
        to["minimax_h3_sigma_shift_audio"] = 3.0
        return patcher

    def flf_chain(self, images, width=96, height=64, length=56, loop_all=False, **kwargs):
        fields = {
            "image_count": str(len(images)),
            "images": {f"image_{i + 1}": img for i, img in enumerate(images)},
            "reanchor_junction": False,
        }
        for i in range(1, len(images)):
            fields[f"prompt_{i}"] = f"motion {i}"
        return H3FLFContinuationSchedule.execute(
            self.clip,
            self.vae,
            width,
            height,
            length,
            fields,
            loop_all=loop_all,
            loop_prompt="loop back" if loop_all else "",
            **kwargs,
        ).result

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsFlowContinuationHiresPass", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsFlowContinuationHiresPass"],
            "H3 Flow Continuation Hires Pass (Beta)",
        )
        opt = fc.H3FlowContinuationSampler.INPUT_TYPES()["optional"]
        self.assertIn("capture_split_step", opt)
        self.assertEqual(opt["capture_split_step"][1]["default"], 0)

    def test_capture_split_step_and_checkpoint_save_compatibility(self):
        patcher = self.av_patcher()
        guider = Guider_Basic(patcher)
        guider.set_conds([[self.fixture.conditions[0][0], {}]])
        sigmas = torch.tensor([1.0, 0.90, 0.80, 0.50, 0.0])
        latent = {
            "samples": comfy.nested_tensor.NestedTensor((
                torch.zeros(1, 24, video_latent_t(56), 4, 6),
                torch.zeros(1, 32, 2, c.audio_tick(56)),
            ))
        }

        # capture_split_step=0 leaves split_hires absent
        _, state_off, _ = self.pass1_node.sample(
            Noise_RandomNoise(11), guider, sigmas, latent, cycles=1, context_frames=22,
            locked_frames=5, solver="euler", capture_split_step=0,
        )
        self.assertNotIn("split_hires", state_off)
        with self.assertRaisesRegex(ValueError, "capture_split_step"):
            self.hires_node.sample(
                Noise_RandomNoise(22), guider, torch.tensor([0.80, 0.40, 0.0]),
                state_off, self.upscaler, self.vae,
            )

        # capture_split_step=2 captures mid-trajectory x0 and saves checkpoints cleanly (no JSON Tensor crash)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("h3_guider_test.sampling.continuation.folder_paths.get_output_directory", return_value=tmp):
                _, state_on, report = self.pass1_node.sample(
                    Noise_RandomNoise(11), guider, sigmas, latent, cycles=2, context_frames=22,
                    locked_frames=5, solver="euler", save_checkpoints=True,
                    checkpoint_prefix="split_ckpt/run", capture_split_step=2,
                )
            saved = list((Path(tmp) / "split_ckpt").glob("*.safetensors"))
            self.assertEqual(len(saved), 2)

        split = state_on["split_hires"]
        self.assertEqual(split["capture_step"], 2)
        self.assertAlmostEqual(split["split_sigma"], 0.80, places=5)
        self.assertEqual(len(split["low_sigmas"]), 3)
        self.assertEqual(len(split["cycles"]), 2)
        self.assertEqual(split["cycles"][0]["start_frame"], 0)
        self.assertEqual(split["cycles"][1]["start_frame"], 34)
        self.assertEqual(tuple(split["cycles"][0]["video"].shape), (1, 24, video_latent_t(56), 4, 6))
        self.assertEqual(tuple(split["cycles"][1]["audio"].shape), (1, 32, 2, c.audio_tick(90) - c.audio_tick(34)))
        self.assertIn("Split capture: step 2/4", report)

    def test_multicycle_flf_hires_pass_reencodes_keyframes_zero_clip_reload_and_locks_audio(self):
        # 4 distinct high-res source photos -> 3 transitions (cycles=3)
        imgs = [
            torch.full((1, 128, 192, 3), 0.15),
            torch.full((1, 160, 120, 3), 0.40),
            torch.full((1, 144, 144, 3), 0.65),
            torch.full((1, 192, 128, 3), 0.90),
        ]
        positive, latent, cycles = self.flf_chain(imgs, width=96, height=64, length=56)
        self.assertEqual(cycles, 3)
        schedule = positive[0][1][SCHEDULE_KEY]
        self.assertEqual(len(schedule["source_images_u8"]), 4)
        self.assertEqual(tuple(schedule["source_images_u8"][0].shape), (1, 128, 192, 3))
        self.assertEqual(schedule["source_images_u8"][0].dtype, torch.uint8)

        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(positive)

        # Pass 1 at 96x64 (6x4 latent) with split capture at step 2 of 4
        output = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(c.folder_paths, "get_output_directory", return_value=output))
        sigmas_p1 = torch.tensor([1.0, 0.90, 0.80, 0.45, 0.0])
        p1_out, p1_state, p1_report = self.pass1_node.sample(
            Noise_RandomNoise(101), guider1, sigmas_p1, latent, cycles=cycles,
            context_frames=22, locked_frames=5, solver="euler", capture_split_step=2,
            save_checkpoints=True, checkpoint_prefix="first/run",
        )
        p1_v, p1_a = c.av_streams(p1_out)
        self.assertEqual(tuple(p1_v.shape), (1, 24, video_latent_t(124), 4, 6))

        # Reset call trackers so we prove Pass 2 makes ZERO CLIP/Qwen calls and exactly 4 2x-res VAE calls!
        self.clip.calls.clear()
        self.vae.calls.clear()

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(positive)
        sigmas_p2 = torch.tensor([0.80, 0.45, 0.0])

        with patch("h3_guider_test.sampling.flow_hires.comfy.model_management.load_models_gpu"):
            p2_out, p2_state, p2_report = self.hires_node.sample(
                Noise_RandomNoise(202),
                guider2,
                sigmas_p2,
                p1_state,
                self.upscaler,
                self.vae,
                upscale_area_factor=4.0,
                solver="euler",
                audio_mode="lock_pass1",
                reencode_keyframes=True,
                save_checkpoints=True, checkpoint_prefix="second/run",
            )

        for report, prefix, expected in ((p1_report, "first/", p1_out), (p2_report, "second/", p2_out)):
            paths = [line for line in report.splitlines() if line.startswith(prefix)]
            self.assertEqual(len(paths), cycles)
            self.assertNotIn(output, report)
            loaded = c.H3LoadContinuationState().load(paths[-1])[0]
            self.assertNotIn("split_hires", loaded)
            for actual, original in zip(c.av_streams(loaded["latent"]), c.av_streams(expected)):
                torch.testing.assert_close(actual, original.cpu(), rtol=0, atol=0)
        self.assertFalse(list(Path(output).rglob(".h3-*")))

        # Zero Qwen/CLIP calls during Pass 2
        self.assertEqual(len(self.clip.calls), 0)
        # Exactly 4 full-res VAE encodes at 2x linear (192x128)
        self.assertEqual(len(self.vae.calls), 4)
        for img_encoded in self.vae.calls:
            self.assertEqual(tuple(img_encoded.shape), (1, 128, 192, 3))
        # Original Pass 1 conditioning was NOT mutated (keeps 4x6 low-res anchors for cache reuse)
        self.assertEqual(tuple(positive[0][1][SCHEDULE_KEY]["entries"][0][1]["minimax_keyframes"][0]["latent"].shape[-2:]), (4, 6))
        # 3D-Conv upscaler ran once per cycle (3 times)
        self.assertEqual(len(self.upscaler.model.calls), 3)
        for _, target_size in self.upscaler.model.calls:
            self.assertEqual(target_size[1:], (8, 12))

        p2_v, p2_a = c.av_streams(p2_out)
        self.assertEqual(tuple(p2_v.shape), (1, 24, video_latent_t(124), 8, 12))
        self.assertEqual(tuple(p2_a.shape), tuple(p1_a.shape))
        # Audio remained strictly locked to Pass 1's finished sigma=0 audio across all 3 cycles!
        torch.testing.assert_close(p2_a.cpu(), p1_a.cpu(), rtol=1e-4, atol=1e-4)
        c.validate_state(p2_state)
        self.assertEqual((p2_state["target_width"], p2_state["target_height"]), (192, 128))
        self.assertTrue(p2_state["flow_hires"])
        self.assertIn("re-encoded 4 full-res FLF anchors", p2_report)

    def test_hires_pass_seeds_body_from_upscaled_split_and_carries_2k_prefix(self):
        # Verify with an oracle zero-velocity model that:
        # - Cycle 0 reaches the upscaled step-K video latent on m=1.0
        # - Cycle 1 keeps Cycle 0's 2K locked prefix bit-exact and starts body from Cycle 1's upscaled split x0
        imgs = [torch.full((1, 64, 96, 3), 0.2), torch.full((1, 64, 96, 3), 0.5), torch.full((1, 64, 96, 3), 0.8)]
        positive, latent, cycles = self.flf_chain(imgs, width=96, height=64, length=56)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(positive)
        _, p1_state, _ = self.pass1_node.sample(
            Noise_RandomNoise(7), guider1, torch.tensor([1.0, 0.75, 0.0]), latent,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=1,
        )

        # Inject deterministic distinct marker values into Pass 1's captured split cycles
        p1_state["split_hires"]["cycles"][0]["video"].fill_(1.5)
        p1_state["split_hires"]["cycles"][1]["video"].fill_(3.25)

        seen_targets = []
        seen_outputs = []
        orig_sample = fc._FlowContinuationSamplerImpl.sample

        def spy_sample(self_sampler, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            shapes = model_wrap.inner_model.latent_shapes
            z_v, _ = comfy.utils.unpack_latents(latent_image.detach().cpu(), shapes)
            m_v, _ = comfy.utils.unpack_latents(denoise_mask.detach().cpu(), shapes)
            seen_targets.append((z_v.clone(), m_v.clone()))
            out = orig_sample(self_sampler, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            o_v, _ = comfy.utils.unpack_latents(out.detach().cpu(), shapes)
            seen_outputs.append(o_v.clone())
            return out

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(positive)
        with patch("h3_guider_test.sampling.flow_hires.comfy.model_management.load_models_gpu"), \
             patch.object(fc._FlowContinuationSamplerImpl, "sample", spy_sample):
            p2_out, _, _ = self.hires_node.sample(
                Noise_RandomNoise(8), guider2, torch.tensor([0.75, 0.0]), p1_state,
                self.upscaler, self.vae, upscale_area_factor=4.0, solver="euler",
            )

        self.assertEqual(len(seen_targets), 2)
        c0_v, c0_m = seen_targets[0]
        c1_v, c1_m = seen_targets[1]
        c0_out_v = seen_outputs[0]
        # Cycle 0 seeded entirely from Cycle 0's upscaled split x0 (1.5)
        torch.testing.assert_close(c0_v, torch.full_like(c0_v, 1.5), rtol=1e-4, atol=1e-4)
        self.assertTrue((c0_m == 1.0).all())
        # Cycle 1: locked prefix [:2] has m==0 and matches Cycle 0's final 2K output bit-exact;
        # editable ramp [2:7] crossfades (1 - m) * prev_2k + m * 3.25; body [7:] has m==1 and value 3.25!
        self.assertTrue((c1_m[:, :, :2] == 0.0).all())
        self.assertTrue((c1_m[:, :, 7:] == 1.0).all())
        prev_2k_tail = c0_out_v[:, :, -7:]
        torch.testing.assert_close(c1_v[:, :, :2], prev_2k_tail[:, :, :2], rtol=1e-5, atol=1e-5)
        ramp_m = c1_m[:, :, 2:7]
        expected_ramp = prev_2k_tail[:, :, 2:7] * (1.0 - ramp_m) + 3.25 * ramp_m
        torch.testing.assert_close(c1_v[:, :, 2:7], expected_ramp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(c1_v[:, :, 7:], torch.full_like(c1_v[:, :, 7:], 3.25), rtol=1e-4, atol=1e-4)
        p2_v, _ = c.av_streams(p2_out)
        # Verify locked prefix of Cycle 1 is strictly preserved in final stitched 2K latent
        torch.testing.assert_close(p2_v[:, :, 10:12].cpu(), c1_v[:, :, :2].cpu(), rtol=1e-4, atol=1e-4)

    def test_loop_all_and_custom_lengths_with_loop_output_trim(self):
        imgs = [torch.full((1, 64, 96, 3), 0.2), torch.full((1, 64, 96, 3), 0.6), torch.full((1, 64, 96, 3), 0.9)]
        positive, latent, cycles = self.flf_chain(
            imgs, width=96, height=64, length=56, loop_all=True,
            custom_lengths=True, custom_lengths_json='{"1": 56, "2": 73, "loop": 56}',
        )
        self.assertEqual(cycles, 3)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(positive)

        _, p1_state, _ = self.pass1_node.sample(
            Noise_RandomNoise(31), guider1, torch.tensor([1.0, 0.80, 0.40, 0.0]), latent,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=1,
        )
        self.assertTrue(p1_state["loop_closed"])
        self.assertEqual(p1_state["loop_trim_frames"], 22)
        self.assertEqual(p1_state["cycle_windows"], [56, 73, 90])

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(positive)
        with patch("h3_guider_test.sampling.flow_hires.comfy.model_management.load_models_gpu"):
            p2_out, p2_state, _ = self.hires_node.sample(
                Noise_RandomNoise(32), guider2, torch.tensor([0.80, 0.40, 0.0]), p1_state,
                self.upscaler, self.vae, upscale_area_factor=4.0, solver="euler", audio_mode="lock_pass1",
            )

        self.assertTrue(p2_state["loop_closed"])
        self.assertEqual(p2_state["loop_trim_frames"], 22)
        self.assertEqual(p2_state["cycle_windows"], [56, 73, 90])
        c.validate_state(p2_state)

        # Verify H3LoopOutputTrim trims the 2K loop state cleanly
        p2_v, _ = c.av_streams(p2_out)
        dummy_frames = torch.zeros(p2_state["frames"], 128, 192, 3)
        trimmed_frames, _, trimmed_count = H3LoopOutputTrim.execute(dummy_frames, p2_state).result
        self.assertEqual(trimmed_frames.shape[0], p2_state["frames"] - 22)
        self.assertEqual(trimmed_count, p2_state["frames"] - 22)
        self.assertEqual(p2_v.shape[-2:], (8, 12))

    def test_loop_closing_cycle_crossfades_both_prefix_and_opening_suffix_ramps(self):
        imgs = [torch.full((1, 64, 96, 3), 0.2), torch.full((1, 64, 96, 3), 0.7)]
        positive, latent, cycles = self.flf_chain(imgs, width=96, height=64, length=56, loop_all=True)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(positive)
        _, p1_state, _ = self.pass1_node.sample(
            Noise_RandomNoise(51), guider1, torch.tensor([1.0, 0.75, 0.0]), latent,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=1,
        )
        p1_state["split_hires"]["cycles"][1]["video"].fill_(4.0)

        seen_targets = []
        seen_outputs = []
        orig_sample = fc._FlowContinuationSamplerImpl.sample

        def spy_sample(self_sampler, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            shapes = model_wrap.inner_model.latent_shapes
            z_v, _ = comfy.utils.unpack_latents(latent_image.detach().cpu(), shapes)
            m_v, _ = comfy.utils.unpack_latents(denoise_mask.detach().cpu(), shapes)
            seen_targets.append((z_v.clone(), m_v.clone()))
            out = orig_sample(self_sampler, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            o_v, _ = comfy.utils.unpack_latents(out.detach().cpu(), shapes)
            seen_outputs.append(o_v.clone())
            return out

        guider2 = Guider_Basic(patcher)
        guider2.set_conds(positive)
        with patch("h3_guider_test.sampling.flow_hires.comfy.model_management.load_models_gpu"), \
             patch.object(fc._FlowContinuationSamplerImpl, "sample", spy_sample):
            self.hires_node.sample(
                Noise_RandomNoise(52), guider2, torch.tensor([0.75, 0.0]), p1_state,
                self.upscaler, self.vae, upscale_area_factor=4.0, solver="euler",
            )

        c0_out_v = seen_outputs[0]
        closing_v, closing_m = seen_targets[1]
        # Closing prefix: locked [:2] exact prev tail, editable [2:7] blended toward 4.0
        prev_tail = c0_out_v[:, :, -7:]
        torch.testing.assert_close(closing_v[:, :, :2], prev_tail[:, :, :2], rtol=1e-5, atol=1e-5)
        pre_m = closing_m[:, :, 2:7]
        torch.testing.assert_close(closing_v[:, :, 2:7], prev_tail[:, :, 2:7] * (1.0 - pre_m) + 4.0 * pre_m, rtol=1e-4, atol=1e-4)
        # Closing opening suffix: editable [-7:-2] blended from 4.0 into opening 2K, locked [-2:] bit-exact opening 2K
        open_head = c0_out_v[:, :, :7]
        suf_m = closing_m[:, :, -7:-2]
        torch.testing.assert_close(closing_v[:, :, -7:-2], open_head[:, :, :5] * (1.0 - suf_m) + 4.0 * suf_m, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(closing_v[:, :, -2:], open_head[:, :, 5:], rtol=1e-5, atol=1e-5)

    def test_reencode_false_and_audio_match_video_and_explicit_size(self):
        imgs = [torch.full((1, 64, 96, 3), 0.3), torch.full((1, 64, 96, 3), 0.7)]
        positive, latent, cycles = self.flf_chain(imgs, width=96, height=64, length=56)
        patcher = self.av_patcher()
        guider1 = Guider_Basic(patcher)
        guider1.set_conds(positive)
        _, p1_state, _ = self.pass1_node.sample(
            Noise_RandomNoise(41), guider1, torch.tensor([1.0, 0.75, 0.0]), latent,
            cycles=cycles, context_frames=22, locked_frames=5, solver="euler", capture_split_step=1,
        )

        self.vae.calls.clear()
        guider2 = Guider_Basic(patcher)
        guider2.set_conds(positive)
        with patch("h3_guider_test.sampling.flow_hires.comfy.model_management.load_models_gpu"):
            p2_out, p2_state, report = self.hires_node.sample(
                Noise_RandomNoise(42), guider2, torch.tensor([0.75, 0.0]), p1_state,
                self.upscaler, self.vae, width=160, height=96, solver="euler",
                audio_mode="match_video", reencode_keyframes=False,
            )

        self.assertEqual(len(self.vae.calls), 0)
        p2_v, _ = c.av_streams(p2_out)
        self.assertEqual(p2_v.shape[-2:], (6, 10))
        self.assertEqual((p2_state["target_width"], p2_state["target_height"]), (160, 96))
        self.assertIn("dropped 2 low-res anchors", report)


if __name__ == "__main__":
    unittest.main()
