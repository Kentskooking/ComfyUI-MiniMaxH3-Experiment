import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.model_sampling
import comfy.nested_tensor
import comfy.samplers
from comfy.ldm.minimax.model import time_shift_sigma
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY

RegionalGuiderNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRegionalInteractionGuider"]
MaskedGuiderNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsMaskedConditioningGuider"]


class FlowContinuationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        device = torch.device(harness.DEVICE)
        self.patcher = ModelPatcher(self.base, device, torch.device("cpu"))
        self.sigmas = torch.tensor([1.0, 0.7, 0.35, 0.0])
        self.noise = Noise_RandomNoise(777)
        self.node = fc.H3FlowContinuationSampler()

    def latent(self, frames=56):
        return {
            "samples": comfy.nested_tensor.NestedTensor((
                torch.zeros(1, 24, video_latent_t(frames), 4, 6),
                torch.zeros(1, 32, 2, c.audio_tick(frames)),
            ))
        }

    def unmasked_cond(self, index=0):
        emb, meta = self.fixture.conditions[index]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
        return [emb, clean_meta]

    def basic_guider(self, cond=None):
        g = Guider_Basic(self.patcher)
        g.set_conds(cond if cond is not None else [self.unmasked_cond(0)])
        return g

    def test_registration_and_existing_continuation_unchanged(self):
        self.assertIn("H3ExperimentsFlowContinuationSampler", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsContinuationSampler", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsFlowContinuationSampler"],
            "H3 Flow Continuation Sampler (Beta)",
        )
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsContinuationSampler"],
            "H3 Continuation Sampler (Beta)",
        )

    def test_context_and_locked_snapping_and_power_of_two_mask_quantization(self):
        self.assertEqual(fc.fit_flow_context(5, 56), 5)
        self.assertEqual(fc.fit_flow_context(22, 56), 22)
        self.assertEqual(fc.fit_flow_context(39, 56), 39)
        self.assertEqual(fc.fit_flow_context(30, 56), 22)
        self.assertEqual(fc.fit_flow_context(56, 56), 39)
        with self.assertRaises(ValueError):
            fc.fit_flow_context(5, 5)

        self.assertEqual(fc.fit_locked_prefix(0, 22), (0, 0))
        self.assertEqual(fc.fit_locked_prefix(1, 22), (1, 1))
        self.assertEqual(fc.fit_locked_prefix(5, 22), (5, 2))
        self.assertEqual(fc.fit_locked_prefix(17, 22), (17, 5))
        self.assertEqual(fc.fit_locked_prefix(22, 22), (22, 7))

        # Every quantized mask value must survive MiniMaxH3's ceil(m*256)/256 untouched.
        for curve in ("cosine", "linear", "ease_in", "ease_out", "flat"):
            weights = fc._ramp_weights([4, 4, 4, 1, 4], 0.15, 0.90, curve, fc.VIDEO_MASK_QUANT)
            t = torch.tensor(weights, dtype=torch.float32)
            torch.testing.assert_close(torch.ceil(t * 256.0) / 256.0, t, rtol=0, atol=0)

    def test_diffusion_forcing_ode_exact_recovery_and_no_inpaint_clamping(self):
        """Verify our solver follows exact per-token rectified-flow trajectories without KSamplerX0Inpaint clamping."""
        # Configure non-trivial AV shift ratio (video 12 / audio 3 -> audio_scale = 4.0)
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

        gen = torch.Generator().manual_seed(123)
        z_prev_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        z_prev_a = torch.randn(1, 32, 2, 37, generator=gen)
        # Distinct target x_target (simulating the model steering the unlocked ramp away from z_prev!)
        z_target_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        z_target_a = torch.randn(1, 32, 2, 37, generator=gen)
        eps_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        eps_a = torch.randn(1, 32, 2, 37, generator=gen)

        vm = torch.tensor([0.0, 0.0, 0.25, 0.5, 0.75, 0.875, 1.0]).view(1, 1, 7, 1, 1).expand(1, 1, 7, 4, 6).clone()
        am = torch.linspace(0.0, 1.0, 37)
        am = torch.tensor([fc._quantize_mask_value(float(v), 16) for v in am]).view(1, 1, 1, 37).expand(1, 1, 2, 37).clone()
        am[..., :8] = 0.0

        # Replace _forward with an oracle straight-flow field pointing to z_target:
        # At noise level sigma_k = m_k * sigma, the exact velocity toward z_target is (x - z_target) / (m_k * sigma).
        def oracle_forward(x, timestep, context, transformer_options={}, minimax_payload=None,
                           denoise_mask=None, audio_denoise_mask=None, **kwargs):
            sv = float(timestep.flatten()[0]) / 1000.0
            sa = float(time_shift_sigma(sv, 12.0, 3.0))
            mv = denoise_mask.to(x[0])
            ma = audio_denoise_mask.to(x[1])
            tv = z_target_v.to(x[0])
            ta = z_target_a.to(x[1])
            vv = torch.where(mv > 0, (x[0] - tv) / (mv * sv).clamp(min=1e-6), torch.zeros_like(x[0]))
            va = torch.where(ma > 0, (x[1] - ta) / (ma * sa).clamp(min=1e-6), torch.zeros_like(x[1]))
            return [vv, va]

        guider = Guider_Basic(patcher)
        guider.set_conds([self.unmasked_cond(0)])
        latent_nt = comfy.nested_tensor.NestedTensor((z_prev_v, z_prev_a))
        noise_nt = comfy.nested_tensor.NestedTensor((eps_v, eps_a))
        mask_nt = comfy.nested_tensor.NestedTensor((vm, am))

        # Test both full denoise (sigma_0=1.0) and partial denoise (sigma_0=0.85), for both euler and heun.
        for solver in ("euler", "heun"):
            for sigmas in (torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]), torch.tensor([0.85, 0.6, 0.3, 0.0])):
                with patch.object(self.base.diffusion_model, "_forward", side_effect=oracle_forward):
                    out = guider.sample(
                        noise_nt,
                        latent_nt,
                        fc._FlowContinuationSamplerImpl(solver=solver),
                        sigmas,
                        denoise_mask=mask_nt,
                        disable_pbar=True,
                        seed=123,
                    )
                out_v, out_a = out.unbind()
                # Locked frames (m == 0) must stay bit-exact to z_prev.
                torch.testing.assert_close(out_v[:, :, :2].cpu(), z_prev_v[:, :, :2], rtol=0, atol=1e-6)
                torch.testing.assert_close(out_a[..., :8].cpu(), z_prev_a[..., :8], rtol=0, atol=1e-5)
                # Unlocked ramp frames (including m = 0.25, 0.5, 0.75!) must reach z_target cleanly
                # with ZERO KSamplerX0Inpaint clamping back toward z_prev!
                torch.testing.assert_close(out_v[:, :, 2:].cpu(), z_target_v[:, :, 2:], rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(out_a[..., 8:].cpu(), z_target_a[..., 8:], rtol=1e-4, atol=1e-4)

    def test_compact_22f_three_cycles_with_basic_guider_and_regional_guider(self):
        # 56f window + 22f context -> 3 cycles = 56 + 2 * (56 - 22) = 124 frames (exact 5 + 17*7!)
        for label, guider in (
            ("basic", self.basic_guider()),
            ("regional", RegionalGuiderNode().get_guider(self.patcher, self.fixture.conditions, "frames", 64, 0.75)[0]),
            ("masked", MaskedGuiderNode().get_guider(self.patcher, self.fixture.conditions, "frames", "predictions", 1.0, 64)[0]),
        ):
            with self.subTest(guider=label):
                out, state, report = self.node.sample(
                    self.noise,
                    guider,
                    self.sigmas,
                    self.latent(56),
                    cycles=3,
                    context_frames=22,
                    locked_frames=5,
                    ramp_curve="cosine",
                    ramp_start_denoise=0.15,
                    ramp_end_denoise=0.90,
                    audio_ramp_mode="match_video",
                    solver="euler",
                    save_checkpoints=False,
                )
                v, a = out["samples"].unbind()
                self.assertEqual(state["frames"], 124)
                self.assertEqual(v.shape[2], video_latent_t(124))
                self.assertEqual(a.shape[-1], c.audio_tick(124))
                self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
                self.assertIn("locked-prefix max error video=0, audio=0", report)

    def test_zero_locked_frames_pure_soft_ramp_and_audio_modes(self):
        guider = self.basic_guider()
        for audio_mode in ("match_video", "locked_context", "free_after_locked"):
            with self.subTest(audio_mode=audio_mode):
                out, state, report = self.node.sample(
                    self.noise,
                    guider,
                    self.sigmas,
                    self.latent(56),
                    cycles=2,
                    context_frames=22,
                    locked_frames=0,
                    ramp_curve="linear",
                    ramp_start_denoise=0.20,
                    ramp_end_denoise=0.90,
                    audio_ramp_mode=audio_mode,
                    solver="euler",
                    save_checkpoints=False,
                )
                v, a = out["samples"].unbind()
                self.assertEqual(state["frames"], 90)
                self.assertEqual(v.shape[2], video_latent_t(90))
                self.assertEqual(a.shape[-1], c.audio_tick(90))
                self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
                self.assertIn("carry v=0lock+7ramp", report)

    def test_flf_schedule_and_loop_all_with_basic_guider(self):
        # Build a 3-image FLF loop schedule (3 cycles, closing cycle with mirrored opening ramp)
        cond0_emb, cond0_meta = self.unmasked_cond(0)
        cond1_emb, cond1_meta = self.unmasked_cond(1)
        a0 = torch.randn(1, 24, 1, 4, 6)
        a1 = torch.randn(1, 24, 1, 4, 6)
        a2 = torch.randn(1, 24, 1, 4, 6)
        entries = [
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a0},
                {"resolved_frame_index": 55, "latent": a1},
            ]}],
            [cond1_emb, {**cond1_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a1},
                {"resolved_frame_index": 55, "latent": a2},
            ]}],
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a2},
                {"resolved_frame_index": 55, "latent": a0},
            ]}],
        ]
        sched_cond = [[cond0_emb, {**cond0_meta, SCHEDULE_KEY: {
            "distribution": "per_cycle",
            "entries": entries,
            "frame_chain": True,
            "reanchor_junction": False,
            "loop_all": True,
        }}]]
        guider = self.basic_guider(sched_cond)
        out, state, report = self.node.sample(
            self.noise,
            guider,
            self.sigmas,
            self.latent(56),
            cycles=3,
            context_frames=22,
            locked_frames=5,
            ramp_curve="cosine",
            ramp_start_denoise=0.15,
            ramp_end_denoise=0.90,
            audio_ramp_mode="match_video",
            solver="euler",
            save_checkpoints=False,
        )
        # Window 56, context 22, closing_window = max(56, 2*22+29) = 73 -> 56 + (56-22) + (73-22) = 141 frames!
        self.assertTrue(state["loop_closed"])
        self.assertEqual(state["frames"], 141)
        self.assertEqual(state["loop_trim_frames"], 22)
        v, a = out["samples"].unbind()
        self.assertEqual(v.shape[2], video_latent_t(141))
        self.assertEqual(a.shape[-1], c.audio_tick(141))
        self.assertIn("locked-opening max error video=0, audio=0", report)

    def test_standalone_previous_latent_preserves_window_local_keyframe_and_stitches(self):
        seen_t = []

        def observe(executor, x, timestep, context, transformer_options, **kwargs):
            layout = kwargs["minimax_payload"]["layout"]
            for start, stop, kind in layout.segments:
                if kind == "cond":
                    seen_t.append(float(layout.position_ids[start, 0]))
            return executor(x, timestep, context, transformer_options, **kwargs)

        patcher = self.patcher.clone()
        patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "observe_kf", observe)
        cond_emb, cond_meta = self.unmasked_cond(0)
        cond = [[cond_emb, {**cond_meta, "minimax_keyframes": [
            {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
        ]}]]
        guider = Guider_Basic(patcher)
        guider.set_conds(cond)

        prev_v = torch.randn(1, 24, video_latent_t(73), 4, 6)
        prev_a = torch.randn(1, 32, 2, c.audio_tick(73))
        prev_latent = {"samples": comfy.nested_tensor.NestedTensor((prev_v, prev_a))}

        out, state, _ = self.node.sample(
            self.noise,
            guider,
            self.sigmas,
            self.latent(56),
            cycles=1,
            context_frames=22,
            locked_frames=5,
            previous_latent=prev_latent,
            save_checkpoints=False,
        )
        # 73f previous + (56 - 22) = 107f total; locked prefix [51..55] stays exact.
        self.assertEqual(state["frames"], 107)
        v, a = out["samples"].unbind()
        self.assertEqual(v.shape[2], video_latent_t(107))
        self.assertEqual(a.shape[-1], c.audio_tick(107))
        # Prefix of prev_v before the 5-latent editable ramp (22 - 5 = 17 latents kept untouched)
        torch.testing.assert_close(v[:, :, :17].cpu(), prev_v[:, :, :17], rtol=0, atol=1e-6)
        # Keyframe at local frame 55 stayed at text_len + 55 * FRAME_RESCALE (not subtracted by start=51!)
        expected_t = cond_emb.shape[1] + 55 * fc.FRAME_RESCALE
        self.assertTrue(len(seen_t) > 0)
        self.assertAlmostEqual(seen_t[0], expected_t, places=4)

    def test_checkpoint_save_and_resume_equivalence(self):
        guider = self.basic_guider()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("folder_paths.get_output_directory", return_value=tmp):
                full_out, _, _ = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
                )
                _, state1, report1 = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=1, context_frames=22, locked_frames=5,
                    save_checkpoints=True, checkpoint_prefix="flow_ckpt/test",
                )
                ckpt_path = [line for line in report1.splitlines() if line.endswith(".safetensors")][0]
                self.assertTrue(Path(ckpt_path).exists())
                loaded_state = c.H3LoadContinuationState().load(ckpt_path)[0]
                resumed_out, state2, _ = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=2, context_frames=22, locked_frames=5,
                    save_checkpoints=False, resume_state=loaded_state,
                )
                self.assertEqual(state2["frames"], 90)
                for a_t, b_t in zip(full_out["samples"].unbind(), resumed_out["samples"].unbind()):
                    torch.testing.assert_close(a_t, b_t, rtol=1e-5, atol=1e-5)

    def test_chunked_song_audio_encodes_only_active_span_and_locks_across_cycles(self):
        class FakeAudioVAE:
            audio_sample_rate = 32000

            def __init__(self):
                self.call_lengths = []

            def encode(self, wav_b_l_c):
                # wav_b_l_c: [1, L, 2] -> deterministic per-tick latent [1, 32, 2, T]
                self.call_lengths.append(int(wav_b_l_c.shape[1]))
                t = wav_b_l_c.shape[1] // 800
                frames = wav_b_l_c[:, :t * 800, :].reshape(1, t, 800, 2).mean(dim=2)  # [1, t, 2]
                z = frames.permute(0, 2, 1).unsqueeze(1).expand(1, 32, 2, t).clone()
                return z

        # 60-second track at 48 kHz (way longer than our 124-frame = 5.17s 3-cycle generation!)
        sr = 48000
        total_samples = sr * 60
        ramp = torch.linspace(0.1, 1.0, total_samples).view(1, 1, -1).repeat(1, 2, 1)
        song = {"waveform": ramp, "sample_rate": sr}
        fake_vae = FakeAudioVAE()

        # Verify missing audio_vae raises clearly
        with self.assertRaises(ValueError):
            self.node.sample(
                self.noise, self.basic_guider(), self.sigmas, self.latent(56),
                cycles=2, context_frames=22, song_audio=song, audio_vae=None,
            )

        out, state, report = self.node.sample(
            self.noise, self.basic_guider(), self.sigmas, self.latent(56),
            cycles=3, context_frames=22, locked_frames=5,
            song_audio=song, audio_vae=fake_vae,
            song_start_seconds=10.0, song_audio_denoise=0.0,
            save_checkpoints=False,
        )
        # 3 cycles @ 56f/22f = 124 frames = 207 audio ticks (~5.175s).
        # Never encoded anywhere near the 60s track!
        self.assertEqual(state["frames"], 124)
        self.assertEqual(len(fake_vae.call_lengths), 1)
        self.assertLess(max(fake_vae.call_lengths), 32000 * 10)
        self.assertIn("Song audio: start=10.00s, chunk-encoded 207 ticks", report)

        # Verify locked song audio survived bit-exact across all 3 cycles
        expected_song, _, _ = fc.encode_song_span_chunked(fake_vae, song, 0, 207, start_seconds=10.0)
        _, out_a = out["samples"].unbind()
        torch.testing.assert_close(out_a.cpu(), expected_song.cpu(), rtol=1e-4, atol=1e-4)

    def test_song_audio_loop_all_opens_wider_closing_audio_bridge_and_short_song_fallback(self):
        class FakeAudioVAE:
            audio_sample_rate = 32000

            def encode(self, wav_b_l_c):
                t = wav_b_l_c.shape[1] // 800
                return torch.full((1, 32, 2, t), 0.42)

        cond0_emb, cond0_meta = self.unmasked_cond(0)
        cond1_emb, cond1_meta = self.unmasked_cond(1)
        entries = [
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6)},
                {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
            ]}],
            [cond1_emb, {**cond1_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6)},
                {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
            ]}],
        ]
        sched_cond = [[cond0_emb, {**cond0_meta, SCHEDULE_KEY: {
            "distribution": "per_cycle", "entries": entries,
            "frame_chain": True, "reanchor_junction": False, "loop_all": True,
        }}]]

        seen_audio_masks = []

        def observe_mask(executor, x, timestep, context, transformer_options, **kwargs):
            am = kwargs.get("audio_denoise_mask")
            if am is not None:
                seen_audio_masks.append(am[0, 0, 0].detach().cpu().clone())
            return executor(x, timestep, context, transformer_options, **kwargs)

        patcher = self.patcher.clone()
        patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "obs_am", observe_mask)
        guider = Guider_Basic(patcher)
        guider.set_conds(sched_cond)

        # 10s stereo track at 32 kHz
        song = {"waveform": torch.ones(1, 2, 32000 * 10) * 0.25, "sample_rate": 32000}
        out, state, report = self.node.sample(
            self.noise, guider, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5,
            song_audio=song, audio_vae=FakeAudioVAE(),
            song_audio_denoise=0.0, loop_audio_bridge=True,
            save_checkpoints=False,
        )
        self.assertTrue(state["loop_closed"])
        self.assertIn("loop_audio_bridge=on", report)
        self.assertIn("locked-opening max error video=0, audio=0", report)
        # On cycle 1 (index 0): audio mask is all 0.0 (locked song)
        self.assertTrue(torch.all(seen_audio_masks[0] == 0.0))
        # On closing cycle (index 1, 73f = 122 ticks): outer edges locked (0.0), middle 100% free (1.0), ramped flanks!
        closing_am = seen_audio_masks[-1]
        self.assertEqual(float(closing_am[0]), 0.0)
        self.assertEqual(float(closing_am[-1]), 0.0)
        self.assertEqual(float(closing_am[len(closing_am) // 2]), 1.0)
        self.assertGreater(int((closing_am > 0.0).sum()), 90)

        # Short song (1.0s < 2.33s cycle 1) gracefully leaves post-song ticks free (1.0)
        short_song = {"waveform": torch.ones(1, 2, 32000) * 0.25, "sample_rate": 32000}
        seen_audio_masks.clear()
        g_short = Guider_Basic(patcher)
        g_short.set_conds([self.unmasked_cond(0)])
        self.node.sample(
            self.noise, g_short, self.sigmas, self.latent(56),
            cycles=1, context_frames=22,
            song_audio=short_song, audio_vae=FakeAudioVAE(),
            song_audio_denoise=0.0, save_checkpoints=False,
        )
        self.assertEqual(float(seen_audio_masks[0][0]), 0.0)
        self.assertEqual(float(seen_audio_masks[0][39]), 0.0)
        self.assertEqual(float(seen_audio_masks[0][40]), 1.0)
        self.assertEqual(float(seen_audio_masks[0][-1]), 1.0)


if __name__ == "__main__":
    unittest.main()
