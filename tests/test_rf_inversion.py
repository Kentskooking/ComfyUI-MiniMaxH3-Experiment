import json
from pathlib import Path
import unittest

import test_masked_guider as harness
import test_regional_attention as reg_tests
import torch

import comfy.nested_tensor
import comfy.samplers
from comfy.ldm.minimax.model import time_shift_sigma
from comfy.model_patcher import ModelPatcher

EncodeNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsEncodeAVLatent"]
SigmasNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRFInversionSigmas"]
InvertNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRFInvertSampler"]
EditNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRFEditSampler"]
MixNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsAVLatentMix"]


class MockVideoVAE:
    def encode(self, images):
        # images: [T, H, W, 3] -> [1, 24, latent_t, H//16, W//16]
        t, h, w, _ = images.shape
        latent_t = 2 if t <= 5 else ((t - 5) // 17) * 5 + 2
        val = images.mean().item()
        return torch.full((1, 24, latent_t, h // 16, w // 16), val, dtype=torch.float32)


class MockAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        # waveform arrives as [B, L, C] via movedim(1, -1)
        b, length, c = waveform.shape
        assert c == 2
        t = (length + 799) // 800
        return torch.full((b, 32, 2, t), waveform.abs().mean().item() + 0.1, dtype=torch.float32)


class ExactLinearAVH3(comfy.model_base.MiniMaxH3):
    """Exact straight-line flow v_v = z_v - x0_v, v_a = z_a - x0_a through H3's carried-audio transform."""

    def __init__(self, x0_v, x0_a, z1_v, z1_a, shift_v=12.0, shift_a=3.0):
        base = reg_tests.tiny_model()
        self.__dict__.update(base.__dict__)
        self.model_sampling.set_parameters(shift=shift_v, audio_shift=shift_a)
        self.shift_v = shift_v
        self.shift_a = shift_a
        self.x0_v = x0_v.clone()
        self.x0_a = x0_a.clone()
        self.z1_v = z1_v.clone()
        self.z1_a = z1_a.clone()
        self.diffusion_model = base.diffusion_model
        self.diffusion_model.forward = self._exact_forward

    def _exact_forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        sigma_a = time_shift_sigma(sigma_v, self.shift_v, self.shift_a)
        carry = (sigma_a / sigma_v).to(x[1].dtype)
        audio_true = x[1] * carry

        # Native MiniMaxH3Model outputs v_v = z1_v - x0_v and v_a = z1_a - x0_a, then converts carried d/d(sigma_v).
        v_v = (self.z1_v - self.x0_v).to(x[0])
        v_a = (self.z1_a - self.x0_a).to(x[1])
        out_a = (1.0 - scale) * audio_true + (1.0 + (scale - 1.0) * sigma_a).to(v_a.dtype) * v_a
        return [v_v, out_a]


def make_basic_guider(patcher, cond_tensor, refs=None):
    guider = comfy.samplers.CFGGuider(patcher)
    guider.set_cfg(1.0)
    meta = {"minimax_token_tags": torch.ones(cond_tensor.shape[1], dtype=torch.long)}
    if refs is not None:
        meta["minimax_refs"] = refs
    guider.inner_set_conds({"positive": [[cond_tensor, meta]]})
    return guider


class RFInversionTests(unittest.TestCase):
    def test_sigmas_schedules_and_bounds(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        for sched in ("linear", "shifted", "cosine", "model"):
            sigmas, summary = SigmasNode.execute(steps=12, schedule=sched, sigma_shift=3.5, max_sigma=1.0, model=patcher).result
            self.assertEqual(len(sigmas), 13)
            self.assertAlmostEqual(float(sigmas[0]), 1.0, places=5)
            self.assertAlmostEqual(float(sigmas[-1]), 0.0, places=6)
            self.assertTrue(bool((sigmas[:-1] > sigmas[1:]).all()))
            self.assertIn(sched, summary)

        partial, _ = SigmasNode.execute(steps=10, schedule="cosine", sigma_shift=3.0, max_sigma=0.75).result
        self.assertAlmostEqual(float(partial[0]), 0.75, places=5)
        self.assertAlmostEqual(float(partial[-1]), 0.0, places=6)

        with self.assertRaises(ValueError):
            SigmasNode.execute(steps=10, schedule="model", model=None)

    def test_encode_av_latent_snapping_and_mono_audio(self):
        v_vae = MockVideoVAE()
        a_vae = MockAudioVAE()
        # 25 frames snaps down to 22 (17*1 + 5); audio_t = round(22 * 5 / 3) = 37
        images = torch.full((25, 70, 90, 3), 0.25, dtype=torch.float32)
        mono_audio = {"waveform": torch.ones((1, 1, 16000), dtype=torch.float32) * 0.5, "sample_rate": 16000}

        latent, w, h, frames = EncodeNode.execute(
            images, v_vae, a_vae, width=64, height=64, max_frames=124,
            resize_mode="center_crop", missing_audio="encode_silence", audio=mono_audio,
        ).result
        self.assertEqual((w, h, frames), (64, 64, 22))
        v, a = latent["samples"].unbind()
        self.assertEqual(tuple(v.shape), (1, 24, 7, 4, 4))
        self.assertEqual(tuple(a.shape), (1, 32, 2, 37))

        # Missing audio -> zero_latent vs encode_silence
        lat_zero, _, _, _ = EncodeNode.execute(
            images, v_vae, a_vae, width=0, height=0, max_frames=10,
            resize_mode="stretch", missing_audio="zero_latent", audio=None,
        ).result
        vz, az = lat_zero["samples"].unbind()
        self.assertEqual(tuple(vz.shape), (1, 24, 2, 4, 6))  # 70->64, 90->96 -> //16 = 4, 6
        self.assertEqual(tuple(az.shape), (1, 32, 2, 8))     # round(5 * 5 / 3) = 8
        self.assertEqual(float(az.abs().max()), 0.0)

        lat_sil, _, _, _ = EncodeNode.execute(
            images[:5], v_vae, a_vae, width=64, height=64, max_frames=5,
            resize_mode="stretch", missing_audio="encode_silence", audio=None,
        ).result
        _, asil = lat_sil["samples"].unbind()
        self.assertGreater(float(asil.abs().mean()), 0.0)

    def test_exact_linear_av_ode_roundtrip_preserves_video_and_scaled_audio(self):
        torch.manual_seed(7)
        x0_v = torch.randn(1, 24, 2, 4, 6)
        x0_a = torch.randn(1, 32, 2, 8)
        z1_v = torch.randn(1, 24, 2, 4, 6)
        z1_a = torch.randn(1, 32, 2, 8)

        model = ExactLinearAVH3(x0_v, x0_a, z1_v, z1_a, shift_v=12.0, shift_a=3.0)
        patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        guider = make_basic_guider(patcher, torch.randn(1, 3, 8))
        latent_x0 = {"samples": comfy.nested_tensor.NestedTensor((x0_v, x0_a))}

        sigmas, _ = SigmasNode.execute(steps=8, schedule="cosine", sigma_shift=3.0, max_sigma=1.0).result
        for solver in ("euler", "fireflow", "heun"):
            inverted, anchor, stats = InvertNode.execute(
                guider, sigmas, latent_x0, solver=solver, gamma=0.0, audio_gamma=0.0, seed=42,
            ).result
            iv, ia = inverted["samples"].unbind()
            tol = 1e-4 if solver == "fireflow" else 5e-4
            torch.testing.assert_close(iv, z1_v, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(ia, z1_a, atol=tol, rtol=tol)
            self.assertIn(solver, stats)

            reconstructed, _ = EditNode.execute(
                guider, sigmas, inverted, solver=solver, eta=0.0, audio_mode="keep_inverted",
                audio_eta=0.0, anchor_latent=anchor, seed=42,
            ).result
            rv, ra = reconstructed["samples"].unbind()
            torch.testing.assert_close(rv, x0_v, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(ra, x0_a, atol=tol, rtol=tol)

        # Partial inversion round-trip (max_sigma = 0.70) also preserves exact scaled audio!
        partial_sigmas, _ = SigmasNode.execute(steps=8, schedule="cosine", sigma_shift=3.0, max_sigma=0.70).result
        inv_p, anc_p, _ = InvertNode.execute(
            guider, partial_sigmas, latent_x0, solver="fireflow", gamma=0.0, audio_gamma=0.0, seed=42,
        ).result
        rec_p, _ = EditNode.execute(
            guider, partial_sigmas, inv_p, solver="fireflow", eta=0.0, audio_mode="keep_inverted",
            audio_eta=0.0, anchor_latent=anc_p, seed=42,
        ).result
        rv_p, ra_p = rec_p["samples"].unbind()
        torch.testing.assert_close(rv_p, x0_v, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(ra_p, x0_a, atol=1e-4, rtol=1e-4)

        # Mismatched forward sigma raises a clear error
        with self.assertRaises(ValueError):
            EditNode.execute(guider, sigmas, inv_p, solver="fireflow", eta=0.0, audio_mode="keep_inverted")

    def test_tiny_native_minimax_h3_inversion_and_eta_motion_control(self):
        torch.manual_seed(11)
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        src_guider = make_basic_guider(patcher, torch.randn(1, 3, 8))
        # Target guider with Ref2VA video reference block + different text conditioning
        ref_video = torch.randn(1, 24, 2, 4, 6)
        tgt_refs = [{"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0, "latent": ref_video}]
        tgt_guider = make_basic_guider(patcher, torch.randn(1, 4, 8), refs=tgt_refs)

        x0_v = torch.randn(1, 24, 2, 4, 6) * 0.5
        x0_a = torch.randn(1, 32, 2, 8) * 0.5
        latent_x0 = {"samples": comfy.nested_tensor.NestedTensor((x0_v, x0_a))}
        sigmas, _ = SigmasNode.execute(steps=8, schedule="cosine", sigma_shift=2.0, max_sigma=1.0).result

        # Pure ODE round-trip: fireflow vs euler
        inv_e, anc_e, _ = InvertNode.execute(src_guider, sigmas, latent_x0, solver="euler", gamma=0.0, audio_gamma=0.0).result
        rec_e, _ = EditNode.execute(src_guider, sigmas, inv_e, solver="euler", eta=0.0, audio_mode="keep_inverted", anchor_latent=anc_e).result
        inv_f, anc_f, stats_f = InvertNode.execute(src_guider, sigmas, latent_x0, solver="fireflow", gamma=0.0, audio_gamma=0.0).result
        rec_f, edit_stats_f = EditNode.execute(src_guider, sigmas, inv_f, solver="fireflow", eta=0.0, audio_mode="keep_inverted", anchor_latent=anc_f).result
        self.assertIn("nfe=9", stats_f)
        self.assertIn("nfe=9", edit_stats_f)

        err_e = (rec_e["samples"].unbind()[0] - x0_v).abs().mean().item()
        err_f = (rec_f["samples"].unbind()[0] - x0_v).abs().mean().item()
        self.assertLess(err_f, 1e-2)
        self.assertLessEqual(err_f, err_e + 1e-4)

        # Controlled RF-Inversion (gamma=0.35) + Ref2VA target edit with eta sweep
        inv_ctrl, anc_ctrl, _ = InvertNode.execute(
            src_guider, sigmas, latent_x0, solver="fireflow", gamma=0.35, audio_gamma=0.35, seed=99,
        ).result
        ed_free, _ = EditNode.execute(
            tgt_guider, sigmas, inv_ctrl, solver="fireflow", eta=0.0, eta_start=0.0, eta_end=0.5,
            audio_mode="fresh_noise", audio_eta=0.0, anchor_latent=anc_ctrl, seed=123,
        ).result
        ed_lock, _ = EditNode.execute(
            tgt_guider, sigmas, inv_ctrl, solver="fireflow", eta=0.85, eta_start=0.0, eta_end=0.5,
            eta_curve="constant", audio_mode="fresh_noise", audio_eta=0.0, anchor_latent=anc_ctrl, seed=123,
        ).result
        dist_free = (ed_free["samples"].unbind()[0] - x0_v).pow(2).mean().sqrt().item()
        dist_lock = (ed_lock["samples"].unbind()[0] - x0_v).pow(2).mean().sqrt().item()
        self.assertLess(dist_lock, dist_free)

        # gamma=1.0 recovers exact seeded Gaussian reference noise
        inv_g1, _, _ = InvertNode.execute(
            src_guider, sigmas, latent_x0, solver="euler", gamma=1.0, audio_gamma=1.0, seed=55,
        ).result
        gen_v = torch.Generator("cpu").manual_seed(55)
        gen_a = torch.Generator("cpu").manual_seed(56)
        torch.testing.assert_close(inv_g1["samples"].unbind()[0], torch.randn(x0_v.shape, generator=gen_v), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(inv_g1["samples"].unbind()[1], torch.randn(x0_a.shape, generator=gen_a), atol=1e-4, rtol=1e-4)

    def test_av_latent_mix_slerp_norm_preservation_and_temporal_curve(self):
        torch.manual_seed(3)
        va = torch.randn(1, 24, 5, 4, 4)
        # Make vb orthogonal to va with identical norm
        vb = torch.randn_like(va)
        vb = vb - ((va * vb).sum() / (va * va).sum()) * va
        vb = vb * (torch.linalg.vector_norm(va) / torch.linalg.vector_norm(vb))
        aa = torch.randn(1, 32, 2, 16)
        ab = torch.randn(1, 32, 2, 16)

        la = {"samples": comfy.nested_tensor.NestedTensor((va, aa)), "h3_rf_inversion": {"sigma": 1.0}}
        lb = {"samples": comfy.nested_tensor.NestedTensor((vb, ab)), "h3_rf_inversion": {"sigma": 1.0}}

        slerped, report = MixNode.execute(la, lb, video_mix=0.5, audio_mix=0.25, mode="slerp").result
        lerped, _ = MixNode.execute(la, lb, video_mix=0.5, audio_mix=0.25, mode="lerp").result
        sv, _ = slerped["samples"].unbind()
        lv, _ = lerped["samples"].unbind()
        self.assertIn("slerp", report)
        # SLERP preserves full hypersphere norm, whereas linear lerp shrinks by 1/sqrt(2)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(sv)), float(torch.linalg.vector_norm(va)), places=3)
        self.assertLess(float(torch.linalg.vector_norm(lv)), float(torch.linalg.vector_norm(va)) * 0.75)

        # Linear temporal ramp from 0.0 (A) at t=0 to 1.0 (B) at t=-1
        ramped, _ = MixNode.execute(
            la, lb, video_mix=0.5, audio_mix=0.5, mode="slerp",
            temporal_curve="linear", curve_start=0.0, curve_end=1.0,
        ).result
        rv, _ = ramped["samples"].unbind()
        torch.testing.assert_close(rv[:, :, 0], va[:, :, 0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rv[:, :, -1], vb[:, :, -1], atol=1e-5, rtol=1e-5)

    def test_silent_vhs_lazy_audio_fallback_and_example_workflows(self):
        class LazyAudioMap:
            def __getitem__(self, key):
                raise Exception("VHS failed to extract audio from silent.mp4")

        v_vae = MockVideoVAE()
        a_vae = MockAudioVAE()
        images = torch.full((5, 64, 64, 3), 0.2, dtype=torch.float32)
        lat, _, _, _ = EncodeNode.execute(
            images, v_vae, a_vae, width=64, height=64, max_frames=5,
            resize_mode="center_crop", missing_audio="encode_silence", audio=LazyAudioMap(),
        ).result
        self.assertEqual(tuple(lat["samples"].unbind()[1].shape), (1, 32, 2, 8))

        wf_dir = Path(__file__).resolve().parents[1] / "example_workflows"
        for name in (
            "MiniMax_H3_RF_Inversion_Motion_Transfer.json",
            "MiniMax_H3_RF_Inversion_Two_Video_Mix.json",
            "MiniMax_H3_RF_Inversion_FLF_Restyle.json",
            "MiniMax_H3_FLF_Fun_ControlNet_Restyle.json",
        ):
            wf = json.loads((wf_dir / name).read_text(encoding="utf-8"))
            by_id = {n["id"]: n for n in wf["nodes"]}
            link_ids = {l[0] for l in wf["links"]}
            for lid, src_id, src_slot, dst_id, dst_slot, dtype in wf["links"]:
                src, dst = by_id[src_id], by_id[dst_id]
                self.assertEqual(src["outputs"][src_slot]["type"], dtype)
                self.assertIn(lid, src["outputs"][src_slot]["links"])
                self.assertEqual(dst["inputs"][dst_slot]["link"], lid)
                dst_type = dst["inputs"][dst_slot]["type"]
                self.assertTrue(dst_type == "*" or dst_type == dtype)
            for node in wf["nodes"]:
                if node["type"].startswith("H3Experiments"):
                    self.assertIn(node["type"], harness.pack.NODE_CLASS_MAPPINGS)
                for inp in node.get("inputs", []):
                    if inp.get("link") is not None:
                        self.assertIn(inp["link"], link_ids)


if __name__ == "__main__":
    unittest.main()
