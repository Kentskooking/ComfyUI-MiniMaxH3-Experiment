import unittest
from unittest.mock import patch

import test_continuation as continuation_tests
import test_continuation_i2v as image_tests
import torch

from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_extras.nodes_custom_sampler import BasicGuider, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
from h3_guider_test.sampling import bridge, continuation as c, seam_refinement as seams
from h3_guider_test.latents.bridge_clip import clip_geometry


class SeamRefinementTests(unittest.TestCase):
    def setUp(self):
        self.fixture = continuation_tests.ContinuationTests()
        self.fixture.setUp()

    def source(self, frames, value):
        latent = self.fixture.latent(frames)
        for samples, dimension in zip(c.av_streams(latent), (2, -1)):
            stream = samples.movedim(dimension, -1)
            stream.copy_(torch.arange(stream.shape[-1]) / 100 + value)
        return latent

    def clip(self, frames, value):
        return dict(name=f"{value}.mp4", latent=self.source(frames, value), geometry=(frames, 96, 64),
                    vaes=[["video", 1], ["audio", 1]],
                    endpoints=torch.full((2, 64, 96, 3), round(value * 50), dtype=torch.uint8),
                    guides=(torch.zeros(1, 24, 1, 4, 6), torch.zeros(1, 24, 1, 4, 6)))

    def test_endpoint_images_feed_native_flf_at_actual_first_and_last_frames(self):
        a, b = self.clip(73, 1), self.clip(90, 2)
        first, last, width, height = seams.H3BridgeEndpointFrames.execute(a, b).result
        torch.testing.assert_close(first, a["endpoints"][1:2].float() / 255)
        torch.testing.assert_close(last, b["endpoints"][:1].float() / 255)
        positive, latent = MiniMaxH3ImageToVideo.execute(
            image_tests.ImageClip(), image_tests.VAE(), "animatediff", width, height, 124, first, last).result
        self.assertEqual([key["resolved_frame_index"] for key in positive[0][1]["minimax_keyframes"]], [0, 123])
        self.assertEqual(clip_geometry(latent), (124, 96, 64))
        self.assertNotIn("noise_mask", latent)

    def test_assembled_timeline_has_no_gap_and_preserves_native_phase_and_sources(self):
        for af, cf, bf, context in ((39, 22, 56, 39), (73, 73, 90, 39), (124, 124, 124, 90)):
            with self.subTest(frames=(af, cf, bf), context=context):
                a, connector, b = (self.source(frames, value) for frames, value in ((af, 1), (cf, 2), (bf, 3)))
                before = [tensor.clone() for source in (a, connector, b) for tensor in c.av_streams(source)]
                window, plan, gap, edits = seams.prepare_seams(a, connector, b, 0, 0, 0, 0, "ramp", context, context)
                full = bridge.H3AssembleBridge.execute(window, plan).result[0]
                self.assertEqual(gap, cf - 10)
                self.assertEqual(edits, (0, 0, 0, 0))
                self.assertEqual(clip_geometry(full), (af + cf + bf - 10, 96, 64))
                av, aa = c.av_streams(a)
                cv, ca = c.av_streams(connector)
                bv, ba = c.av_streams(b)
                v, audio = c.av_streams(full)
                torch.testing.assert_close(v, torch.cat((av, cv[:, :, 2:-2], bv), dim=2), rtol=0, atol=0)
                count = audio.shape[-1] - aa.shape[-1] - ba.shape[-1]
                torch.testing.assert_close(audio, torch.cat((aa, ca[..., c.audio_tick(5):c.audio_tick(5) + count], ba), dim=-1), rtol=0, atol=0)
                phase = [FRAME_PER_TOKEN[i % 5] for i in range(av.shape[2])]
                phase += [FRAME_PER_TOKEN[i % 5] for i in range(2, cv.shape[2] - 2)]
                phase += [FRAME_PER_TOKEN[i % 5] for i in range(bv.shape[2])]
                self.assertEqual(phase, [FRAME_PER_TOKEN[i % 5] for i in range(v.shape[2])])
                self.assertEqual(sum(phase), af + cf + bf - 10)
                for mask in window["noise_mask"].tensors:
                    self.assertTrue((mask == 0).all())
                for original, source in zip(before, [t for s in (a, connector, b) for t in c.av_streams(s)]):
                    torch.testing.assert_close(original, source, rtol=0, atol=0)

    def test_partial_native_sampling_changes_only_selected_seam_regions(self):
        a, connector, b = (self.source(124, value) for value in (.1, .2, .3))
        positive = image_tests.ImageClip().encode_from_tokens_scheduled(("animatediff", []))
        self.assertNotIn("minimax_keyframes", positive[0][1])
        for edits in ((0, 0, 0, 0), (17, 17, 0, 0), (0, 0, 17, 17), (17, 17, 17, 17), (90, 90, 90, 90)):
            for profile in ("ramp", "flat"):
                with self.subTest(edits=edits, profile=profile):
                    window, plan, _, _ = seams.prepare_seams(a, connector, b, *edits, profile, 90, 90)
                    guider = BasicGuider.execute(self.fixture.patcher, positive).result[0]
                    result = SamplerCustomAdvanced.execute(self.fixture.noise, guider, self.fixture.sampler,
                                                          torch.tensor([.3, .15, 0.]), window).result[0]
                    for sampled, initial, mask in zip(c.av_streams(result), c.av_streams(window), window["noise_mask"].tensors):
                        locked = (mask == 0).expand_as(sampled)
                        torch.testing.assert_close(sampled[locked], initial[locked], rtol=1e-6, atol=1e-6)
                        self.assertTrue(torch.isfinite(sampled).all())
                        if any(edits):
                            self.assertTrue(torch.any(sampled[~locked] != initial[~locked]))
                    full = bridge.H3AssembleBridge.execute(result, plan).result[0]
                    self.assertEqual(clip_geometry(full), (362, 96, 64))

    def test_connector_ramps_peak_at_seams_and_overlap_without_exceeding_one(self):
        a, connector, b = (self.source(124, value) for value in (1, 2, 3))
        target, plan, _, edits = seams.prepare_seams(a, connector, b, 17, 17, 17, 17, "ramp", 39, 39)
        mask = target["noise_mask"].tensors[0][0, 0, :, 0, 0]
        start, stop = c.video_latent_t(plan.a_context), mask.numel() - c.video_latent_t(plan.b_context)
        self.assertEqual(mask[start:start + 5].tolist(), [1., .75, .5, .5, .25])
        self.assertEqual(mask[stop - 5:stop].tolist(), [.25, .25, .5, .75, 1.])
        self.assertTrue((mask[start + 5:stop - 5] == 0).all())
        short = self.source(22, 2)
        target, _, _, edits = seams.prepare_seams(a, short, b, 0, 90, 90, 0, "ramp", 39, 39)
        self.assertEqual(edits, (0, 12, 12, 0))
        for mask in target["noise_mask"].tensors:
            self.assertLessEqual(float(mask.max()), 1.)

    def test_connector_precision_and_vae_identity_are_preserved(self):
        a, connector, b = (self.clip(124, value) for value in (1, 2, 3))
        connector["latent"]["samples"] = type(connector["latent"]["samples"])(tuple(
            tensor.double() + 1e-9 for tensor in c.av_streams(connector["latent"])))
        with patch.object(seams, "vae_identity", side_effect=connector["vaes"]):
            target, plan, report = seams.H3PrepareAVSeamRefinement.execute(
                a, connector, b, None, None, 17, 17, 17, 17, "ramp").result
        self.assertIn("retained connector: 114 frames", report)
        video = c.av_streams(target)[0]
        torch.testing.assert_close(video[:, :, 12:-12], c.av_streams(connector["latent"])[0][:, :, 2:-2], rtol=0, atol=0)
        connector["vaes"] = [["other", 1], ["audio", 1]]
        with patch.object(seams, "vae_identity", side_effect=a["vaes"]), self.assertRaisesRegex(ValueError, "original.*VAE"):
            seams.H3PrepareAVSeamRefinement.execute(a, connector, b, None, None, 17, 17, 17, 17, "ramp")

    def test_connector_must_have_an_interior_and_match_the_canvas(self):
        a, b = self.source(73, 1), self.source(73, 2)
        with self.assertRaisesRegex(ValueError, "at least 22"):
            seams.prepare_seams(a, self.source(5, 3), b, 0, 0, 0, 0, "ramp", 39, 39)
        connector = self.source(73, 3)
        connector["samples"] = type(connector["samples"])((c.av_streams(connector)[0][..., :2, :], c.av_streams(connector)[1]))
        with self.assertRaisesRegex(ValueError, "same H3 canvas"):
            seams.prepare_seams(a, connector, b, 0, 0, 0, 0, "ramp", 39, 39)
