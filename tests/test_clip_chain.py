import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_seam_refinement
import test_continuation_i2v as image_tests

from comfy_api.latest import io
from h3_guider_test.conditioning.flf_chain import H3FLFContinuationSchedule
from h3_guider_test.latents import bridge_clip as media
from h3_guider_test.sampling import bridge, clip_chain as chain, continuation as c


class ClipChainTests(unittest.TestCase):
    def setUp(self):
        self.sources = test_seam_refinement.SeamRefinementTests()
        self.sources.setUp()
        self.fixture = self.sources.fixture

    def test_pair_planning_keeps_every_image_in_order(self):
        self.assertEqual(chain.pair_indices(7, "adjacent"), list(range(7)))
        self.assertEqual(chain.pair_indices(7, "separate_pairs"), [0, 2, 4, 6])
        self.assertEqual(chain.pair_indices(6, "separate_pairs"), [0, 2, 4, 5])
        self.assertEqual(chain.pair_indices(1, "separate_pairs"), [0])

    def test_alternating_refinements_carry_updated_prefix_and_seed_order(self):
        clips = [self.sources.clip(124, i / 10) for i in range(7)]
        batch = dict(pairing="adjacent", indices=list(range(7)), clips=clips)
        calls = []
        def sample(model, positive, noise, sampler, sigmas, target, index):
            calls.append((index, target))
            return {"samples": c.comfy.nested_tensor.NestedTensor([
                value + mask * (index + 1) for value, mask in zip(c.av_streams(target), target["noise_mask"].tensors)])}
        with patch.object(chain, "check_batch"), patch.object(chain, "sample_window", side_effect=sample):
            final, report = chain.H3FLFSeamChainSampler.execute(batch, None, None, None, None, [], None, None,
                90, 90, 90, 90, "ramp", 90, 90).result
        self.assertEqual(media.clip_geometry(final), (7 * 124 - 30, 96, 64))
        self.assertEqual([item[0] for item in calls], [0, 1, 2])
        # The next A context is the previously edited B head/tail, not its original source.
        second_context = c.av_streams(calls[1][1])[0][:, :, :27]
        self.assertTrue(torch.any(second_context != c.av_streams(clips[2]["latent"])[0][:, :, -27:]))
        original_start = c.av_streams(clips[0]["latent"])[0][:, :, :10]
        torch.testing.assert_close(c.av_streams(final)[0][:, :, :10], original_start, rtol=0, atol=0)
        self.assertIn("838 frames", report)

    def test_direct_final_seam_phase_audio_and_native_masked_sampling(self):
        positive = image_tests.ImageClip().encode_from_tokens_scheduled(("motion", []))
        for af, bf in ((39, 39), (73, 90), (124, 124)):
            a, b = self.sources.source(af, .1), self.sources.source(bf, .2)
            for edits in ((0, 0), (17, 39), (90, 90)):
                target, plan = chain.prepare_pair(a, b, *edits, "ramp", 90, 90)
                sampled = chain.sample_window(self.fixture.patcher, positive, self.fixture.noise,
                    self.fixture.sampler, self.fixture.sigmas, target, 0)
                full = chain.assemble_pair(sampled, target, plan)
                self.assertEqual(media.clip_geometry(full), (af + bf - 5, 96, 64))
                if not any(edits):
                    expected = torch.cat((c.av_streams(a)[0], c.av_streams(b)[0][:, :, 2:]), dim=2)
                    torch.testing.assert_close(c.av_streams(full)[0], expected, rtol=1e-6, atol=1e-6)

    def test_bridge_chain_native_sampler_preserves_binding_and_full_duration(self):
        clips = [self.sources.clip(90, i / 10) for i in range(4)]
        for clip in clips:
            clip["vaes"] = [["same", 1]] * 2
        batch = dict(pairing="separate_pairs", indices=[0, 2, 4, 6], clips=clips)
        calls = []
        original_sample = chain.sample_window
        def sample(*args):
            calls.append(args[1][0][1]["minimax_keyframes"])
            return original_sample(*args)
        def updated(latent, previous, vae):
            return {**previous, "latent": latent, "geometry": media.clip_geometry(latent)}
        with patch.object(chain, "vae_identity", return_value=["same", 1]), \
                patch.object(bridge, "vae_identity", return_value=["same", 1]), \
                patch.object(chain, "updated_tail_clip", side_effect=updated), \
                patch.object(chain, "sample_window", side_effect=sample):
            result, report = chain.H3LatentBridgeChainSampler.execute(batch, self.fixture.patcher, self.fixture.noise,
                self.fixture.sampler, self.fixture.sigmas, image_tests.ImageClip(), None, None,
                "animatediff", 29, True, 5, 5, "ramp", 39, 39, -17).result
        self.assertEqual(media.clip_geometry(result), (447, 96, 64))
        self.assertEqual([[item["resolved_frame_index"] for item in keys] for keys in calls], [[38, 85]] * 3)
        self.assertEqual(self.fixture.noise.seed, 246)
        self.assertIn("447 frames", report)

    def test_batch_saves_native_flf_clips_and_reloads_manifest(self):
        images = {f"image_{i}": torch.full((1, 64, 96, 3), i / 10) for i in range(1, 5)}
        positive, latent, _ = H3FLFContinuationSchedule.execute(image_tests.ImageClip(), image_tests.VAE(),
            96, 64, 39, {"image_count": "4", "images": images}, True, "animatediff").result
        seeds, anchors = [], []
        original = chain.SamplerCustomAdvanced.execute
        def sampled(noise, guider, sampler, sigmas, latent_image):
            seeds.append(noise.seed)
            anchors.append([k["resolved_frame_index"] for k in guider.original_conds["positive"][0]["minimax_keyframes"]])
            return original(noise, guider, sampler, sigmas, latent_image)
        decoded = torch.zeros(39, 64, 96, 3)
        audio = {"waveform": torch.zeros(1, 2, 78000), "sample_rate": 48000}
        with TemporaryDirectory() as root, patch.object(c.folder_paths, "get_output_directory", return_value=root), \
                patch.object(chain.H3FLFClipBatchSampler, "hidden", SimpleNamespace(prompt=None, extra_pnginfo=None)), \
                patch.object(chain.nodes.VAEDecode, "decode", return_value=(decoded,)), \
                patch.object(chain.VAEDecodeAudio, "execute", return_value=io.NodeOutput(audio)), \
                patch.object(media, "vae_identity", return_value=["same", 1]), \
                patch.object(media, "guide_latents", return_value=[torch.zeros(1, 24, 1, 4, 6) for _ in range(2)]), \
                patch.object(chain.SamplerCustomAdvanced, "execute", side_effect=sampled):
            saved = chain.H3FLFClipBatchSampler.execute(self.fixture.patcher, self.fixture.noise,
                self.fixture.sampler, self.fixture.sigmas, positive, latent, None, None,
                "separate_pairs", "test/source")
            batch, manifest = saved.result
            self.assertTrue(manifest.startswith("test/source_"))
            self.assertEqual(saved.ui["h3_batch"], [manifest])
            restored = chain.H3LoadFLFClipBatch.execute(manifest).result[0]
            self.assertEqual(seeds, [246, 248])
            self.assertEqual(anchors, [[0, 38], [0, 38]])
            self.assertEqual(restored["indices"], [0, 2])
            for original_clip, loaded in zip(batch["clips"], restored["clips"]):
                for a, b in zip(c.av_streams(original_clip["latent"]), c.av_streams(loaded["latent"])):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            manifest_file = Path(root) / manifest
            record = json.loads(manifest_file.read_text())
            for item in record["clips"]:
                for field in ("video", "sidecar"):
                    self.assertTrue(item[field].startswith("test/source_"))
                    item[field] = str(Path(root) / item[field])
            manifest_file.write_text(json.dumps(record))
            legacy = chain.H3LoadFLFClipBatch.execute(str(manifest_file)).result[0]
            self.assertEqual(legacy["indices"], [0, 2])
            record["clips"][0]["video"] = str(Path(root).parent / "outside.mp4")
            manifest_file.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "inside"):
                chain.H3LoadFLFClipBatch.execute(manifest)
            with self.assertRaises(FileNotFoundError) as missing:
                chain.H3LoadFLFClipBatch.execute("missing.h3batch.json")
            self.assertNotIn(root, str(missing.exception))

    def test_next_bridge_uses_updated_final_image_and_guide(self):
        previous = self.sources.clip(90, .2)
        full = self.sources.source(226, .3)
        decoded = torch.full((90, 64, 96, 3), .8)
        with patch.object(chain.nodes.VAEDecode, "decode", return_value=(decoded,)) as decode:
            refreshed = chain.updated_tail_clip(full, previous, image_tests.VAE())
        self.assertEqual(decode.call_args.args[1]["samples"].shape[2], c.video_latent_t(90))
        self.assertEqual(refreshed["geometry"], (226, 96, 64))
        self.assertTrue((refreshed["endpoints"][1] == 204).all())
        self.assertTrue((previous["endpoints"][1] == 10).all())
        self.assertFalse(torch.equal(refreshed["guides"][1], previous["guides"][1]))


if __name__ == "__main__":
    unittest.main()
