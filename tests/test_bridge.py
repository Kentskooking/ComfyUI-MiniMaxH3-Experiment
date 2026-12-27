from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_continuation as continuation_tests
import test_continuation_i2v as image_tests
import torch

from comfy_api.latest import InputImpl, Types
from comfy_extras.nodes_custom_sampler import BasicGuider, SamplerCustomAdvanced
from h3_guider_test.conditioning.flf_motion import H3FLFMotionContinuity
from h3_guider_test.latents import bridge_clip as media
from h3_guider_test.sampling import bridge
from h3_guider_test.sampling import continuation as c


IDENTITY = [["video.safetensors", 1], ["audio.safetensors", 1]]


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = continuation_tests.ContinuationTests()
        self.fixture.setUp()

    def source(self, frames, value):
        latent = self.fixture.latent(frames)
        for tensor in c.av_streams(latent):
            tensor.fill_(value)
        return latent

    def test_full_native_sampling_and_assembly_with_both_binding_modes(self):
        a, b = self.source(73, .2), self.source(90, .4)
        guides = tuple(torch.zeros(1, 24, 1, 4, 6) for _ in range(2))
        endpoints = torch.zeros(2, 64, 96, 3, dtype=torch.uint8)
        a_clip = dict(name="a.mp4", geometry=(73, 96, 64), latent=a, guides=guides, endpoints=endpoints)
        b_clip = dict(name="b.mp4", geometry=(90, 96, 64), latent=b, guides=guides, endpoints=endpoints)
        for bind, inset in ((False, 0), (True, 0), (True, -17), (True, 17)):
            with self.subTest(bind=bind, inset=inset), patch.object(bridge, "vae_identity", return_value=IDENTITY[0]):
                clip = image_tests.ImageClip()
                positive, target, plan, report = bridge.H3PrepareBridge.execute(
                    a_clip, b_clip, clip, None, None, "Keep moving", 29, bind, 17, 22, "ramp").result
                keys = positive[0][1].get("minimax_keyframes", [])
                self.assertEqual([key["resolved_frame_index"] for key in keys], [38, 68] if bind else [])
                self.assertEqual(len(clip.calls[0][1]), 2)
                self.assertIn("192 frames (8.000 s)", report)
                vm, am = target["noise_mask"].tensors
                self.assertEqual(vm[0, 0, :12, 0, 0].tolist(), [0] * 7 + [.25, .5, .75, .75, 1.])
                self.assertEqual(vm[0, 0, -12:, 0, 0].tolist(), [1., 1., .75, .5, .5, .25, .25] + [0] * 5)
                self.assertTrue((am[..., 65:-65] == 1).all())
                if bind:
                    positive = H3FLFMotionContinuity.execute(positive, inset).result[0]
                    self.assertEqual([key["resolved_frame_index"] for key in positive[0][1]["minimax_keyframes"]], [38, 68 - inset])
                # Use the real standard sampler path and the existing tiny H3 test model.
                guider = BasicGuider.execute(self.fixture.patcher, positive).result[0]
                sampled = SamplerCustomAdvanced.execute(self.fixture.noise, guider, self.fixture.sampler,
                                                        self.fixture.sigmas, target).result[0]
                joined = bridge.H3AssembleBridge.execute(sampled, plan).result[0]
                self.assertEqual(media.clip_geometry(joined), (192, 96, 64))
                for index, (full, left, right) in enumerate(zip(c.av_streams(joined), c.av_streams(a), c.av_streams(b))):
                    dimension = (2, -1)[index]
                    full, left, right = (tensor.movedim(dimension, -1) for tensor in (full, left, right))
                    left_count = left.shape[-1] - plan.tail_edit[index]
                    right_count = right.shape[-1] - plan.head_edit[index]
                    torch.testing.assert_close(full[..., :left_count], left[..., :left_count], rtol=0, atol=0)
                    torch.testing.assert_close(full[..., -right_count:], right[..., -right_count:], rtol=0, atol=0)

    def test_phase_rounding_preserves_source_audio_ticks(self):
        for af, bf, requested in ((73, 73, 12), (56, 56, 29), (90, 73, 43), (39, 39, 63)):
            with self.subTest(af=af, bf=bf, requested=requested):
                a, b = self.source(af, .2), self.source(bf, .4)
                target, plan, gap, _, _ = bridge.prepare_window(a, b, requested, 0, 0, "flat")
                joined = bridge.H3AssembleBridge.execute(target, plan).result[0]
                _, audio = c.av_streams(joined)
                self.assertEqual(audio.shape[-1], c.audio_tick(af + bf + gap))
                b_start = audio.shape[-1] - c.audio_tick(bf)
                torch.testing.assert_close(audio[..., :c.audio_tick(af)], c.av_streams(a)[1], rtol=0, atol=0)
                torch.testing.assert_close(audio[..., b_start:], c.av_streams(b)[1], rtol=0, atol=0)
                self.assertTrue((audio[..., c.audio_tick(af):b_start] == 0).all())
                c.av_streams(target)[1][..., -1] += 1
                with self.assertRaisesRegex(RuntimeError, "protected H3 audio"):
                    bridge.H3AssembleBridge.execute(target, plan)

    def test_zero_b_context_generates_head_without_reading_b_motion(self):
        cases = ((124, 124, 39, 0), (124, 124, 39, 1), (124, 124, 39, 5),
                 (124, 124, 90, 17), (124, 124, 39, 39), (124, 124, 39, 60),
                 (124, 124, 90, 90), (73, 73, 39, 90))
        for a_frames, b_frames, context_a, requested_head in cases:
            for profile in ("flat", "ramp"):
                with self.subTest(case=(a_frames, b_frames, context_a, requested_head), profile=profile), \
                        patch.object(bridge, "vae_identity", return_value=IDENTITY[0]):
                    a, b = self.source(a_frames, .2), self.source(b_frames, .4)
                    guides = tuple(torch.zeros(1, 24, 1, 4, 6) for _ in range(2))
                    endpoints = torch.zeros(2, 64, 96, 3, dtype=torch.uint8)
                    clips = [dict(name=name, geometry=(frames, 96, 64), latent=latent,
                                  guides=guides, endpoints=endpoints)
                             for name, frames, latent in (("a.mp4", a_frames, a), ("b.mp4", b_frames, b))]
                    positive, target, plan, report = bridge.H3PrepareBridge.execute(
                        *clips, image_tests.ImageClip(), None, None, "Keep moving", 29, True,
                        5, requested_head, profile, context_a, 0).result
                    self.assertEqual(plan.b_context, 0)
                    self.assertEqual(plan.b_window, 90 if requested_head > 39 and b_frames >= 90 else 39)
                    self.assertIn("B context: 0 frames", report)
                    keys = positive[0][1]["minimax_keyframes"]
                    self.assertEqual([key["resolved_frame_index"] for key in keys], [context_a - 1, context_a + 29])
                    self.assertIs(keys[1]["latent"], guides[0])

                    # Altering every B sample must leave the sampler's inputs identical.
                    changed, _, _, _, _ = bridge.prepare_window(
                        a, self.source(b_frames, .9), 29, 5, requested_head, profile, context_a, 0)
                    for key in ("samples", "noise_mask"):
                        for original, different_b in zip(target[key].tensors, changed[key].tensors):
                            torch.testing.assert_close(original, different_b, rtol=0, atol=0)
                    for samples, mask, context, dimension in zip(
                            target["samples"].tensors, target["noise_mask"].tensors,
                            (c.video_latent_t(context_a), c.audio_tick(context_a)), (2, -1)):
                        self.assertTrue((samples.movedim(dimension, -1)[..., context:] == 0).all())
                        self.assertTrue((mask.movedim(dimension, -1)[..., context:] == 1).all())

                    guider = BasicGuider.execute(self.fixture.patcher, positive).result[0]
                    sampled = SamplerCustomAdvanced.execute(self.fixture.noise, guider, self.fixture.sampler,
                                                            self.fixture.sigmas, target).result[0]
                    joined = bridge.H3AssembleBridge.execute(sampled, plan).result[0]
                    self.assertEqual(media.clip_geometry(joined), (a_frames + 29 + b_frames, 96, 64))
                    for full, left, middle, right, ac, bw, tail, head, dim in zip(
                            c.av_streams(joined), c.av_streams(a), c.av_streams(sampled), c.av_streams(b),
                            (c.video_latent_t(context_a), c.audio_tick(context_a)),
                            (c.video_latent_t(plan.b_window), c.audio_tick(plan.b_window)),
                            plan.tail_edit, plan.head_edit, (2, -1)):
                        full, left, middle, right = (s.movedim(dim, -1) for s in (full, left, middle, right))
                        expected = torch.cat((left[..., :left.shape[-1] - tail],
                                              middle[..., ac - tail:middle.shape[-1] - bw + head],
                                              right[..., head:]), dim=-1)
                        torch.testing.assert_close(full, expected, rtol=0, atol=0)

    def test_extended_overlaps_snap_and_join_with_native_sampler(self):
        guides = tuple(torch.zeros(1, 24, 1, 4, 6) for _ in range(2))
        endpoints = torch.zeros(2, 64, 96, 3, dtype=torch.uint8)
        cases = (
            (124, 61, 21, "ramp", (88, 41), (90, 39), (60, 22)),
            (124, 21, 61, "flat", (39, 90), (39, 90), (21, 60)),
            (124, 90, 90, "ramp", (39, 90), (39, 90), (39, 90)),
            (73, 90, 79, "ramp", (90, 90), (39, 90), (39, 77)),
            (124, 0, 0, "ramp", (90, 90), (90, 90), (0, 0)),
        )
        for a_frames, tail, head, profile, requested, contexts, effective in cases:
            with self.subTest(a_frames=a_frames, tail=tail, head=head, profile=profile, context=requested), \
                    patch.object(bridge, "vae_identity", return_value=IDENTITY[0]):
                a, b = self.source(a_frames, .2), self.source(124, .4)
                clips = [dict(name=name, geometry=(frames, 96, 64), latent=latent,
                              guides=guides, endpoints=endpoints)
                         for name, frames, latent in (("a.mp4", a_frames, a), ("b.mp4", 124, b))]
                positive, target, plan, report = bridge.H3PrepareBridge.execute(
                    *clips, image_tests.ImageClip(), None, None, "Keep moving", 29, True, tail, head, profile, *requested).result
                self.assertEqual((plan.a_context, plan.b_context), contexts)
                self.assertEqual(plan.window_frames, sum(contexts) + 29)
                keys = positive[0][1]["minimax_keyframes"]
                self.assertEqual([key["resolved_frame_index"] for key in keys], [contexts[0] - 1, contexts[0] + 29])
                self.assertIn(f"Editable A tail: {effective[0]} of {contexts[0]} frames", report)
                self.assertIn(f"Editable B head: {effective[1]} of {contexts[1]} frames", report)
                for mask, a_length, b_length, a_edit, b_edit in zip(
                        target["noise_mask"].tensors, (c.video_latent_t(contexts[0]), c.audio_tick(contexts[0])),
                        (c.video_latent_t(contexts[1]), c.audio_tick(contexts[1])), plan.tail_edit, plan.head_edit):
                    values = mask[0, 0, :, 0, 0] if mask.ndim == 5 else mask[0, 0, 0]
                    self.assertTrue((values[:a_length - a_edit] == 0).all())
                    self.assertTrue((values[values.numel() - b_length + b_edit:] == 0).all())
                    self.assertTrue((values[a_length:-b_length] == 1).all())
                    if profile == "ramp" and a_edit:
                        self.assertEqual(values[a_length - a_edit].item(), .25)
                    if profile == "ramp" and b_edit:
                        self.assertEqual(values[values.numel() - b_length + b_edit - 1].item(), .25)
                guider = BasicGuider.execute(self.fixture.patcher, positive).result[0]
                sampled = SamplerCustomAdvanced.execute(self.fixture.noise, guider, self.fixture.sampler,
                                                        self.fixture.sigmas, target).result[0]
                joined = bridge.H3AssembleBridge.execute(sampled, plan).result[0]
                self.assertEqual(media.clip_geometry(joined), (a_frames + 29 + 124, 96, 64))
                left = c.audio_tick(a_frames - effective[0])
                torch.testing.assert_close(c.av_streams(joined)[1][..., :left], c.av_streams(a)[1][..., :left], rtol=0, atol=0)
                right = c.audio_tick(124) - c.audio_tick(effective[1])
                torch.testing.assert_close(c.av_streams(joined)[1][..., -right:], c.av_streams(b)[1][..., -right:], rtol=0, atol=0)
                if tail == head == 0:
                    result_video = c.av_streams(joined)[0]
                    left_video, right_video = c.av_streams(a)[0], c.av_streams(b)[0]
                    torch.testing.assert_close(result_video[:, :, :left_video.shape[2]], left_video, rtol=0, atol=0)
                    torch.testing.assert_close(result_video[:, :, -right_video.shape[2]:], right_video, rtol=0, atol=0)

    def test_real_mp4_pair_round_trip_and_manual_legacy(self):
        latent = self.source(39, .5)
        components = Types.VideoComponents(
            images=torch.rand(39, 64, 96, 3),
            audio={"waveform": torch.zeros(1, 2, 52000), "sample_rate": 32000},
            frame_rate=Fraction(24),
        )
        video = InputImpl.VideoFromComponents(components)
        with TemporaryDirectory() as directory, patch.object(media.folder_paths, "get_output_directory", return_value=str(Path(directory) / "output")), \
                patch.object(media.folder_paths, "get_input_directory", return_value=str(Path(directory) / "input")), \
                patch.object(media, "vae_identity", side_effect=IDENTITY), \
                patch.object(media, "guide_latents", return_value=[torch.rand(1, 24, 1, 4, 6) for _ in range(2)]), \
                patch.object(media.H3SaveBridgeClip, "hidden", SimpleNamespace(prompt=None, extra_pnginfo=None)):
            saved = media.H3SaveBridgeClip.execute(video, latent, None, None, "h3_bridge/source/fixture")
            paths = saved.ui["h3_clip"][0]
            self.assertTrue(all(name.startswith("h3_bridge/source/fixture_") for name in paths.values()))
            output_root = Path(directory) / "output"
            path, sidecar = output_root / paths["video"], output_root / paths["sidecar"]
            self.assertEqual(path.with_suffix(media.CLIP_SUFFIX), sidecar)
            choice = path.relative_to(Path(directory) / "output").as_posix() + " [output]"
            self.assertTrue(media.H3LoadBridgeClip.validate_inputs(choice, "", ""))
            fingerprints = media.H3LoadBridgeClip.fingerprint_inputs(choice, "", "")
            self.assertTrue(all(isinstance(value, int) for file in fingerprints for value in file))
            loaded, status = media.H3LoadBridgeClip.execute(choice, "", "").result
            saved_clip = saved.result[0]
            self.assertEqual(saved_clip["geometry"], loaded["geometry"])
            self.assertEqual(saved_clip["vaes"], loaded["vaes"])
            self.assertEqual(saved_clip["name"], loaded["name"])
            for immediate, restored in zip(c.av_streams(saved_clip["latent"]), c.av_streams(loaded["latent"])):
                torch.testing.assert_close(immediate, restored, rtol=0, atol=0)
            self.assertIn("verified", status)
            self.assertEqual(loaded["geometry"], (39, 96, 64))
            for stored, original in zip(c.av_streams(loaded["latent"]), c.av_streams(latent)):
                torch.testing.assert_close(stored, original, rtol=0, atol=0)
            input_root = Path(directory) / "input"
            input_root.mkdir()
            uploaded = input_root / "renamed upload.mp4"
            uploaded.write_bytes(path.read_bytes())
            with patch.object(media, "video_digest", side_effect=PermissionError(13, "Access denied", str(uploaded))):
                denied = media.H3LoadBridgeClip.validate_inputs(uploaded.name, "", "")
            self.assertIn("permissions", denied)
            self.assertNotIn(directory, denied)
            self.assertTrue(media.H3LoadBridgeClip.validate_inputs(uploaded.name, "", ""))
            fingerprint = media.H3LoadBridgeClip.fingerprint_inputs(uploaded.name, "", "")
            self.assertEqual(fingerprint[1], fingerprints[1])
            self.assertEqual(media.selected_paths(uploaded.name, "", "")[1], sidecar)
            copied = media.H3LoadBridgeClip.execute(uploaded.name, "", "").result[0]
            for stored, original in zip(c.av_streams(copied["latent"]), c.av_streams(latent)):
                torch.testing.assert_close(stored, original, rtol=0, atol=0)
            self.assertFalse(uploaded.with_suffix(media.CLIP_SUFFIX).exists())
            impostor = input_root / path.name
            impostor.write_bytes(path.read_bytes() + b"modified")
            self.assertIn("Missing H3 sidecar", media.H3LoadBridgeClip.validate_inputs(impostor.name, "", ""))
            moved = sidecar.rename(sidecar.with_name("moved.safetensors"))
            self.assertIn("Missing", media.H3LoadBridgeClip.validate_inputs(choice, "", ""))
            self.assertTrue(media.H3LoadBridgeClip.validate_inputs(choice, "", str(moved)))
            self.assertIn("verified", media.H3LoadBridgeClip.execute(choice, "", str(moved)).result[1])
            legacy = c.save_state(dict(latent=latent, frames=39, completed_cycles=1, window_frames=39, context_frames=39), "old")
            old, status = media.H3LoadBridgeClip.execute(choice, "", legacy).result
            self.assertIn("legacy", status)
            self.assertNotIn("guides", old)
            with path.open("ab") as encoded:
                encoded.write(b"modified")
            with self.assertRaisesRegex(ValueError, "different MP4"):
                media.H3LoadBridgeClip.execute(choice, "", str(moved))
            self.assertIn("Invalid file path", media.H3LoadBridgeClip.validate_inputs(choice, "../escape.mp4", ""))
            invalid = media.H3LoadBridgeClip.validate_inputs(choice, str(uploaded) + " [output]", "")
            self.assertIn("Invalid file path", invalid)
            self.assertNotIn(directory, invalid)
