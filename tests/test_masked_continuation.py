from functools import partial
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_masked_guider as harness
import test_continuation as continuation_tests
import torch

import comfy.sampler_helpers
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling.masked_guider import H3MaskedGuider


class MaskedContinuationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = continuation_tests.ContinuationTests()
        self.fixture.setUp()

    def configure(self, mode="embedding_overlap", mask_space="frames", canvas=False, cache=256):
        steps = 73 if mask_space == "frames" else 22
        mask = torch.linspace(0, 1, steps)[:, None, None].expand(-1, 4, 6)
        self.conditions = [[context, {**metadata, "mask": m,
                            "minimax_token_tags": torch.ones(context.shape[1], dtype=torch.long)}]
                           for (context, metadata), m in zip(self.fixture.fixture.conditions, (mask, 1 - mask))]
        if canvas:
            metadata = self.conditions[0][1].copy()
            metadata.pop("mask")
            metadata["strength"] = .8
            self.conditions.append([self.conditions[0][0] + .5, metadata])
        self.fixture.guider = harness.GuiderNode().get_guider(
            self.fixture.patcher, self.conditions, mask_space, mode, .65, cache)[0]

    def assert_samples_equal(self, a, b):
        for actual, expected in zip(a.tensors, b.tensors):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_one_cycle_matches_unmodified_masked_guider_in_both_modes(self):
        for mode in ("predictions", "embedding_overlap"):
            self.configure(mode)
            latent = self.fixture.latent()
            guider = self.fixture.guider
            expected = guider.sample(self.fixture.noise.generate_noise(latent), latent["samples"],
                                     self.fixture.sampler, self.fixture.sigmas, disable_pbar=True, seed=246)
            originals, options = guider.original_conds, guider.model_options
            output, _, _ = self.fixture.run_cycles(1)
            self.assert_samples_equal(output["samples"], expected)
            self.assertIs(guider.original_conds, originals)
            self.assertIs(guider.model_options, options)

    def manual_cycles(self, cycles, playback):
        template = self.fixture.latent()
        guider = self.fixture.guider
        sources = c.resize_source_masks([metadata for _, metadata in self.conditions],
                                        template["samples"].tensors[0], 56, guider.mask_space)
        history = None
        for index in range(cycles):
            start = index * 17
            conditions = self.conditions if index == 0 else [[context, metadata] for (context, _), metadata in zip(
                self.conditions, c.window_sources(sources, start, 56, guider.mask_space, playback))]
            current = harness.GuiderNode().get_guider(self.fixture.patcher.clone(), conditions, guider.mask_space,
                                                      guider.blend_mode, guider.overlap_mix, 0)[0]
            target = c.carry_prefix(template, history, start, 56, 39) if index else template
            if index:
                current.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "manual_clock",
                                                           partial(c.offset_positions, start_frame=start))
            noise = Noise_RandomNoise(246 + index)
            result = {"samples": current.sample(noise.generate_noise(target), target["samples"],
                        self.fixture.sampler, self.fixture.sigmas, denoise_mask=target.get("noise_mask"),
                        disable_pbar=True, seed=noise.seed)}
            history = c.append_future(history, result, 39)[0] if index else result
        return history

    def test_cycles_match_separate_native_calls_with_masks_and_canvas(self):
        for mode, space, playback, canvas in (("predictions", "frames", "loop", False),
                                              ("embedding_overlap", "frames", "hold", True),
                                              ("embedding_overlap", "latent", "loop", False)):
            with self.subTest(mode=mode, space=space, playback=playback, canvas=canvas):
                self.configure(mode, space, canvas)
                expected = self.manual_cycles(3, playback)
                output, state, _ = self.fixture.run_cycles(3, mask_playback=playback)
                self.assert_samples_equal(output["samples"], expected["samples"])
                self.assertEqual(state["frames"], 90)
                self.assertEqual(output["samples"].tensors[1].shape[-1], 150)

    def test_masks_advance_and_caches_clear_without_mutating_original_guider(self):
        for playback in ("loop", "hold"):
            self.configure(canvas=True)
            original = self.fixture.guider.original_conds
            mask = original["positive"][0]["mask"].clone()
            windows, hits, used = [], [], []
            inner = H3MaskedGuider.inner_sample
            weights = H3MaskedGuider.mask_weights

            def observe(guider, *args, **kwargs):
                windows.append([source.get("mask") for source in guider.conds["positive"]])
                result = inner(guider, *args, **kwargs)
                self.assertIsNone(guider.mask_cache)
                self.assertEqual(guider.mask_cache_bytes, 0)
                return result

            def observe_weights(guider, *args):
                result = weights(guider, *args)
                hits.append(guider.mask_cache_hits)
                used.append(guider.mask_cache_bytes)
                return result

            with patch.object(H3MaskedGuider, "inner_sample", observe), patch.object(
                    H3MaskedGuider, "mask_weights", observe_weights):
                actual, _, _ = self.fixture.run_cycles(3, mask_playback=playback)
            self.assertEqual(hits, [0, 1] * 3)
            self.assertTrue(all(size > 0 for size in used))
            for cycle in (1, 2):
                indices = torch.arange(56) + cycle * 17
                indices = indices % 73 if playback == "loop" else indices.clamp_max(72)
                torch.testing.assert_close(windows[cycle][0], mask[indices], rtol=0, atol=0)
                self.assertTrue(all(m is None for m in windows[cycle][2:]))
            self.assertIs(self.fixture.guider.original_conds, original)
            torch.testing.assert_close(original["positive"][0]["mask"], mask, rtol=0, atol=0)
            self.fixture.guider.mask_cache_mb = 0
            uncached, _, _ = self.fixture.run_cycles(3, mask_playback=playback)
            self.assert_samples_equal(actual["samples"], uncached["samples"])

    def test_model_preparation_reused_without_reusing_another_branchs_text(self):
        self.configure()
        sessions = []
        enter = c.ContinuationPreparation.__enter__

        def observe(session):
            sessions.append(session)
            return enter(session)

        with patch.object(c.ContinuationPreparation, "__enter__", observe), patch.object(
                comfy.sampler_helpers, "_prepare_sampling", wraps=comfy.sampler_helpers._prepare_sampling) as prepare:
            _, _, report = self.fixture.run_cycles(3)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(sessions[0].refine_calls, 9)
        self.assertIsNone(sessions[0].refined)
        self.assertEqual(sessions[0].models, [])
        self.assertIn("text refinements 9", report)

    def test_checkpoint_resume_matches_continuous_run(self):
        self.configure(canvas=True)
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            self.fixture.run_cycles(1, save_checkpoints=True)
            saved = next(Path(directory).rglob("*.safetensors"))
            state = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, _ = self.fixture.run_cycles(3, resume_state=state)
            uninterrupted, _, _ = self.fixture.run_cycles(3)
        self.assert_samples_equal(resumed["samples"], uninterrupted["samples"])

    def test_failure_clears_clone_cache_and_original_guider_remains_usable(self):
        self.configure()
        active, attempts = [], []
        inner = H3MaskedGuider.inner_sample

        def observe(guider, *args, **kwargs):
            active.append(guider)
            return inner(guider, *args, **kwargs)

        def fail(executor, *args, **kwargs):
            attempts.append(1)
            if len(attempts) == 7:
                self.assertGreater(active[-1].mask_cache_bytes, 0)
                raise RuntimeError("masked continuation interruption")
            return executor(*args, **kwargs)

        self.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_failure", fail)
        with patch.object(H3MaskedGuider, "inner_sample", observe):
            with self.assertRaisesRegex(RuntimeError, "masked continuation interruption"):
                self.fixture.run_cycles(3)
        self.assertIsNone(active[-1].mask_cache)
        self.assertEqual(active[-1].mask_cache_bytes, 0)
        self.assertNotIn("h3_continuation_clock", self.fixture.guider.model_patcher.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}))
        latent = self.fixture.latent()
        output = self.fixture.guider.sample(self.fixture.noise.generate_noise(latent), latent["samples"],
                                            self.fixture.sampler, self.fixture.sigmas, disable_pbar=True, seed=246)
        self.assertTrue(all(torch.isfinite(x).all() for x in output.tensors))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
