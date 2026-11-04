import unittest
from unittest.mock import patch

import test_masked_guider as harness
import torch
import comfy.model_management
import comfy.samplers
import comfy.utils


class MaskedCacheTests(unittest.TestCase):
    def setUp(self):
        self.fixture = harness.GuiderTests()
        self.fixture.setUp()
        self.fixture.model.square_prediction = True

    def sample(self, conditions, budget, **kwargs):
        self.fixture.model.condition_values.clear()
        with patch.object(comfy.samplers, "get_area_and_mult", wraps=comfy.samplers.get_area_and_mult) as areas:
            output = self.fixture.run_sample(conditions, mask_cache_mb=budget, **kwargs)
        mask_builds = sum("mask" in call.args[0] for call in areas.call_args_list)
        self.assertIsNone(self.fixture.guider.mask_cache)
        self.assertEqual(self.fixture.guider.mask_cache_bytes, 0)
        return output, mask_builds, self.fixture.model.condition_values.copy()

    def test_reuse_preserves_moving_masks_audio_and_branch_evaluations(self):
        for mode in ("predictions", "embedding_overlap"):
            for count in (2, 5):
                for mix in (0., .65, 1.):
                    with self.subTest(mode=mode, branches=count, mix=mix):
                        masks = torch.linspace(0, 1, count * 22 * 2 * 4, device=harness.DEVICE).reshape(count, 22, 2, 4)
                        masks[..., -1] = 0
                        conditions = [self.fixture.cond(i + 1, mask, mask_strength=.5 + i)
                                      for i, mask in enumerate(masks)]
                        options = dict(blend_mode=mode, overlap_mix=mix, sigmas=(1., .75, .5, .25, 0.))
                        expected, old_builds, old_calls = self.sample(conditions, 0, **options)
                        actual, builds, calls = self.sample(conditions, 256, **options)
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, rtol=0, atol=0)
                        self.assertEqual(old_builds, count * 4)
                        self.assertEqual(builds, count)
                        self.assertEqual(calls, old_calls)

    def test_schedule_changes_refresh_cached_weights(self):
        mask = torch.ones((1, 2, 4), device=harness.DEVICE)
        conditions = [self.fixture.cond(2, mask, start_percent=0, end_percent=.25),
                      self.fixture.cond(6, mask, start_percent=.25, end_percent=1)]
        for mode in ("predictions", "embedding_overlap"):
            options = dict(blend_mode=mode, sigmas=(1., .9, .8, .6, .4, .2, 0.))
            expected, _, old_calls = self.sample(conditions, 0, **options)
            actual, builds, calls = self.sample(conditions, 256, **options)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(builds, 4)
            self.assertEqual(calls, old_calls)

    def test_insufficient_budget_recomputes_without_changing_output(self):
        mask = torch.full((1, 2, 4), .5, device=harness.DEVICE)
        conditions = [self.fixture.cond(2, mask), self.fixture.cond(6, mask)]
        with patch.object(comfy.model_management, "get_free_memory", return_value=3000) as free, patch.object(
                comfy.model_management, "minimum_inference_memory", return_value=1000):
            expected, _, _ = self.sample(conditions, 0, blend_mode="embedding_overlap")
            free.assert_not_called()
            for available in (3000, 500):
                free.return_value = available
                actual, builds, _ = self.sample(conditions, 256, blend_mode="embedding_overlap")
                self.assertEqual(builds, 4)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_sampling_error_releases_populated_cache(self):
        mask = torch.ones((1, 2, 4), device=harness.DEVICE)

        def interrupt(*args):
            self.assertGreater(self.fixture.guider.mask_cache_bytes, 0)
            raise RuntimeError("test interruption")

        with self.assertRaisesRegex(RuntimeError, "test interruption"):
            self.fixture.run_sample([self.fixture.cond(2, mask)], callback=interrupt)
        guider = self.fixture.guider
        self.assertIsNone(guider.mask_cache)
        self.assertEqual(guider.mask_cache_bytes, 0)
        self.assertEqual(guider.conds["positive"][0]["mask"].shape, mask.shape)

    def test_same_guider_rebuilds_for_next_sampling_call(self):
        mask = torch.zeros((1, 2, 4), device=harness.DEVICE)
        first = self.fixture.run_sample([self.fixture.cond(2, mask), self.fixture.cond(6, 1 - mask)])
        guider = self.fixture.guider
        guider.conds = {"positive": [c.copy() for c in guider.original_conds["positive"]]}
        guider.conds["positive"][0]["mask"].fill_(1)
        guider.conds["positive"][1]["mask"].fill_(0)
        output = guider.inner_sample(torch.full_like(self.fixture.latent, 10), self.fixture.latent,
                                     torch.device(harness.DEVICE), comfy.samplers.ksampler("euler"),
                                     torch.tensor([1., .5, 0.], device=harness.DEVICE), None, None, True, 123,
                                     latent_shapes=self.fixture.shapes)
        video, audio = comfy.utils.unpack_latents(output, self.fixture.shapes)
        torch.testing.assert_close(first[0], torch.full_like(video, 36))
        torch.testing.assert_close(video, torch.full_like(video, 4))
        torch.testing.assert_close(audio, first[1])
        self.assertIsNone(guider.mask_cache)

    def test_optional_input_preserves_old_widget_order(self):
        schema = harness.GuiderNode.INPUT_TYPES()
        self.assertEqual(list(schema["required"]), ["model", "conditioning", "mask_space"])
        self.assertEqual(list(schema["optional"]), ["blend_mode", "overlap_mix", "mask_cache_mb"])
        self.assertEqual(schema["optional"]["mask_cache_mb"][1]["default"], 256)
        self.assertEqual(schema["optional"]["mask_cache_mb"][1]["max"], 8192)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
