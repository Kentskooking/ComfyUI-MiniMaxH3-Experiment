from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation_i2v as image_tests
import test_prompt_cycle_blend as text_tests
import test_prompt_schedule as schedule_tests
import torch

from comfy.patcher_extension import WrappersMP
from h3_guider_test.conditioning.continuation_i2v import H3ContinuationI2VSchedule
from h3_guider_test.conditioning.prompt_schedule import (
    SCHEDULE_KEY, blend_cycle_images, prepare_prompt_blends, select_prompts,
)
from h3_guider_test.sampling import continuation as c


class ImageCycleBlendTests(unittest.TestCase):
    entry = staticmethod(text_tests.PromptCycleBlendTests.entry)

    def source(self, entries, **settings):
        return {SCHEDULE_KEY: {"entries": entries, "distribution": "spread", "blend_mode": "cycle_blend",
                              "blend_strength": 1., "image_blend": True, "image_blend_strength": 1., **settings}}

    def test_text_and_images_share_soft_endpoint_weights_without_mutating_inputs(self):
        entries = [self.entry([0, 0], [60, 60]), self.entry([6, 6], [120, 120])]
        source = self.source(entries)
        source["minimax_keyframes"] = [{"latent": torch.ones(1)}]
        source["mask"] = torch.ones(3, 2, 2)
        prepared = prepare_prompt_blends([source], 3, 107, 39)[0]
        schedule = prepared[SCHEDULE_KEY]
        self.assertEqual(schedule["cycle_weights"], schedule["image_cycle_weights"])
        for cycle, (visual, text) in enumerate(((70, 1), (90, 3), (110, 5))):
            selected, report = select_prompts([[entries[0][0], prepared]], cycle, 3)
            torch.testing.assert_close(selected[0][0].flatten(), torch.tensor([visual, visual, text, text], dtype=torch.float32))
            self.assertIs(selected[0][1]["minimax_keyframes"], source["minimax_keyframes"])
            self.assertIs(selected[0][1]["mask"], source["mask"])
            self.assertIn("image blend", report[0])
        self.assertEqual(entries[0][0].flatten().tolist(), [60, 60, 0, 0])
        self.assertEqual(entries[1][0].flatten().tolist(), [120, 120, 6, 6])
        self.assertNotIn("cycle_entries", source[SCHEDULE_KEY])

    def test_strengths_are_independent_and_image_only_blend_preserves_text(self):
        entries = [self.entry([0, 2], [0]), self.entry([6, 8, 10], [60])]
        for mode, strength in (("none", 1.), ("cycle_blend", 0.)):
            schedule = prepare_prompt_blends([self.source(entries, blend_mode=mode, blend_strength=strength,
                                             image_blend_strength=.5)], 3, 107, 39)[0][SCHEDULE_KEY]
            self.assertNotIn("cycle_weights", schedule)
            for cycle, (visual, original) in enumerate(((5, 0), (15, 0), (55, 1))):
                context = schedule["cycle_entries"][cycle][0]
                self.assertAlmostEqual(context[0, 0, 0].item(), visual)
                torch.testing.assert_close(context[:, 1:], entries[original][0][:, 1:], rtol=0, atol=0)
        schedule = prepare_prompt_blends([self.source(entries, blend_strength=.5)], 3, 107, 39)[0][SCHEDULE_KEY]
        self.assertAlmostEqual(schedule["cycle_entries"][1][0][0, 0, 0].item(), 30.)
        self.assertAlmostEqual(schedule["cycle_entries"][1][0][0, 1, 0].item(), 1.5)

    def test_image_off_and_zero_strength_preserve_legacy_text_results_exactly(self):
        entries = [self.entry([0, 2, 4, 6], [0]), self.entry([6, 8, 10], [60, 61])]
        for mode in ("none", "cycle_blend", "token_overlap"):
            original = self.source(entries, blend_mode=mode, image_blend=False)
            expected = prepare_prompt_blends([original], 3, 107, 39)[0]
            source = self.source(entries, blend_mode=mode, image_blend_strength=0.)
            actual = prepare_prompt_blends([source], 3, 107, 39)[0]
            if mode == "none":
                self.assertIs(actual, source)
            for cycle in range(3):
                a, report_a = select_prompts([[entries[0][0], actual]], cycle, 3)
                b, report_b = select_prompts([[entries[0][0], expected]], cycle, 3)
                torch.testing.assert_close(a[0][0], b[0][0], rtol=0, atol=0)
                self.assertEqual(report_a, report_b)

    def test_image_blend_composes_with_token_overlap_without_changing_its_text(self):
        entries = [self.entry([0, 2, 4, 6, 8], [0]), self.entry([6, 8, 10, 12], [60])]
        expected = prepare_prompt_blends([self.source(entries, blend_mode="token_overlap", image_blend=False)], 3, 107, 39)[0]
        actual = prepare_prompt_blends([self.source(entries, blend_mode="token_overlap")], 3, 107, 39)[0]
        for a, b in zip(actual[SCHEDULE_KEY]["cycle_entries"], expected[SCHEDULE_KEY]["cycle_entries"]):
            torch.testing.assert_close(a[0][:, 1:], b[0][:, 1:], rtol=0, atol=0)
        _, report = select_prompts([[entries[0][0], actual]], 1, 3)
        self.assertIn("token overlap", report[0])
        self.assertIn("image blend 1:50.0%+2:50.0%", report[0])

    def test_layout_checks_only_contributing_entries_and_preserves_labels_tags_dtype(self):
        entries = [self.entry([1, 2], [0, 0, 0, 0], torch.bfloat16),
                   self.entry([3, 4], [60, 60, 60, 60], torch.bfloat16)]
        for entry in entries:
            entry[1]["minimax_token_tags"] = torch.tensor([1, 0, 1, 0, 1, 1])
        result, _ = blend_cycle_images(entries, [entries[0]] * 2 + [entries[1]], 3, "spread", 1.)
        torch.testing.assert_close(result[1][0].flatten(), torch.tensor([30, 30, 30, 30, 1, 2], dtype=torch.bfloat16))
        self.assertEqual(result[1][0].dtype, torch.bfloat16)
        torch.testing.assert_close(result[1][1]["minimax_token_tags"], entries[0][1]["minimax_token_tags"], rtol=0, atol=0)
        self.assertEqual(result[1][0].untyped_storage().nbytes(), result[1][0].numel() * result[1][0].element_size())
        incompatible = self.entry([1], [9])
        with self.assertRaisesRegex(ValueError, "entries 1 and 2"):
            prepare_prompt_blends([self.source([entries[0], incompatible])], 3, 107, 39)
        for distribution in ("spread", "per_cycle"):
            prepare_prompt_blends([self.source([entries[0], incompatible], distribution=distribution)], 1, 107, 39)
        # Two cycles over five entries use entries 2 and 4, not incompatible entry 1.
        source = self.source([incompatible, entries[0], entries[0], entries[1], entries[1]], blend_mode="none")
        selected = prepare_prompt_blends([source], 2, 107, 39)[0][SCHEDULE_KEY]["cycle_entries"]
        torch.testing.assert_close(selected[0][0][:, :4], entries[0][0][:, :4].to(selected[0][0]), rtol=0, atol=0)
        self.assertEqual(selected[0][0].shape[1], 5)

    def test_constant_no_image_and_per_cycle_paths_retain_objects(self):
        entry = self.entry([1, 2], [3, 4])
        result, _ = blend_cycle_images([entry, entry], [entry] * 5, 5, "spread", 1.)
        self.assertTrue(all(item is entry for item in result))
        entries = [self.entry([1]), self.entry([6])]
        selected = [entries[0], entries[0], entries[1]]
        result, _ = blend_cycle_images(entries, selected, 3, "spread", 1.)
        self.assertTrue(all(a is b for a, b in zip(result, selected)))
        entries = [entry, self.entry([7], [6])]
        selected = [entries[0], entries[1], entries[1]]
        result, _ = blend_cycle_images(entries, selected, 3, "per_cycle", 1.)
        self.assertTrue(all(a is b for a, b in zip(result, selected)))

    def scheduled_conditions(self, fixture):
        clip, vae = image_tests.ImageClip(), image_tests.VAE()
        conditions = []
        for bank in range(2):
            positive, _, _ = H3ContinuationI2VSchedule.execute(clip, 96, 64, 56, "spread", "cycle_blend", 1.,
                {"cycles": "2", "prompt_1": "first scene moving", "first_frame_1": torch.full((1, 32, 32, 3), .2 + bank / 10),
                 "prompt_2": "another scene moving", "first_frame_2": torch.full((1, 32, 32, 3), .8)},
                vae=vae, image_blend=True, image_blend_strength=1.).result
            positive[0][1]["mask"] = fixture.conditions[bank][1]["mask"]
            conditions.append(positive[0])
        self.assertEqual(len(vae.calls), 2)
        return conditions, clip, vae

    def test_all_guiders_match_explicit_mixed_embeddings_without_more_model_or_encoder_calls(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        conditions, clip, vae = self.scheduled_conditions(fixture)
        expected_conditions = []
        for embedding, metadata in conditions:
            a, b = metadata[SCHEDULE_KEY]["entries"]
            # ImageClip emits equal text lengths here; mix the whole encoded context directly.
            self.assertEqual(a[0].shape, b[0].shape)
            entries = [[torch.lerp(a[0], b[0], weight), a[1]] for weight in (1 / 6, 1 / 2, 5 / 6)]
            expected_conditions.append([embedding, {**metadata, SCHEDULE_KEY: {"entries": entries, "distribution": "per_cycle"}}])
        calls = []

        def observe(executor, *args, **kwargs):
            calls.append(1)
            return executor(*args, **kwargs)

        fixture.fixture.patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "image_blend_calls", observe)
        encodings, vae_calls = len(clip.calls), len(vae.calls)
        for mode in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(mode=mode):
                calls.clear()
                expected = fixture.manual_cycles(expected_conditions, [(0, 0), (1, 1), (2, 2)], mode)
                expected_calls = len(calls)
                calls.clear()
                fixture.fixture.guider = fixture.guider(conditions, mode)
                with patch.object(c, "prepare_prompt_blends", wraps=prepare_prompt_blends) as prepare:
                    actual, _, report = fixture.fixture.run_cycles(3)
                for a, b in zip(actual["samples"].tensors, expected["samples"].tensors):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(len(clip.calls), encodings)
                self.assertEqual(len(vae.calls), vae_calls)
                self.assertIn("image blend 1:50.0%+2:50.0%", report)

    def test_resume_rebuilds_same_visual_blends(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        conditions, _, _ = self.scheduled_conditions(fixture)
        fixture.fixture.guider = fixture.guider(conditions, "interaction")
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, _, _ = fixture.fixture.run_cycles(3, save_checkpoints=True)
            saved = next(Path(directory).rglob("*_cycle0001.safetensors"))
            state = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=state)
        fixture.assert_same(resumed, full)

    def test_new_controls_are_optional_and_default_to_off_for_saved_workflows(self):
        info = H3ContinuationI2VSchedule.GET_NODE_INFO_V1()
        self.assertFalse(info["input"]["optional"]["image_blend"][1]["default"])
        self.assertEqual(info["input"]["optional"]["image_blend_strength"][1]["default"], 1.)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
