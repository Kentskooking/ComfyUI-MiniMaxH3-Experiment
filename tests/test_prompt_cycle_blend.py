from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation_i2v as image_tests
import test_prompt_schedule as schedule_tests
import torch

from comfy.patcher_extension import WrappersMP
from h3_guider_test.conditioning.continuation_i2v import H3ContinuationI2VSchedule
from h3_guider_test.conditioning.prompt_schedule import (
    SCHEDULE_KEY, blend_cycle_prompts, cycle_blend_weights, prepare_prompt_blends, select_prompts,
)
from h3_guider_test.sampling import continuation as c


class PromptCycleBlendTests(unittest.TestCase):
    @staticmethod
    def entry(text, visual=(), dtype=torch.float32):
        return [torch.tensor([*visual, *text], dtype=dtype).reshape(1, -1, 1),
                {"minimax_token_tags": torch.tensor([0] * len(visual) + [1] * len(text)), "pooled_output": None}]

    def test_two_prompts_three_cycles_mix_whole_text_with_soft_endpoints(self):
        entries = [self.entry([0, 0]), self.entry([6, 6])]
        result, weights = blend_cycle_prompts(entries, 3, "spread", 1)
        torch.testing.assert_close(torch.cat([entry[0] for entry in result]).squeeze(-1),
                                   torch.tensor([[1., 1.], [3., 3.], [5., 5.]]))
        for plan, expected in zip(weights, (1 / 6, 1 / 2, 5 / 6)):
            self.assertAlmostEqual(dict(plan)[1], expected)
        self.assertEqual(entries[0][0].sum(), 0)
        self.assertEqual(entries[1][0].sum(), 12)

    def test_three_prompts_seven_cycles_follow_adjacent_pairs(self):
        result, weights = blend_cycle_prompts([self.entry([value]) for value in (0, 6, 12)], 7, "spread", 1)
        torch.testing.assert_close(torch.cat([entry[0] for entry in result]).flatten(),
                                   torch.tensor([6 / 7, 18 / 7, 30 / 7, 6, 54 / 7, 66 / 7, 78 / 7]))
        self.assertEqual([set(dict(plan)) for plan in weights],
                         [{0, 1}, {0, 1}, {0, 1}, {1}, {1, 2}, {1, 2}, {1, 2}])

    def test_weights_normalize_for_arbitrary_counts_and_strengths(self):
        for count in range(1, 11):
            for cycles in (1, 2, 3, 7, 20):
                for strength in (0., .25, 1.):
                    for cycle in range(cycles):
                        weights = cycle_blend_weights(cycle, cycles, count, "spread", strength)
                        self.assertAlmostEqual(sum(weight for _, weight in weights), 1)
                        self.assertTrue(all(0 <= index < count and 0 < weight <= 1 for index, weight in weights))

    def test_short_text_padding_does_not_mix_or_replace_visual_prefixes(self):
        entries = [self.entry([0, 6], [100]), self.entry([12, 18, 24], [200, 201])]
        result, _ = blend_cycle_prompts(entries, 3, "spread", 1)
        torch.testing.assert_close(result[1][0].flatten(), torch.tensor([100., 6., 12., 12.]))
        torch.testing.assert_close(result[2][0][:, :2], entries[1][0][:, :2], rtol=0, atol=0)
        torch.testing.assert_close(result[1][1]["minimax_token_tags"], torch.tensor([0, 1, 1, 1]))
        torch.testing.assert_close(result[2][1]["minimax_token_tags"], torch.tensor([0, 0, 1, 1, 1]))
        self.assertEqual(result[1][0].untyped_storage().nbytes(), result[1][0].numel() * result[1][0].element_size())

    def test_strength_constant_and_per_cycle_paths(self):
        entries = [self.entry([0]), self.entry([6])]
        result, _ = blend_cycle_prompts(entries, 3, "spread", .5)
        torch.testing.assert_close(torch.cat([entry[0] for entry in result]).flatten(), torch.tensor([.5, 1.5, 5.5]))
        for distribution in ("spread", "per_cycle"):
            one, _ = blend_cycle_prompts(entries, 1, distribution, 1)
            self.assertIs(one[0], entries[0])
            constant, _ = blend_cycle_prompts([entries[0], entries[0]], 5, distribution, 1)
            self.assertTrue(all(entry is entries[0] for entry in constant))
        held, _ = blend_cycle_prompts(entries, 3, "per_cycle", 1)
        for actual, expected in zip(held, [entries[0], entries[1], entries[1]]):
            self.assertIs(actual, expected)

    def test_dtype_and_zero_strength_exact_bypass(self):
        entries = [self.entry([0, 0], dtype=torch.bfloat16), self.entry([6, 6], dtype=torch.bfloat16)]
        result, _ = blend_cycle_prompts(entries, 3, "spread", 1)
        self.assertTrue(all(entry[0].dtype == torch.bfloat16 for entry in result))
        source = {SCHEDULE_KEY: {"entries": entries, "distribution": "spread", "blend_mode": "cycle_blend", "blend_strength": 0}}
        self.assertIs(prepare_prompt_blends([source], 3, 107, 39)[0], source)

    def test_plan_depends_on_sampler_cycles_not_window_overlap(self):
        entries = [self.entry([0, 0]), self.entry([6, 6])]
        guides = [{"latent": torch.ones(1)}]
        mask = torch.ones(3, 2, 2)
        source = {"mask": mask, "minimax_keyframes": guides, SCHEDULE_KEY: {
            "entries": entries, "distribution": "spread", "blend_mode": "cycle_blend", "blend_strength": 1.}}
        a = prepare_prompt_blends([source], 3, 107, 39)[0]
        b = prepare_prompt_blends([source], 3, 141, 22)[0]
        for cycle in range(3):
            selected, report = select_prompts([[entries[0][0], a]], cycle, 3)
            torch.testing.assert_close(selected[0][0], b[SCHEDULE_KEY]["cycle_entries"][cycle][0], rtol=0, atol=0)
            self.assertIs(selected[0][1]["minimax_keyframes"], guides)
            self.assertIs(selected[0][1]["mask"], mask)
            self.assertIn("text blend", report[0])
        self.assertIn("1:50.0%+2:50.0%; visual 1", select_prompts([[entries[0][0], a]], 1, 3)[1][0])
        self.assertNotIn("cycle_entries", source[SCHEDULE_KEY])

    def scheduled_conditions(self, fixture):
        clip, vae = image_tests.ImageClip(), image_tests.VAE()
        conditions = []
        for bank in range(2):
            positive, _, _ = H3ContinuationI2VSchedule.execute(clip, 96, 64, 56, "spread", "cycle_blend", 1.,
                {"cycles": "2", "prompt_1": "first scene moving", "first_frame_1": torch.full((1, 32, 32, 3), .2 + bank / 10),
                 "prompt_2": "another scene with new movement", "first_frame_2": torch.full((1, 32, 32, 3), .8),
                 "last_frame_2": torch.full((1, 32, 32, 3), .9)}, vae=vae).result
            positive[0][1]["mask"] = fixture.conditions[bank][1]["mask"]
            conditions.append(positive[0])
        return conditions, clip, vae

    def test_all_guiders_match_precomputed_cycles_without_more_inference_or_encoding(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        conditions, clip, vae = self.scheduled_conditions(fixture)
        prepared = prepare_prompt_blends([entry[1] for entry in conditions], 3, 56, 39)
        expected_conditions = [[embedding, {**metadata, SCHEDULE_KEY: {
            "entries": metadata[SCHEDULE_KEY]["cycle_entries"], "distribution": "per_cycle"}}]
            for (embedding, _), metadata in zip(conditions, prepared)]
        calls = []

        def observe(executor, *args, **kwargs):
            calls.append(1)
            return executor(*args, **kwargs)

        fixture.fixture.patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "cycle_blend_calls", observe)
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
                fixture.assert_same(actual, expected)
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(len(clip.calls), encodings)
                self.assertEqual(len(vae.calls), vae_calls)
                self.assertIn("text blend 1:50.0%+2:50.0%", report)

    def test_resume_rebuilds_the_same_cycle_blends(self):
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


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
