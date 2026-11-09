from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_prompt_schedule as schedule_tests
import torch

from comfy.patcher_extension import WrappersMP
from h3_guider_test.conditioning.prompt_schedule import (
    SCHEDULE_KEY, blend_prompt_tokens, prepare_prompt_blends, select_prompts,
)
from h3_guider_test.sampling import continuation as c


class PromptTokenOverlapTests(unittest.TestCase):
    @staticmethod
    def entry(values, prefix=()):
        context = torch.tensor([*prefix, *values], dtype=torch.float32).reshape(1, -1, 1)
        return [context, {"minimax_token_tags": torch.tensor([0] * len(prefix) + [1] * len(values)),
                          "pooled_output": None}]

    def test_literal_tail_head_crossfade_and_identical_overlapping_windows(self):
        entries = [self.entry(range(start, start + 6)) for start in (0, 10, 20)]
        mixed, overlap, length = blend_prompt_tokens(entries, 1 / 3, 1)
        self.assertEqual((overlap, length), (2, 6))
        expected = ([0, 1, 2, 3, 6, 9], [6, 9, 12, 13, 16, 19], [16, 19, 22, 23, 24, 25])
        for (actual, _), values in zip(mixed, expected):
            torch.testing.assert_close(actual.flatten(), torch.tensor(values, dtype=torch.float32))
            self.assertEqual(actual.untyped_storage().nbytes(), actual.numel() * actual.element_size())
        for left, right in zip(mixed, mixed[1:]):
            torch.testing.assert_close(left[0][:, -2:], right[0][:, :2], rtol=0, atol=0)
        torch.testing.assert_close(entries[0][0].flatten(), torch.arange(6, dtype=torch.float32), rtol=0, atol=0)

    def test_image_prefixes_are_kept_and_short_text_is_padded(self):
        entries = [self.entry([1, 2, 3], [100, 101]), self.entry([10, 20, 30, 40, 50, 60], [200, 201])]
        mixed, overlap, length = blend_prompt_tokens(entries, 1 / 3, 1)
        self.assertEqual((overlap, length), (2, 6))
        for original, result in zip(entries, mixed):
            torch.testing.assert_close(result[0][:, :2], original[0][:, :2], rtol=0, atol=0)
            self.assertEqual(result[0].shape, (1, 8, 1))
            torch.testing.assert_close(result[1]["minimax_token_tags"], torch.tensor([0, 0, 1, 1, 1, 1, 1, 1]))
        torch.testing.assert_close(mixed[0][0][0, 2:6, 0], torch.tensor([1., 2., 3., 0.]))
        torch.testing.assert_close(mixed[0][0][:, -2:], mixed[1][0][:, 2:4], rtol=0, atol=0)

    def test_strength_zero_and_single_prompt_are_exact_bypasses(self):
        entries = [self.entry(range(6)), self.entry(range(10, 16))]
        self.assertIs(blend_prompt_tokens(entries, .5, 0)[0], entries)
        single = entries[:1]
        self.assertIs(blend_prompt_tokens(single, .5, 1)[0], single)
        full, _, _ = blend_prompt_tokens(entries, 1 / 3, 1)
        half, _, _ = blend_prompt_tokens(entries, 1 / 3, .5)
        for original, entire, partial in zip(entries, full, half):
            torch.testing.assert_close(partial[0], (original[0] + entire[0]) / 2)

    def test_large_context_normalizes_three_way_overlaps_without_nan(self):
        entries = [self.entry([float(index)] * 12) for index in range(5)]
        mixed, overlap, length = blend_prompt_tokens(entries, 39 / 56, 1)
        self.assertEqual((overlap, length), (8, 12))
        for left, right in zip(mixed, mixed[1:]):
            self.assertTrue(torch.isfinite(left[0]).all())
            self.assertTrue(((left[0] >= 0) & (left[0] <= 4)).all())
            torch.testing.assert_close(left[0][:, -overlap:], right[0][:, :overlap], rtol=0, atol=0)

    def setUp(self):
        self.fixture = schedule_tests.PromptScheduleTests()
        self.fixture.setUp()

    def branch(self, bank, texts, distribution="per_cycle", strength=1.):
        return self.fixture.branch(bank, texts, distribution, blend_mode="token_overlap", blend_strength=strength)

    def test_distribution_reuses_held_windows_and_ignores_unscheduled_prompts(self):
        branch = self.branch(0, "a a a a a a\n---\nb b b b b b\n---\nc c c c c c")
        source = branch[1]
        prepared = prepare_prompt_blends([source], 2, 107, 39)[0]
        schedule = prepared[SCHEDULE_KEY]
        self.assertEqual(schedule["token_overlap"], 2)
        self.assertEqual(len(schedule["cycle_entries"]), 2)
        ab, _, _ = blend_prompt_tokens(source[SCHEDULE_KEY]["entries"][:2], 39 / 107, 1)
        torch.testing.assert_close(schedule["cycle_entries"][1][0], ab[1][0], rtol=0, atol=0)
        self.assertNotIn("cycle_entries", source[SCHEDULE_KEY])
        source = self.branch(0, "a a a a a a\n---\nb b b b b b", "spread")[1]
        prepared = prepare_prompt_blends([source], 5, 107, 39)[0]
        entries = prepared[SCHEDULE_KEY]["cycle_entries"]
        self.assertIs(entries[0], entries[1])
        self.assertIs(entries[1], entries[2])
        self.assertIs(entries[3], entries[4])
        _, choices = select_prompts([[branch[0], prepared]], 3, 5)
        self.assertEqual(choices, ["2 [token overlap 2/6]"])

    def test_repeated_same_prompt_and_unblended_branches_stay_unchanged(self):
        branch = self.branch(0, "a a a\n---\na a a")
        unscheduled = self.fixture.conditions[1][1]
        prepared = prepare_prompt_blends([branch[1], unscheduled], 5, 107, 39)
        self.assertIs(prepared[1], unscheduled)
        for entry in prepared[0][SCHEDULE_KEY]["cycle_entries"]:
            self.assertIs(entry[0], branch[0])
        self.assertEqual(prepared[0][SCHEDULE_KEY]["token_overlap"], 0)

    def test_all_guider_modes_match_precomputed_contexts_without_extra_model_calls(self):
        conditions = [self.branch(0, "a a a\n---\nb b b b b\n---\nc c c c"), self.fixture.conditions[1]]
        sources = prepare_prompt_blends([entry[1] for entry in conditions], 3, 56, 39)
        expected_conditions = [[embedding, {**metadata, SCHEDULE_KEY: {
            "entries": metadata[SCHEDULE_KEY]["cycle_entries"], "distribution": "per_cycle"}}]
            if SCHEDULE_KEY in metadata else [embedding, metadata]
            for (embedding, _), metadata in zip(conditions, sources)]
        calls = []

        def observe(executor, *args, **kwargs):
            calls.append(1)
            return executor(*args, **kwargs)

        self.fixture.fixture.patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_token_blend_calls", observe)
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                calls.clear()
                expected = self.fixture.manual_cycles(expected_conditions, [(0, None), (1, None), (2, None)], kind)
                expected_calls = len(calls)
                calls.clear()
                self.fixture.fixture.guider = self.fixture.guider(conditions, kind)
                with patch.object(c, "prepare_prompt_blends", wraps=prepare_prompt_blends) as prepare:
                    actual, _, report = self.fixture.fixture.run_cycles(3)
                self.fixture.assert_same(actual, expected)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(len(calls), expected_calls)
                self.assertIn("token overlap", report)
                self.assertIn("2=original", report)

    def test_checkpoint_resume_rebuilds_same_full_plan(self):
        conditions = [self.branch(0, "a a a\n---\nb b b b b\n---\nc c c c"), self.fixture.conditions[1]]
        self.fixture.fixture.guider = self.fixture.guider(conditions, "interaction")
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, _, _ = self.fixture.fixture.run_cycles(3, save_checkpoints=True)
            path = next(Path(directory).rglob("*_cycle0001.safetensors"))
            state = c.H3LoadContinuationState().load(str(path))[0]
            resumed, _, _ = self.fixture.fixture.run_cycles(3, resume_state=state)
        self.fixture.assert_same(resumed, full)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
