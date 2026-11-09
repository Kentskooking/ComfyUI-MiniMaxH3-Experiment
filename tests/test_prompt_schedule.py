from functools import partial
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation as continuation_tests
import test_masked_guider as harness
import torch

from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
from h3_guider_test.conditioning.prompt_schedule import (
    H3ContinuationPromptSchedule, SCHEDULE_KEY, prompt_index, select_prompts,
)
from h3_guider_test.sampling import continuation as c


class Clip:
    def __init__(self):
        self.calls = []

    def tokenize(self, text, images):
        return text, images

    def encode_from_tokens_scheduled(self, tokens):
        text, images = tokens
        self.calls.append((text, images))
        count = len(text.split()) + 2 * len(images)
        tags = torch.ones(count, dtype=torch.long)
        tags[:2 * len(images)] = 0
        return [[torch.full((1, count, 8), sum(map(ord, text)) / 100.), {"minimax_token_tags": tags}]]


class PromptScheduleTests(unittest.TestCase):
    def setUp(self):
        self.fixture = continuation_tests.ContinuationTests()
        self.fixture.setUp()
        self.conditions = [[x, {**metadata, "minimax_token_tags": torch.tensor([0, 0] + [1] * (x.shape[1] - 2))}]
                           for x, metadata in self.fixture.fixture.conditions]
        self.clip = Clip()
        self.node = H3ContinuationPromptSchedule()

    def branch(self, bank, texts, mode="per_cycle", **kwargs):
        return self.node.schedule([self.conditions[bank]], self.clip, texts, mode, **kwargs)[0][0]

    def guider(self, conditions, kind):
        node_id = {"regional": "RegionalAttentionGuider", "interaction": "RegionalInteractionGuider",
                   "predictions": "MaskedConditioningGuider", "embedding_overlap": "MaskedConditioningGuider"}[kind]
        node = harness.pack.NODE_CLASS_MAPPINGS["H3Experiments" + node_id]()
        model = self.fixture.patcher.clone()
        if kind == "regional":
            return node.get_guider(model, conditions, "frames", 64, 256)[0]
        if kind == "interaction":
            return node.get_guider(model, conditions, "frames", 64, .758, 256)[0]
        return node.get_guider(model, conditions, "frames", kind, .65, 256)[0]

    def test_distribution_and_hold_last(self):
        self.assertEqual([prompt_index(i, 8, 3, "per_cycle") for i in range(8)], [0, 1, 2, 2, 2, 2, 2, 2])
        self.assertEqual([prompt_index(i, 8, 3, "spread") for i in range(8)], [0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual([prompt_index(i, 4, 1, "spread") for i in range(4)], [0, 0, 0, 0])
        self.assertEqual([prompt_index(i, 2, 5, "spread") for i in range(2)], [0, 2])

    def test_blank_is_exact_bypass_and_repeated_prompts_encode_once(self):
        self.assertIs(self.node.schedule(self.conditions, self.clip, " \n---\n ")[0], self.conditions)
        self.assertFalse(self.clip.calls)
        branch = self.branch(0, "First paragraph.\nStill the same prompt.\n---\nNext.\n---\nNext.")
        self.assertEqual(len(self.clip.calls), 2)
        entries = branch[1][SCHEDULE_KEY]["entries"]
        self.assertEqual(len(entries), 3)
        self.assertIs(entries[1], entries[2])
        self.assertIn("\nStill the same prompt.", self.clip.calls[0][0])

    def test_text_only_retains_visual_prefix_guides_and_mask_without_mutating_input(self):
        branch = self.branch(0, "new action\n---\nvery different new action")
        selected, choices = select_prompts([branch, self.conditions[1]], 1, 3)
        self.assertEqual(choices, ["2", "original"])
        self.assertEqual(selected[0][0].shape, (1, 6, 8))
        torch.testing.assert_close(selected[0][0][:, :2], self.conditions[0][0][:, :2], rtol=0, atol=0)
        torch.testing.assert_close(selected[0][1]["minimax_token_tags"], torch.tensor([0, 0, 1, 1, 1, 1]))
        self.assertIs(selected[0][1]["minimax_keyframes"], self.conditions[0][1]["minimax_keyframes"])
        self.assertIs(selected[0][1]["mask"], self.conditions[0][1]["mask"])
        self.assertIs(selected[1][0], self.conditions[1][0])
        self.assertNotIn(SCHEDULE_KEY, self.conditions[0][1])
        self.assertNotIn(SCHEDULE_KEY, selected[0][1])

    def test_image_aware_encoding_uses_same_canvas_and_keeps_vae_anchors(self):
        first, last = torch.rand(1, 40, 80, 3), torch.rand(1, 80, 40, 3)
        branch = self.branch(0, "first prompt\n---\nsecond prompt", first_frame=first, last_frame=last)
        self.assertEqual(len(self.clip.calls), 2)
        for _, images in self.clip.calls:
            self.assertEqual([tuple(image.shape) for image in images], [(1, 64, 96, 3)] * 2)
        self.assertEqual(branch[0].shape[1], 6)  # full new encoding, not appended to the old image prefix
        self.assertIs(branch[1]["minimax_keyframes"], self.conditions[0][1]["minimax_keyframes"])

    def test_node_registration_and_combined_branch_error(self):
        self.assertIs(harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsContinuationPromptSchedule"], H3ContinuationPromptSchedule)
        with self.assertRaisesRegex(ValueError, "before Conditioning Combine"):
            self.node.schedule(self.conditions, self.clip, "a prompt")

    def manual_cycles(self, conditions, selections, kind):
        template = self.fixture.latent()
        sources = c.resize_source_masks([metadata for _, metadata in conditions], template["samples"].tensors[0], 56, "frames")
        history = None
        for cycle, choices in enumerate(selections):
            start = cycle * 17
            metadata = [x[1] for x in conditions] if cycle == 0 else c.window_sources(sources, start, 56, "frames", "loop")
            current = []
            for bank, choice in enumerate(choices):
                values = metadata[bank].copy()
                schedule = values.pop(SCHEDULE_KEY, None)
                embedding = conditions[bank][0]
                if choice is not None:
                    embedding, extra = schedule["entries"][choice]
                    values.update(extra)
                current.append([embedding, values])
            guider = self.guider(current, kind)
            target = c.carry_prefix(template, history, start, 56, 39) if cycle else template
            if cycle:
                guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "manual_clock",
                    partial(c.offset_positions, start_frame=start))
            noise = Noise_RandomNoise(246 + cycle)
            result = {"samples": guider.sample(noise.generate_noise(target), target["samples"], self.fixture.sampler,
                self.fixture.sigmas, denoise_mask=target.get("noise_mask"), disable_pbar=True, seed=noise.seed)}
            history = c.append_future(history, result, 39)[0] if cycle else result
        return history

    def assert_same(self, a, b):
        for actual, expected in zip(a["samples"].tensors, b["samples"].tensors):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_native_cycles_match_independent_prompt_runs_in_all_guider_modes(self):
        mask = torch.linspace(0, 1, 73)[:, None, None].expand(-1, 4, 6)
        for bank in range(2):
            self.conditions[bank][1]["mask"] = mask if bank == 0 else 1 - mask
        conditions = [self.branch(0, "a\n---\nb b b\n---\nc c"), self.branch(1, "d d\n---\ne e e e", "spread")]
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                expected = self.manual_cycles(conditions, [(0, 0), (1, 0), (2, 1)], kind)
                self.fixture.guider = self.guider(conditions, kind)
                original = self.fixture.guider.original_conds
                output, state, report = self.fixture.run_cycles(3)
                self.assert_same(output, expected)
                self.assertEqual(state["frames"], 90)
                self.assertIn("branch prompts 1=2, 2=1", report)
                self.assertIn("branch prompts 1=3, 2=2", report)
                self.assertIs(self.fixture.guider.original_conds, original)
                self.assertEqual(len(self.clip.calls), 5)  # never re-encode during sampling

    def test_constant_prompt_reuses_refinement_and_changed_prompt_invalidates_it(self):
        conditions = [self.branch(0, "a\n---\nb b b\n---\nb b b"), self.conditions[1]]
        self.fixture.guider = self.guider(conditions, "interaction")
        sessions = []
        enter = c.ContinuationPreparation.__enter__

        def record(session):
            sessions.append(session)
            return enter(session)

        with patch.object(c.ContinuationPreparation, "__enter__", record):
            output, _, report = self.fixture.run_cycles(3)
        self.assertEqual(sessions[0].refine_calls, 2)
        self.assertEqual(sessions[0].prepare_calls, 2)
        self.assertIsNone(sessions[0].refined)
        self.assertFalse(sessions[0].models)
        self.assertIn("branch prompts 1=3, 2=original", report)
        self.fixture.guider = self.guider([self.branch(0, "a"), self.conditions[1]], "interaction")
        constant, _, report = self.fixture.run_cycles(3)
        self.assertIn("text refinements 1", report)
        self.assertFalse(torch.equal(output["samples"].tensors[0], constant["samples"].tensors[0]))

    def test_spread_resume_uses_absolute_cycle_and_matches_full_run(self):
        conditions = [self.branch(0, "a\n---\nb b b", "spread"), self.branch(1, "d d\n---\ne e e", "per_cycle")]
        self.fixture.guider = self.guider(conditions, "interaction")
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, _, _ = self.fixture.run_cycles(4, save_checkpoints=True)
            saved = next(Path(directory).rglob("*_cycle0002.safetensors"))
            state = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, report = self.fixture.run_cycles(4, resume_state=state)
        self.assert_same(resumed, full)
        self.assertIn("Cycle 3:", report)
        self.assertIn("branch prompts 1=2, 2=2", report)

    def test_extra_models_use_updated_lengths_without_preparation_cache(self):
        conditions = [self.branch(0, "a\n---\nb b b"), self.conditions[1]]
        expected = self.manual_cycles(conditions, [(0, None), (1, None)], "interaction")
        self.fixture.guider = self.guider(conditions, "interaction")
        self.fixture.guider.model_patcher.additional_models["test_attachment"] = []
        actual, _, report = self.fixture.run_cycles(2)
        self.assert_same(actual, expected)
        self.assertIn("normal per-cycle preparation", report)

    def test_failure_after_prompt_change_releases_cache_and_leaves_original_usable(self):
        conditions = [self.branch(0, "a\n---\nb b b"), self.conditions[1]]
        self.fixture.guider = self.guider(conditions, "interaction")
        calls, sessions = [], []
        enter = c.ContinuationPreparation.__enter__

        def record(session):
            sessions.append(session)
            return enter(session)

        def fail(executor, *args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("scheduled cycle interruption")
            return executor(*args, **kwargs)

        self.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_schedule_failure", fail)
        with patch.object(c.ContinuationPreparation, "__enter__", record):
            with self.assertRaisesRegex(RuntimeError, "scheduled cycle interruption"):
                self.fixture.run_cycles(3)
        self.assertIsNone(sessions[0].refined)
        self.assertFalse(sessions[0].models)
        self.assertIsNone(self.fixture.base.current_patcher)
        original, _, _ = self.fixture.run_cycles(1)
        self.assertTrue(all(torch.isfinite(t).all() for t in original["samples"].tensors))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
