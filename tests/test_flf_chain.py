from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation_i2v as image_tests
import test_masked_guider as harness
import test_prompt_schedule as schedule_tests
import torch

from comfy_api.latest import _io
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
from h3_guider_test.conditioning.flf_chain import H3FLFContinuationSchedule
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts
from h3_guider_test.sampling import continuation as c


class FLFChainTests(unittest.TestCase):
    def setUp(self):
        self.clip, self.vae = image_tests.ImageClip(), image_tests.VAE()
        self.images = [torch.rand(1, 40, 80, 3), torch.rand(1, 80, 40, 3), torch.rand(1, 32, 32, 3)]

    def chain(self, images=None, length=56):
        images = self.images if images is None else images
        fields = {"image_count": str(len(images)),
                  "images": {f"image_{i + 1}": image for i, image in enumerate(images)}}
        fields.update({f"prompt_{i + 1}": f"motion {i + 1}" for i in range(len(images) - 1)})
        return H3FLFContinuationSchedule.execute(self.clip, self.vae, 96, 64, length, fields).result

    def test_first_transition_matches_native_flf(self):
        positive, latent, count = self.chain(self.images[:2])
        expected, target = MiniMaxH3ImageToVideo.execute(image_tests.ImageClip(), image_tests.VAE(),
            "motion 1", 96, 64, 56, first_frame=self.images[0], last_frame=self.images[1]).result
        self.assertEqual(count, 1)
        torch.testing.assert_close(positive[0][0], expected[0][0], rtol=0, atol=0)
        for actual, reference in zip(positive[0][1]["minimax_keyframes"], expected[0][1]["minimax_keyframes"]):
            self.assertEqual(actual["resolved_frame_index"], reference["resolved_frame_index"])
            torch.testing.assert_close(actual["latent"], reference["latent"], rtol=0, atol=0)
        for actual, reference in zip(latent["samples"].tensors, target["samples"].tensors):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_shared_image_encodes_once_and_reuses_identical_crop_and_anchor(self):
        positive, _, count = self.chain()
        entries = positive[0][1][SCHEDULE_KEY]["entries"]
        self.assertEqual(count, 2)
        self.assertEqual(len(self.vae.calls), 3)
        self.assertEqual([text for text, _ in self.clip.calls], ["motion 1", "motion 2"])
        self.assertIs(self.clip.calls[0][1][1], self.clip.calls[1][1][0])
        self.assertIs(entries[0][1]["minimax_keyframes"][1]["latent"], entries[1][1]["minimax_keyframes"][0]["latent"])
        self.assertEqual([len(e[1]["minimax_keyframes"]) for e in entries], [2, 2])

    def test_anchor_positions_follow_actual_window_and_context_without_mutation(self):
        positive, _, _ = self.chain()
        original = positive[0][1]
        for window, context in ((73, 39), (107, 39), (209, 90)):
            with self.subTest(window=window, context=context):
                source = prepare_prompt_blends([original], 2, window, context)[0]
                first, _ = select_prompts([[positive[0][0], source]], 0, 2)
                second, report = select_prompts([[positive[0][0], source]], 1, 2)
                self.assertEqual([a["resolved_frame_index"] for a in first[0][1]["minimax_keyframes"]], [0, window - 1])
                self.assertEqual([a["resolved_frame_index"] for a in second[0][1]["minimax_keyframes"]],
                                 [window - 1, 2 * window - context - 1])
                self.assertIn("FLF anchors", report[0])
                self.assertEqual(len(second[0][1]["minimax_keyframes"]), 2)
        self.assertNotIn("cycle_entries", original[SCHEDULE_KEY])
        self.assertEqual([a["resolved_frame_index"] for a in original["minimax_keyframes"]], [0, 55])

    def test_flat_dynamic_schema_dispatch_and_numeric_order_above_nine(self):
        count = 12
        cls = H3FLFContinuationSchedule
        inputs = {"clip": self.clip, "vae": self.vae, "width": 96, "height": 64,
                  "length": 56, "image_count": str(count)}
        for i in reversed(range(1, count + 1)):
            inputs[f"image_count.images.image_{i}"] = torch.full((1, 32, 32, 3), i / 100)
            if i < count:
                inputs[f"image_count.prompt_{i}"] = f"transition {i}"
        _, _, data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), inputs)
        result, latent, cycles = cls.EXECUTE_NORMALIZED(**_io.build_nested_inputs(inputs, data)).result
        self.assertEqual(cycles, count - 1)
        self.assertEqual([text for text, _ in self.clip.calls], [f"transition {i}" for i in range(1, count)])
        self.assertAlmostEqual(self.clip.calls[-1][1][0].mean().item(), .11, places=2)
        self.assertAlmostEqual(self.clip.calls[-1][1][1].mean().item(), .12, places=2)
        self.assertEqual(len(result[0][1][SCHEDULE_KEY]["entries"]), count - 1)
        self.assertEqual(c.frame_count(latent["samples"].tensors[0]), 56)
        self.assertIs(harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsFLFContinuationSchedule"], cls)

    def test_real_sampler_matches_independent_flf_runs_with_absolute_anchors(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain()
        other, _, _ = H3FLFContinuationSchedule.execute(image_tests.ImageClip(), image_tests.VAE(),
            96, 64, 56, {"image_count": "3", "images": {f"image_{i + 1}": image
                for i, image in enumerate(reversed(self.images))}, "prompt_1": "other one", "prompt_2": "other two"}).result
        conditions = [positive[0], other[0]]
        prepared = prepare_prompt_blends([metadata for _, metadata in conditions], 2, 56, 39)
        manual = [[embedding, metadata.copy()] for (embedding, _), metadata in zip(conditions, prepared)]
        for entry in manual:
            entry[1][SCHEDULE_KEY] = {**entry[1][SCHEDULE_KEY], "entries": entry[1][SCHEDULE_KEY]["cycle_entries"]}
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                expected = fixture.manual_cycles(manual, [(0, 0), (1, 1)], kind)
                fixture.fixture.guider = fixture.guider(conditions, kind)
                actual, state, report = fixture.fixture.run_cycles(2)
                fixture.assert_same(actual, expected)
                self.assertEqual(state["frames"], 73)
                self.assertIn("2 [FLF anchors 55, 72]", report)
        self.assertEqual(len(self.vae.calls), 3)
        self.assertEqual(len(self.clip.calls), 2)

    def test_single_branch_real_sampler_resume_and_prefix_preservation(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain([*self.images, self.images[0]])
        fixture.fixture.guider = fixture.guider(positive, "interaction")
        seen = []

        def observe(executor, x, timestep, context, transformer_options, **kwargs):
            seen.append(tuple(anchor["resolved_frame_index"] for anchor in kwargs["minimax_payload"]["keyframes"]))
            return executor(x, timestep, context, transformer_options, **kwargs)

        fixture.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_flf", observe)
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True)
            saved = next(Path(directory).rglob("*_cycle0001.safetensors"))
            initial = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=initial)
        fixture.assert_same(full, resumed)
        self.assertEqual(seen[:6], [(0, 55)] * 2 + [(55, 72)] * 2 + [(72, 89)] * 2)
        for first, total in zip(initial["latent"]["samples"].tensors, full["samples"].tensors):
            prefix = total[:, :, :first.shape[2]] if first.ndim == 5 else total[..., :first.shape[-1]]
            torch.testing.assert_close(first, prefix, rtol=0, atol=0)
        self.assertEqual(state["frames"], 90)
        self.assertIn("3 [FLF anchors 72, 89]", report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
