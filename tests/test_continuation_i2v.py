from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_prompt_schedule as schedule_tests
import test_masked_guider as harness
import torch

from comfy_api.latest import _io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
from h3_guider_test.conditioning.continuation_i2v import H3ContinuationI2VSchedule
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts
from h3_guider_test.sampling import continuation as c


class ImageClip(schedule_tests.Clip):
    def encode_from_tokens_scheduled(self, tokens):
        result = super().encode_from_tokens_scheduled(tokens)
        for index, image in enumerate(tokens[1]):
            result[0][0][:, index * 2:index * 2 + 2].add_(image.mean())
        return result


class VAE:
    def __init__(self):
        self.calls = []

    def encode(self, image):
        self.calls.append(image)
        return image.new_full((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16), image.mean().item())


class ContinuationI2VTests(unittest.TestCase):
    def setUp(self):
        self.clip, self.vae = ImageClip(), VAE()
        self.a = torch.full((1, 40, 80, 3), .2)
        self.b = torch.full((1, 80, 40, 3), .7)
        self.c = torch.full((1, 32, 32, 3), .9)

    def schedule(self, count, **fields):
        return H3ContinuationI2VSchedule.execute(self.clip, 96, 64, 56, "per_cycle", "none", 1.,
            {"cycles": str(count), **fields}, vae=self.vae).result

    def test_single_cycle_matches_native_i2v_and_latent_exactly(self):
        positive, latent, count = self.schedule(1, prompt_1="camera turns", first_frame_1=self.a, last_frame_1=self.b)
        expected, target = MiniMaxH3ImageToVideo.execute(ImageClip(), VAE(), "camera turns", 96, 64, 56,
            first_frame=self.a, last_frame=self.b).result
        torch.testing.assert_close(positive[0][0], expected[0][0], rtol=0, atol=0)
        for actual, reference in zip(latent["samples"].tensors, target["samples"].tensors):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        for actual, reference in zip(positive[0][1]["minimax_keyframes"], expected[0][1]["minimax_keyframes"]):
            self.assertEqual(actual["resolved_frame_index"], reference["resolved_frame_index"])
            torch.testing.assert_close(actual["latent"], reference["latent"], rtol=0, atol=0)
        self.assertEqual(count, 1)

    def test_new_cycle_images_change_visual_tokens_without_new_vae_anchors(self):
        positive, _, count = self.schedule(3, prompt_1="same motion", first_frame_1=self.a,
            last_frame_1=self.b, first_frame_2=self.c, last_frame_2=self.a)
        entries = positive[0][1][SCHEDULE_KEY]["entries"]
        self.assertEqual(count, 3)
        self.assertEqual(len(self.vae.calls), 2)
        self.assertEqual(len(self.clip.calls), 2)
        self.assertFalse(torch.equal(entries[0][0], entries[1][0]))
        self.assertIs(entries[1], entries[2])
        anchors = positive[0][1]["minimax_keyframes"]
        self.assertEqual([a["resolved_frame_index"] for a in anchors], [0, 55])
        selected, _ = select_prompts(positive, 2, 3)
        self.assertIs(selected[0][1]["minimax_keyframes"], anchors)
        self.assertNotIn("minimax_refs", selected[0][1])

    def test_blank_prompt_and_image_pair_hold_and_new_pair_replaces_both(self):
        positive, _, _ = self.schedule(4, prompt_1="first motion", first_frame_1=self.a, last_frame_1=self.b,
            prompt_2="new motion", prompt_3=" ", first_frame_3=self.c, prompt_4="new motion")
        self.assertEqual([p for p, _ in self.clip.calls], ["first motion", "new motion", "new motion"])
        self.assertEqual([len(images) for _, images in self.clip.calls], [2, 2, 1])
        self.assertEqual([tuple(im.shape) for _, images in self.clip.calls for im in images], [(1, 64, 96, 3)] * 5)
        entries = positive[0][1][SCHEDULE_KEY]["entries"]
        self.assertIs(entries[2], entries[3])

    def test_text_only_start_can_add_visual_context_later_without_vae(self):
        positive, latent, count = H3ContinuationI2VSchedule.execute(self.clip, 96, 64, 56, "per_cycle", "none", 1.,
            {"cycles": "2", "prompt_1": "a landscape", "first_frame_2": self.a}).result
        self.assertEqual(count, 2)
        self.assertNotIn("minimax_keyframes", positive[0][1])
        self.assertEqual([len(images) for _, images in self.clip.calls], [0, 1])
        self.assertEqual(c.frame_count(latent["samples"].tensors[0]), 56)
        with self.assertRaisesRegex(ValueError, "video VAE"):
            H3ContinuationI2VSchedule.execute(self.clip, 96, 64, 56, "per_cycle", "none", 1.,
                {"cycles": "1", "first_frame_1": self.a})

    def test_text_overlap_preserves_each_cycles_distinct_visual_prefix(self):
        positive, _, _ = H3ContinuationI2VSchedule.execute(self.clip, 96, 64, 56, "per_cycle", "token_overlap", 1.,
            {"cycles": "2", "prompt_1": "one two three four five six", "first_frame_1": self.a,
             "prompt_2": "seven eight nine ten eleven twelve", "first_frame_2": self.b}, vae=self.vae).result
        original = positive[0][1][SCHEDULE_KEY]["entries"]
        prepared = prepare_prompt_blends([positive[0][1]], 2, 56, 39)[0][SCHEDULE_KEY]
        for source, blended in zip(original, prepared["cycle_entries"]):
            torch.testing.assert_close(source[0][:, :2], blended[0][:, :2], rtol=0, atol=0)
        self.assertFalse(torch.equal(original[0][0][:, :2], original[1][0][:, :2]))
        self.assertEqual(len(self.vae.calls), 1)

    def test_native_cycles_match_manual_selection_for_all_guiders(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        conditions = []
        for bank in range(2):
            positive, _, _ = self.schedule(3, prompt_1="a moving scene", first_frame_1=self.a,
                prompt_2="a different scene moving", first_frame_2=self.b, last_frame_2=self.c,
                prompt_3="new perspective", first_frame_3=self.c)
            positive[0][1]["mask"] = fixture.conditions[bank][1]["mask"]
            conditions.append(positive[0])
        for mode in ["regional", "interaction", "predictions", "embedding_overlap"]:
            with self.subTest(mode=mode):
                expected = fixture.manual_cycles(conditions, [(0, 0), (1, 1), (2, 2)], mode)
                fixture.fixture.guider = fixture.guider(conditions, mode)
                calls = len(self.clip.calls)
                actual, _, report = fixture.fixture.run_cycles(3)
                fixture.assert_same(actual, expected)
                self.assertEqual(len(self.clip.calls), calls)
                self.assertIn("branch prompts 1=3, 2=3", report)

    def test_resume_keeps_visual_schedule_and_original_anchors(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.schedule(3, prompt_1="moving scene", first_frame_1=self.a,
            first_frame_2=self.b, last_frame_2=self.c, prompt_3="new view")
        positive[0][1]["mask"] = fixture.conditions[0][1]["mask"]
        conditions = [positive[0], fixture.conditions[1]]
        fixture.fixture.guider = fixture.guider(conditions, "interaction")
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, _, _ = fixture.fixture.run_cycles(3, save_checkpoints=True)
            saved = next(Path(directory).rglob("*_cycle0001.safetensors"))
            state = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=state)
        fixture.assert_same(resumed, full)

    def test_dynamic_schema_and_registration_leave_old_node_intact(self):
        cls = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsContinuationI2VSchedule"]
        info = cls.GET_NODE_INFO_V1()
        options = info["input"]["required"]["cycles"][1]["options"]
        self.assertEqual([option["key"] for option in options], [str(i) for i in range(1, 11)])
        for count, option in enumerate(options, 1):
            self.assertEqual(len(option["inputs"]["required"]), count)
            self.assertEqual(len(option["inputs"]["optional"]), count * 2)
        self.assertEqual(info["output"], ["CONDITIONING", "LATENT", "INT"])
        old = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsContinuationPromptSchedule"]
        self.assertEqual(old.RETURN_TYPES, ("CONDITIONING",))

    def test_flat_api_inputs_follow_native_dynamic_dispatch(self):
        inputs = {"clip": self.clip, "vae": self.vae, "width": 96, "height": 64,
                  "length": 56, "distribution": "per_cycle", "blend_mode": "none",
                  "blend_strength": 1., "cycles": "2", "cycles.prompt_1": "camera turns",
                  "cycles.prompt_2": "camera rises", "cycles.first_frame_1": self.a,
                  "cycles.last_frame_2": self.b}
        _, _, data = _io.get_finalized_class_inputs(H3ContinuationI2VSchedule.INPUT_TYPES(), inputs)
        nested = _io.build_nested_inputs(inputs, data)
        positive, latent, count = H3ContinuationI2VSchedule.EXECUTE_NORMALIZED(**nested).result
        self.assertEqual(count, 2)
        self.assertEqual([text for text, _ in self.clip.calls], ["camera turns", "camera rises"])
        self.assertEqual(len(self.vae.calls), 1)
        self.assertEqual(len(positive[0][1][SCHEDULE_KEY]["entries"]), 2)
        self.assertEqual(c.frame_count(latent["samples"].tensors[0]), 56)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
