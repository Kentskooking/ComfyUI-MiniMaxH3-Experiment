import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_flow_continuation as flow_tests
import test_masked_guider as harness
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.nested_tensor
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import continuation as c


class ContinuationPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(c.folder_paths, "get_output_directory", return_value=str(self.root)))
        self.enterContext(patch.object(c.args, "disable_metadata", True))
        self.save = c.H3SaveContinuationState.PREPARE_CLASS_CLONE(None).execute

    def make_state(self, with_captures=True):
        frames = 56
        video = torch.randn(1, 24, video_latent_t(frames), 4, 6, dtype=torch.float32)
        audio = torch.randn(1, 32, 2, c.audio_tick(frames), dtype=torch.float32)
        state = {"latent": {"samples": comfy.nested_tensor.NestedTensor((video, audio))},
                 "frames": frames, "completed_cycles": 1, "window_frames": frames,
                 "context_frames": 5, "flow_continuation": True, "last_seed": 0}
        if with_captures:
            state["split_hires"] = {
                "capture_step": 5, "split_sigma": 0.8, "low_sigmas": [0.8, 0.0],
                "cycles": [{"video": torch.randn(1, 24, video_latent_t(frames), 4, 6, dtype=torch.float32),
                            "audio": torch.randn(1, 32, 2, c.audio_tick(frames), dtype=torch.float32),
                            "window_frames": frames, "start_frame": 0,
                            "closing": False, "opening_editable_a": 0}]}
        return state, video, audio

    def files(self):
        return set(self.root.rglob("*.safetensors"))

    def test_explicit_save_roundtrip_bit_exact(self):
        state, video, audio = self.make_state()
        cap_v = state["split_hires"]["cycles"][0]["video"].clone()
        cap_a = state["split_hires"]["cycles"][0]["audio"].clone()
        rel = c.save_state_with_captures(state, "test/explicit", {"private": True}, {"workflow": {}})
        with safe_open(str(c.output_path(rel)), framework="pt") as f:
            self.assertEqual(set(f.metadata()), {"format", "state"})
        loaded = c.H3LoadContinuationState().load(rel)[0]
        cyc = loaded["split_hires"]["cycles"][0]
        self.assertTrue(torch.equal(cyc["video"], cap_v))
        self.assertTrue(torch.equal(cyc["audio"], cap_a))
        self.assertEqual(cyc["window_frames"], 56)
        self.assertEqual(cyc["start_frame"], 0)
        self.assertFalse(cyc["closing"])
        self.assertEqual(loaded["split_hires"]["capture_step"], 5)
        self.assertEqual(loaded["split_hires"]["low_sigmas"], [0.8, 0.0])
        self.assertNotIn("split_hires_captures", loaded)
        v2, a2 = c.av_streams(loaded["latent"])
        self.assertTrue(torch.equal(v2, video))
        self.assertTrue(torch.equal(a2, audio))

    def test_automatic_checkpoint_behavior_unchanged(self):
        state, _, _ = self.make_state(with_captures=True)
        rel = c.save_state(state, "test/auto")
        with safe_open(str(c.output_path(rel)), framework="pt", device="cpu") as f:
            self.assertEqual(set(f.keys()), {"video", "audio"})
            meta = json.loads(f.metadata()["state"])
        self.assertNotIn("split_hires_captures", meta)
        self.assertNotIn("split_hires", meta)

    def test_backward_compat_old_checkpoint_loads(self):
        state, video, audio = self.make_state(with_captures=False)
        rel = c.save_state(state, "test/old")
        loaded = c.H3LoadContinuationState().load(rel)[0]
        self.assertNotIn("split_hires", loaded)
        self.assertNotIn(loaded["latent"]["samples"], c._LOADED_CAPTURES)
        self.assertNotIn("split_hires_captures", loaded)
        v2, a2 = c.av_streams(loaded["latent"])
        self.assertTrue(torch.equal(v2, video))
        self.assertTrue(torch.equal(a2, audio))

    def test_forward_compat_unpatched_loader(self):
        state, video, _ = self.make_state()
        rel = c.save_state_with_captures(state, "test/fwd")

        def upstream_load(path):
            with safe_open(str(path), framework="pt", device="cpu") as f:
                metadata = f.metadata() or {}
                st = json.loads(metadata["state"])
                st["latent"] = {"samples": comfy.nested_tensor.NestedTensor(
                    (f.get_tensor("video"), f.get_tensor("audio")))}
            return st

        loaded = upstream_load(c.output_path(rel))
        v2, _ = c.av_streams(loaded["latent"])
        self.assertTrue(torch.equal(v2, video))

    def test_save_node_requires_captures(self):
        state, _, _ = self.make_state(with_captures=False)
        with self.assertRaisesRegex(ValueError, "capture_split_step"):
            self.save(state, "test/nocap")
        self.assertFalse(self.files())

    def test_video_flow_skips_before_timeline_validation(self):
        state, _, _ = self.make_state()
        state.update(video_flow=True, frames=226, split_hires={"transitions": [{}]})
        for loop in (False, True):
            state["loop_closed"] = loop
            with self.subTest(loop=loop), self.assertLogs(level="WARNING"):
                result = self.save(state, "video/run")
                self.assertIn("Multi Video Flow", result.result[0])
                self.assertEqual(result.ui["text"], [result.result[0]])
        self.assertFalse((self.root / "video").exists())

    def test_incomplete_capture_sets_are_rejected(self):
        state, _, _ = self.make_state()
        state["split_hires"]["cycles"] *= 2
        with self.assertRaisesRegex(ValueError, "one split capture"):
            self.save(state, "test/bad")
        self.assertFalse(self.files())
        state["split_hires"]["cycles"].pop()
        rel = c.save_state_with_captures(state, "test/good")
        with safe_open(str(c.output_path(rel)), framework="pt") as f:
            metadata = f.metadata()
            tensors = {key: f.get_tensor(key) for key in f.keys() if key != "split_hires.0.audio"}
        save_file(tensors, str(self.root / "partial.safetensors"), metadata=metadata)
        with self.assertRaisesRegex(ValueError, "missing split tensors"):
            c.H3LoadContinuationState().load("partial.safetensors")
        info = json.loads(metadata["state"])
        info["split_hires_captures"]["cycles"] = []
        metadata["state"] = json.dumps(info)
        save_file(tensors, str(self.root / "empty.safetensors"), metadata=metadata)
        with self.assertRaisesRegex(ValueError, "one split capture"):
            c.H3LoadContinuationState().load("empty.safetensors")

    def test_saved_file_inside_output_directory(self):
        state, _, _ = self.make_state()
        rel = c.save_state_with_captures(state, "nested/deep/run")
        self.assertEqual(c.output_path(rel).parent, self.root.resolve() / "nested/deep")
        with self.assertRaisesRegex(ValueError, "output folder"):
            self.save(state, "../escape")
        self.assertEqual(len(self.files()), 1)

    def test_node_returns_report_containing_path(self):
        state, _, _ = self.make_state()
        result = self.save(state, "test/report")
        report = result.result[0]
        self.assertEqual(result.ui["text"], [report])
        self.assertIn("test/report_seed0_", report)
        self.assertIn(".safetensors", report)
        self.assertIn(" MB)", report)
        rel = report.split(" to ", 1)[1].rsplit(" (", 1)[0]
        loaded = c.H3LoadContinuationState().load(rel)[0]
        self.assertIn("split_hires", loaded)

    def test_registration_and_output_node_schema(self):
        node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsSaveContinuationState"]
        self.assertIs(node, c.H3SaveContinuationState)
        schema = node.define_schema()
        schema.finalize()
        schema.validate()
        info = schema.get_v1_info(node)
        self.assertTrue(node.OUTPUT_NODE)
        self.assertEqual(info.output, ["STRING"])
        self.assertEqual(info.output_name, ["report"])
        self.assertEqual(list(info.input["required"]), ["continuation_state", "filename_prefix"])
        self.assertEqual(info.input["required"]["continuation_state"][0], "H3_CONTINUATION_STATE")

    def test_pass_through_resume_skips_duplicate(self):
        state, _, _ = self.make_state()
        rel = c.save_state_with_captures(state, "test/orig")
        before_load = len(c._LOADED_CAPTURES)
        loaded = c.H3LoadContinuationState().load(rel)[0]
        passthrough = loaded.copy()
        before = self.files()
        report = self.save(passthrough, "test/dup").result[0]
        self.assertEqual(before, self.files(), "pass-through resume wrote a duplicate file")
        self.assertIn("not re-saved", report)
        self.assertEqual(len(c._LOADED_CAPTURES), before_load + 1)
        del loaded, passthrough
        self.assertEqual(len(c._LOADED_CAPTURES), before_load)

    def test_extension_after_load_still_saves(self):
        flow = flow_tests.FlowContinuationTests()
        flow.setUp()
        flow.noise.seed = 2**64 - 1
        inputs = flow.noise, flow.basic_guider(), flow.sigmas, flow.latent()
        _, first, _ = flow.node.sample(*inputs, cycles=1, capture_split_step=1)
        rel = c.save_state_with_captures(first, "test/first")
        loaded = c.H3LoadContinuationState().load(rel)[0]
        _, extended, _ = flow.node.sample(*inputs, cycles=2, capture_split_step=1, resume_state=loaded)
        self.assertEqual(extended["last_seed"], 0)
        report = self.save(extended, "test/ext").result[0]
        self.assertIn(f"test/ext_seed{flow.noise.seed}_", report)
        self.assertEqual(len(self.files()), 2)
        saved = next((self.root / "test").glob("ext_*.safetensors"))
        restored = c.H3LoadContinuationState().load(str(saved))[0]
        self.assertEqual(len(restored["split_hires"]["cycles"]), 2)
        for expected, actual in zip(extended["split_hires"]["cycles"], restored["split_hires"]["cycles"]):
            for stream in ("video", "audio"):
                self.assertTrue(torch.equal(expected[stream], actual[stream]))


if __name__ == "__main__":
    unittest.main()
