"""Round-trip tests for explicit split_hires capture persistence (issue #2 design),
including the duplicate-save skip on unchanged (pass-through) resumes.

Covers Kent's conditions:
  - automatic checkpoint behavior unchanged (save_state writes only video/audio)
  - explicit H3 Save Continuation State node writes captures into one file
  - H3 Load Continuation State restores them, backward compatible
  - unpatched loaders tolerate the new files
  - files stay inside the output directory
  - the node's output is a report string containing the saved path
  - pass-through resume of a loaded state SKIPS the duplicate write
  - extension after a load still saves (new latent object)
Run with the pack's harness: python tests/run_tests.py (unittest discovery).
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_masked_guider as harness  # noqa: F401  (sets up sys.path + h3_guider_test alias)
import torch
from safetensors import safe_open

import comfy.nested_tensor
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import continuation as c


class ContinuationPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = patch.object(c.folder_paths, "get_output_directory", return_value=self.tmp.name)
        self.meta = patch.object(c.args, "disable_metadata", True)
        self.out.start()
        self.meta.start()
        self.addCleanup(self.out.stop)
        self.addCleanup(self.meta.stop)
        c._LOADED_LATENTS.clear()  # registry is process-global; isolate each test

    def make_state(self, with_captures=True, frames=56):
        video = torch.randn(1, 24, video_latent_t(frames), 4, 6, dtype=torch.float32)
        audio = torch.randn(1, 32, 2, c.audio_tick(frames), dtype=torch.float32)
        state = {"latent": {"samples": comfy.nested_tensor.NestedTensor((video, audio))},
                 "frames": frames, "completed_cycles": 1, "window_frames": frames,
                 "context_frames": 5, "flow_continuation": True}
        if with_captures:
            state["split_hires"] = {
                "capture_step": 5, "split_sigma": 0.8, "low_sigmas": [0.8, 0.0],
                "cycles": [{"video": torch.randn(1, 24, video_latent_t(frames), 4, 6, dtype=torch.float32),
                            "audio": torch.randn(1, 32, 2, c.audio_tick(frames), dtype=torch.float32),
                            "window_frames": frames, "start_frame": 0,
                            "closing": False, "opening_editable_a": 0}]}
        return state, video, audio

    def files(self):
        return set(Path(self.tmp.name).rglob("*.safetensors"))

    def test_explicit_save_roundtrip_bit_exact(self):
        state, video, audio = self.make_state()
        cap_v = state["split_hires"]["cycles"][0]["video"].clone()
        cap_a = state["split_hires"]["cycles"][0]["audio"].clone()
        rel = c.save_state_with_captures(state, "test/explicit")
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
        rel = c.save_state(state, "test/auto")  # upstream automatic path, state HAS captures
        with safe_open(str(c.output_path(rel)), framework="pt", device="cpu") as f:
            self.assertEqual(set(f.keys()), {"video", "audio"})
            meta = json.loads(f.metadata()["state"])
        self.assertNotIn("split_hires_captures", meta)
        self.assertNotIn("split_hires", meta)

    def test_backward_compat_old_checkpoint_loads(self):
        state, video, audio = self.make_state(with_captures=False)
        rel = c.save_state(state, "test/old")  # upstream format, no captures anywhere
        loaded = c.H3LoadContinuationState().load(rel)[0]
        self.assertNotIn("split_hires", loaded)
        self.assertNotIn("split_hires_captures", loaded)
        v2, a2 = c.av_streams(loaded["latent"])
        self.assertTrue(torch.equal(v2, video))
        self.assertTrue(torch.equal(a2, audio))

    def test_forward_compat_unpatched_loader(self):
        state, video, _ = self.make_state()
        rel = c.save_state_with_captures(state, "test/fwd")

        def upstream_load(path):  # verbatim upstream load body, no capture handling
            with safe_open(str(path), framework="pt", device="cpu") as f:
                metadata = f.metadata() or {}
                st = json.loads(metadata["state"])
                st["latent"] = {"samples": comfy.nested_tensor.NestedTensor(
                    (f.get_tensor("video"), f.get_tensor("audio")))}
            return st

        loaded = upstream_load(c.output_path(rel))  # must not crash
        v2, _ = c.av_streams(loaded["latent"])
        self.assertTrue(torch.equal(v2, video))

    def test_save_node_requires_captures(self):
        state, _, _ = self.make_state(with_captures=False)
        with self.assertRaises(ValueError) as ctx:
            c.H3SaveContinuationState().save(state, "test/nocap")
        self.assertIn("capture_split_step", str(ctx.exception))

    def test_saved_file_inside_output_directory(self):
        state, _, _ = self.make_state()
        rel = c.save_state_with_captures(state, "nested/deep/run")
        resolved = str(c.output_path(rel))
        self.assertTrue(resolved.startswith(self.tmp.name), resolved)

    def test_node_returns_report_containing_path(self):
        state, _, _ = self.make_state()
        report = c.H3SaveContinuationState().save(state, "test/report")[0]
        self.assertTrue(report.startswith("Saved state + 1 split capture(s) to "), report)
        self.assertIn(".safetensors", report)
        self.assertIn(" MB)", report)
        rel = report.split(" to ", 1)[1].rsplit(" (", 1)[0]
        loaded = c.H3LoadContinuationState().load(rel)[0]
        self.assertIn("split_hires", loaded)

    def test_output_node_flag_set(self):
        # ComfyUI prunes dangling non-output nodes from execution; a save node
        # must declare OUTPUT_NODE so adding it to the graph actually saves.
        self.assertTrue(getattr(c.H3SaveContinuationState, "OUTPUT_NODE", False))

    def test_pass_through_resume_skips_duplicate(self):
        state, _, _ = self.make_state()
        rel = c.save_state_with_captures(state, "test/orig")
        loaded = c.H3LoadContinuationState().load(rel)[0]  # registers the loaded latent
        passthrough = loaded.copy()  # exactly what the sampler returns on a zero-cycle resume
        self.assertIs(passthrough["latent"]["samples"], loaded["latent"]["samples"])
        before = self.files()
        report = c.H3SaveContinuationState().save(passthrough, "test/dup")[0]
        self.assertEqual(before, self.files(), "pass-through resume wrote a duplicate file")
        self.assertIn("not re-saved", report)

    def test_extension_after_load_still_saves(self):
        state, _, _ = self.make_state()
        rel = c.save_state_with_captures(state, "test/orig_ext")
        c.H3LoadContinuationState().load(rel)[0]  # registers the loaded latent
        extended, _, _ = self.make_state(frames=107)  # new latent object = new generation
        extended["completed_cycles"] = 2
        extended["window_frames"] = 56  # 56 + (2-1)*(56-5) = 107 = frames, validates
        before = self.files()
        report = c.H3SaveContinuationState().save(extended, "test/ext")[0]
        self.assertTrue(report.startswith("Saved state"), report)
        self.assertEqual(len(self.files()), len(before) + 1)


if __name__ == "__main__":
    unittest.main()
