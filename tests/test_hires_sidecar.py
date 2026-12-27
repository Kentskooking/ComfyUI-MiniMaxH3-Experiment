import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_masked_guider as harness
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.nested_tensor
import folder_paths
from comfy.cli_args import args as cli_args
from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide, MiniMaxH3LatentUpscaleWithModel, video_latent_t

from h3_guider_test.latents import hires_sidecar as hs
from h3_guider_test.sampling.continuation import STATE_FORMAT, audio_tick

SaveNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsSaveHiresSidecar"]
LoadNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsLoadHiresSidecar"]
NestedTensor = comfy.nested_tensor.NestedTensor


class _StubVideoVAE:
    def encode(self, frames):
        h, w = frames.shape[1] // 16, frames.shape[2] // 16
        return torch.full((1, 24, 1, h, w), 0.25, dtype=torch.float32)


class HiresSidecarTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.output_dir = self.root / "output"
        self.input_dir = self.root / "input"
        self.output_dir.mkdir()
        self.input_dir.mkdir()
        self._patches = [
            patch.object(folder_paths, "get_output_directory", return_value=str(self.output_dir)),
            patch.object(folder_paths, "get_input_directory", return_value=str(self.input_dir)),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _latent(self, frames=22, width=64, height=96, video_val=0.5, audio_val=-0.25, dtype=torch.bfloat16):
        video = torch.full((1, 24, video_latent_t(frames), height // 16, width // 16), video_val, dtype=dtype)
        audio = torch.full((1, 32, 2, audio_tick(frames)), audio_val, dtype=dtype)
        return {"samples": NestedTensor((video, audio))}

    def _positive(self, seq=12, hidden=16, with_lowres_kf=True):
        cross = torch.linspace(-1.0, 1.0, seq * hidden, dtype=torch.bfloat16).reshape(1, seq, hidden)
        tags = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.long)
        pooled = torch.ones((1, 8), dtype=torch.float32)
        meta = {"minimax_token_tags": tags, "pooled_output": pooled}
        if with_lowres_kf:
            meta["minimax_keyframes"] = [
                {"resolved_frame_index": 0, "latent": torch.zeros((1, 24, 1, 6, 4), dtype=torch.float32)}
            ]
        return [[cross, meta]]

    def test_registration_and_v3_schema(self):
        self.assertIn("H3ExperimentsSaveHiresSidecar", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsLoadHiresSidecar", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsSaveHiresSidecar"],
            "H3 Save Hires Sidecar (Beta)",
        )
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsLoadHiresSidecar"],
            "H3 Load Hires Sidecar (Beta)",
        )

        save_schema = SaveNode.define_schema()
        save_v1 = save_schema.get_v1_info(SaveNode)
        self.assertTrue(save_schema.is_output_node)
        self.assertEqual(save_v1.output, ["LATENT", "STRING", "STRING"])
        self.assertEqual(save_v1.output_name, ["latent", "sidecar_path", "info"])

        load_schema = LoadNode.define_schema()
        load_v1 = load_schema.get_v1_info(LoadNode)
        self.assertEqual(
            load_v1.output,
            ["LATENT", "CONDITIONING", "SIGMAS", "FLOAT", "INT", "INT", "INT", "STRING"],
        )
        self.assertEqual(
            load_v1.output_name,
            ["latent", "positive", "pass2_sigmas", "split_sigma", "width", "height", "frames", "info"],
        )

    def test_round_trip_denoised_latent_qwen_cond_and_pass2_sigmas(self):
        latent = self._latent(frames=39, width=64, height=96, video_val=0.75, audio_val=-0.5)
        positive = self._positive(with_lowres_kf=True)
        pass2_sigmas = torch.tensor([0.814, 0.6316, 0.38, 0.16, 0.0], dtype=torch.float32)

        out_latent, rel_path, save_info = hs.save_hires_sidecar(
            latent,
            filename_prefix="h3_hires/test_clip",
            split_sigma=0.5,  # overridden by pass2_sigmas[0]
            positive=positive,
            pass2_sigmas=pass2_sigmas,
            seed=447604160544858,
            note="00188_step11",
            prompt={"1": {"class_type": "Dummy"}},
            extra_pnginfo={"workflow": {"nodes": []}},
        )

        self.assertIs(out_latent, latent)
        self.assertTrue(rel_path.endswith("_00001_.h3hires.safetensors"))
        self.assertIn("split_sigma=0.8140", save_info)
        self.assertIn("pass2_steps=4", save_info)
        self.assertIn("stripped: minimax_keyframes", save_info)

        # Verify dropdown lists the saved sidecar and validate_inputs accepts it.
        listed = hs.list_output_sidecars()
        self.assertEqual(listed, [rel_path])
        self.assertIs(LoadNode.validate_inputs(rel_path, ""), True)

        loaded = LoadNode.execute(rel_path, "")
        l_latent, l_pos, l_sigmas, l_split, l_w, l_h, l_f, l_info = loaded.result

        self.assertIsInstance(l_latent["samples"], NestedTensor)
        self.assertTrue(l_latent["samples"].is_nested)
        torch.testing.assert_close(l_latent["samples"].tensors[0], latent["samples"].tensors[0])
        torch.testing.assert_close(l_latent["samples"].tensors[1], latent["samples"].tensors[1])
        self.assertEqual((l_w, l_h, l_f), (64, 96, 39))
        self.assertAlmostEqual(l_split, 0.814, places=5)
        torch.testing.assert_close(l_sigmas, pass2_sigmas)
        self.assertEqual(len(l_pos), 1)
        torch.testing.assert_close(l_pos[0][0], positive[0][0])
        torch.testing.assert_close(l_pos[0][1]["minimax_token_tags"], positive[0][1]["minimax_token_tags"])
        torch.testing.assert_close(l_pos[0][1]["pooled_output"], positive[0][1]["pooled_output"])
        self.assertNotIn("minimax_keyframes", l_pos[0][1])
        self.assertIn("Qwen cond loaded (12 tok)", l_info)
        self.assertIn("note=00188_step11", l_info)

        # Feed loaded NestedTensor directly into native MiniMaxH3LatentUpscaleWithModel (same-size no-op)
        # and MiniMaxH3AddGuide at upscaled 128x192 resolution without reloading Qwen.
        up_noop = MiniMaxH3LatentUpscaleWithModel.execute(None, l_latent, 64, 96).result[0]
        self.assertTrue(up_noop["samples"].is_nested)

        upscaled_v = torch.zeros((1, 24, video_latent_t(39), 192 // 16, 128 // 16), dtype=torch.bfloat16)
        upscaled_latent = {"samples": NestedTensor((upscaled_v, l_latent["samples"].tensors[1]))}
        fullres_img = torch.rand((1, 256, 192, 3), dtype=torch.float32)
        anchored = MiniMaxH3AddGuide.execute(
            l_pos, upscaled_latent, frame_idx=0, vae=_StubVideoVAE(), image=fullres_img
        ).result[0]
        kfs = anchored[0][1]["minimax_keyframes"]
        self.assertEqual(len(kfs), 1)
        self.assertEqual(kfs[0]["resolved_frame_index"], 0)
        self.assertEqual(tuple(kfs[0]["latent"].shape), (1, 24, 1, 12, 8))

    def test_audio_latent_pairing_and_mismatch_rejection(self):
        mid_latent = self._latent(frames=22, video_val=0.4, audio_val=0.1)
        finished_latent = self._latent(frames=22, video_val=0.9, audio_val=0.8)

        paired_out, rel_path, _ = hs.save_hires_sidecar(
            mid_latent,
            filename_prefix="h3_hires/paired",
            split_sigma=0.814,
            audio_latent=finished_latent,
        )
        # Inputs stay unmutated; returned + saved latent pairs mid video with finished audio.
        self.assertTrue(mid_latent["samples"].tensors[1].eq(0.1).all())
        self.assertTrue(paired_out["samples"].tensors[0].eq(0.4).all())
        self.assertTrue(paired_out["samples"].tensors[1].eq(0.8).all())

        loaded = LoadNode.execute(hs.CHOOSE_SIDECAR, rel_path).result
        l_latent, l_pos, l_sigmas, l_split, *_ = loaded
        self.assertTrue(l_latent["samples"].tensors[0].eq(0.4).all())
        self.assertTrue(l_latent["samples"].tensors[1].eq(0.8).all())
        self.assertIsNone(l_pos)
        torch.testing.assert_close(l_sigmas, torch.tensor([0.814, 0.0], dtype=torch.float32))
        self.assertAlmostEqual(l_split, 0.814, places=5)

        wrong_audio_latent = self._latent(frames=39, video_val=0.9, audio_val=0.8)
        with self.assertRaisesRegex(ValueError, "audio_latent audio shape"):
            hs.save_hires_sidecar(mid_latent, audio_latent=wrong_audio_latent)

    def test_monotonic_numbering_and_newest_first_listing(self):
        latent = self._latent()
        _, rel1, _ = hs.save_hires_sidecar(latent, filename_prefix="h3_hires/seq")
        time.sleep(0.02)
        _, rel2, _ = hs.save_hires_sidecar(latent, filename_prefix="h3_hires/seq")
        self.assertTrue(rel1.endswith("_00001_.h3hires.safetensors"))
        self.assertTrue(rel2.endswith("_00002_.h3hires.safetensors"))
        self.assertEqual(hs.list_output_sidecars(), [rel2, rel1])

    def test_legacy_motion_context_and_continuation_formats_load_as_nested_tensor(self):
        latent = self._latent(frames=22, width=64, height=96, video_val=0.3, audio_val=-0.2)
        video, audio = latent["samples"].unbind()

        mc_path = self.output_dir / "legacy_mc.safetensors"
        save_file({"video": video, "audio": audio}, str(mc_path), metadata={"format": hs.MOTION_CONTEXT_FORMAT})
        l_latent, l_pos, l_sigmas, l_split, l_w, l_h, l_f, l_info = hs.load_hires_sidecar(mc_path)
        self.assertTrue(l_latent["samples"].is_nested)
        self.assertIsNone(l_pos)
        self.assertEqual(l_sigmas.numel(), 0)
        self.assertEqual(l_split, 0.0)
        self.assertEqual((l_w, l_h, l_f), (64, 96, 22))
        self.assertIn(hs.MOTION_CONTEXT_FORMAT, l_info)

        cont_path = self.output_dir / "legacy_cont.safetensors"
        save_file({"video": video, "audio": audio}, str(cont_path), metadata={"format": STATE_FORMAT})
        l_latent2, *_ = hs.load_hires_sidecar(cont_path)
        self.assertTrue(l_latent2["samples"].is_nested)

        bad_path = self.output_dir / "unknown.safetensors"
        save_file({"video": video, "audio": audio}, str(bad_path), metadata={"format": "other_v1"})
        with self.assertRaisesRegex(ValueError, "Unsupported H3 sidecar format"):
            hs.load_hires_sidecar(bad_path)

    def test_validation_fingerprint_and_path_containment(self):
        latent = self._latent()
        _, rel_path, _ = hs.save_hires_sidecar(latent, filename_prefix="h3_hires/fp")
        full_path = self.output_dir / rel_path

        # Linked sidecar_path (None during pre-execution validation) defers cleanly.
        self.assertIs(LoadNode.validate_inputs(hs.CHOOSE_SIDECAR, None), True)
        self.assertTrue(math.isnan(LoadNode.fingerprint_inputs(hs.CHOOSE_SIDECAR, None)))

        fp1 = LoadNode.fingerprint_inputs(hs.CHOOSE_SIDECAR, rel_path)
        self.assertTrue(all(isinstance(value, int) for value in fp1))
        os.utime(full_path, ns=(full_path.stat().st_atime_ns, full_path.stat().st_mtime_ns + 1_000_000))
        fp2 = LoadNode.fingerprint_inputs(hs.CHOOSE_SIDECAR, rel_path)
        self.assertNotEqual(fp1, fp2)

        # Path traversal and outside-folder writes/reads are rejected.
        with self.assertRaises(ValueError):
            hs.save_hires_sidecar(latent, filename_prefix="../escape")
        with self.assertRaises(ValueError):
            hs.resolve_sidecar_path(hs.CHOOSE_SIDECAR, "../escape.safetensors")
        with self.assertRaises(ValueError):
            hs.resolve_sidecar_path(hs.CHOOSE_SIDECAR, "h3_hires/bad.bin")
        with self.assertRaises(ValueError):
            hs.resolve_sidecar_path(hs.CHOOSE_SIDECAR, "h3_hires/ads:stream.safetensors")

        # Input folder annotated lookup works too.
        in_file = self.input_dir / "copied.h3hires.safetensors"
        in_file.write_bytes(full_path.read_bytes())
        resolved_in = hs.resolve_sidecar_path(hs.CHOOSE_SIDECAR, "copied.h3hires.safetensors [input]")
        self.assertEqual(resolved_in, in_file.resolve())

    def test_invalid_inputs_and_disable_metadata(self):
        latent = self._latent()
        with self.assertRaisesRegex(ValueError, "split_sigma"):
            hs.save_hires_sidecar(latent, split_sigma=1.5)
        with self.assertRaisesRegex(ValueError, "pass2_sigmas"):
            hs.save_hires_sidecar(latent, pass2_sigmas=torch.tensor([0.8]))
        with self.assertRaisesRegex(ValueError, "pass2_sigmas"):
            hs.save_hires_sidecar(latent, pass2_sigmas=torch.tensor([0.8, -0.1]))

        with patch.object(cli_args, "disable_metadata", True):
            _, rel_path, _ = hs.save_hires_sidecar(
                latent,
                filename_prefix="h3_hires/nometa",
                prompt={"1": {"class_type": "Dummy"}},
                extra_pnginfo={"workflow": {"nodes": []}},
            )
        with safe_open(str(self.output_dir / rel_path), framework="pt", device="cpu") as stored:
            meta = stored.metadata() or {}
            self.assertNotIn("prompt", meta)
            self.assertNotIn("workflow", meta)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
