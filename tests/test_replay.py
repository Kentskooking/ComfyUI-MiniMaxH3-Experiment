import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_masked_guider as harness
from test_selective_lora import tiny_h3_model, make_lora_state_dict, write_lora_file
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.ops
import comfy.samplers
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import BasicGuider, Guider_DualCFG, Noise_RandomNoise
import folder_paths
from h3_guider_test.sampling import replay as r
from h3_guider_test.sampling import replay_bundle as bundle
from h3_guider_test.sampling import replay_observer as observer
from h3_guider_test.sampling.selective_lora import load_selective_adapter, apply_selective_lora, DEFAULT_RECIPE_JSON
from h3_guider_test.sampling.modality_lora import correction_factors


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output_patch = patch.object(folder_paths, "get_output_directory", return_value=str(self.root))
        self.output_patch.start()
        self.lora_paths = folder_paths.folder_names_and_paths["loras"][0][:]
        folder_paths.folder_names_and_paths["loras"][0].insert(0, str(self.root))
        self.base = tiny_h3_model(num_layers=2, token_refiner_num_layers=1)
        self.model = ModelPatcher(self.base, torch.device("cpu"), torch.device("cpu"))
        self.lora = "test_replay.safetensors"
        write_lora_file(self.root / self.lora, make_lora_state_dict(self.base, rank=2, scale=.15))
        self.latent = {"samples": comfy.nested_tensor.NestedTensor([
            torch.zeros(1, 24, 2, 4, 6), torch.zeros(1, 32, 2, 3)])}
        self.sigmas = torch.tensor([1., .6, .3, 0.])
        self.positive = [[torch.randn(1, 3, 8), {}]]

    def tearDown(self):
        comfy.model_management.unload_all_models()
        folder_paths.folder_names_and_paths["loras"][0][:] = self.lora_paths
        self.output_patch.stop()
        gc.collect()
        self.temp.cleanup()

    def guider(self):
        guider = comfy.samplers.CFGGuider(self.model)
        guider.set_conds(self.positive, [])
        guider.set_cfg(1.)
        return guider

    def capture(self, **kwargs):
        return r.H3ReplayCapture.execute(Noise_RandomNoise(101), self.guider(), self.sigmas,
            self.latent, self.lora, output_prefix="capture", **kwargs)

    def probe(self, capture_path, **kwargs):
        return r.H3ReplayProbe.execute(self.model, capture_path, output_prefix="probe", **kwargs)

    def test_capture_matches_native_and_every_suffix_replays(self):
        adapters = load_selective_adapter(self.model, self.lora)
        native_model, _ = apply_selective_lora(self.model, adapters, DEFAULT_RECIPE_JSON)
        native = self.guider()
        native.model_patcher, native.model_options = native_model, native_model.model_options
        expected = native.sample(Noise_RandomNoise(101).generate_noise(self.latent), self.latent["samples"],
            comfy.samplers.ksampler("euler"), self.sigmas, seed=101, disable_pbar=True)
        captured = self.capture()
        output, capture_path, _ = captured
        self.assertTrue(capture_path.startswith("capture_"))
        self.assertTrue((self.root / capture_path).is_file())
        self.assertEqual(captured.ui["h3_replay"][0]["capture_path"], capture_path)
        self.assertTrue(r.comparison(output["samples"], expected, 0, 0)["bit_equal"])
        for step in range(3):
            source = capture_path if step else str(self.root / capture_path)
            probed = self.probe(source, step=step, mode="verify", observe_modules="none", atol=0, rtol=0)
            result, path, raw = probed
            self.assertEqual(probed.ui["h3_replay"][0]["report_path"], path)
            report = json.loads(raw)
            self.assertTrue(path.startswith("probe_"))
            self.assertEqual(json.loads((self.root / path).read_text()), report)
            self.assertEqual(report["capture"], capture_path)
            self.assertTrue(report["baseline_equivalence"]["bit_equal"])
            self.assertTrue(report["continuation_equivalence"]["bit_equal"])
        self.assertFalse(self.model.patches)
        self.assertFalse(self.model.injections)

    def test_file_errors_do_not_return_or_record_absolute_paths(self):
        with self.assertRaises(FileNotFoundError) as missing:
            bundle.read_manifest("missing/manifest.json")
        self.assertNotIn(str(self.root), str(missing.exception))
        with patch.object(bundle, "save_file", side_effect=PermissionError(13, "Access denied", str(self.root))):
            with self.assertRaises(PermissionError) as denied:
                self.capture()
        self.assertNotIn(str(self.root), str(denied.exception))
        manifest = json.loads(next(self.root.glob("capture_*/manifest.json")).read_text())
        self.assertEqual(manifest["error"], "PermissionError")

    def test_comfy_interruption_cleans_staging_and_marks_capture_incomplete(self):
        cancelled = comfy.model_management.InterruptProcessingException
        with patch.object(bundle, "save_file", side_effect=cancelled):
            with self.assertRaises(cancelled):
                self.capture()
        manifest = json.loads(next(self.root.glob("capture_*/manifest.json")).read_text())
        self.assertEqual(manifest["state"], "failed")
        self.assertEqual(manifest["error"], cancelled.__name__)
        self.assertFalse(list(self.root.rglob(".h3-*")))

    def test_observer_is_identity_and_maps_use_native_nonsquare_grid(self):
        _, capture_path, _ = self.capture()
        mask = torch.zeros(1, 16, 24)
        mask[..., :12] = 1
        result, path, raw = self.probe(capture_path, step=1, observe_modules="all", target_mask=mask, preserve_mask=1-mask)
        report = json.loads(raw)
        self.assertTrue(report["baseline_equivalence"]["passed"])
        records = report["observations"]
        main = [row for row in records if row["map_key"]]
        self.assertEqual(len(main), 8)
        self.assertTrue(all(row["grid"] == [2, 2, 3] for row in main))
        self.assertTrue(all(0 < row["target_coverage"] < 1 for row in main))
        self.assertTrue(all(row["target_unit_delta_rms"] is not None for row in main))
        refiner = [row for row in records if row["module"].startswith("diffusion_model.token_refiner")]
        self.assertEqual(len(refiner), 4)
        self.assertTrue(all(row["phase"] == "conditioning" and row["map_key"] is None for row in refiner))
        for row in main:
            maps = bundle.read_tensor_file(Path(path).parent, row["maps_file"], report["files"])
            self.assertEqual(tuple(maps[row["map_key"]].shape), (2, 2, 3))
        self.assertFalse(self.model.injections)
        self.assertFalse(self.base.diffusion_model.blocks[0].mlp.fc2.comfy_force_forward)
        self.assertNotIn("forward", self.base.diffusion_model.blocks[0].mlp.__dict__)

    def test_i2v_restore_masked_prediction_and_intervention(self):
        self.positive[0][1] = {"minimax_keyframes": [{"resolved_frame_index": 0,
            "latent": torch.randn(1, 24, 1, 4, 6)}], "minimax_token_tags": torch.ones(3, dtype=torch.long)}
        self.latent["noise_mask"] = comfy.nested_tensor.NestedTensor([
            torch.tensor([0., 1.]).reshape(1, 1, 2, 1, 1).expand(1, 1, 2, 4, 6), torch.ones(1, 1, 2, 3)])
        _, capture_path, _ = self.capture()
        _, _, raw = self.probe(capture_path, step=1, mode="verify", observe_modules="all")
        self.assertTrue(json.loads(raw)["continuation_equivalence"]["passed"])
        recipe = {"version": 1, "default_multiplier": 1., "overrides": {"diffusion_model.blocks.0.attn.qkv_proj": 0.}}
        _, _, raw = self.probe(capture_path, step=1, recipe_json=json.dumps(recipe), observe_modules="main",
            target_mask=torch.ones(5, 8, 12), preserve_mask=torch.zeros(5, 8, 12))
        report = json.loads(raw)
        self.assertGreater(report["prediction_change"]["global_video_rms"], 0)
        self.assertIsNone(report["prediction_change"]["preserve_rms"])
        self.assertTrue(report["baseline_equivalence"]["passed"])
        self.assertFalse(self.model.patches)

    def test_failure_releases_hooks_and_rejects_changed_baseline(self):
        _, capture_path, _ = self.capture()
        with self.assertRaisesRegex(ValueError, "memory limit"):
            self.probe(capture_path, observe_modules="all", max_observation_mb=.00001)
        self.assertFalse(self.base.diffusion_model.blocks[0].mlp.fc2.comfy_force_forward)
        self.assertNotIn("forward", self.base.diffusion_model.blocks[0].mlp.__dict__)
        # A tampered reference with a refreshed checksum must still fail numerical verification.
        directory, manifest = bundle.read_manifest(capture_path)
        snapshot = bundle.read_tensor_file(directory, manifest["steps"]["0"], manifest["files"])
        snapshot["prediction"].add_(.1)
        writer = bundle.BundleWriter(directory, 100)
        writer.save(manifest["steps"]["0"], snapshot)
        manifest["files"].update(writer.files)
        bundle.write_json(directory / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "Baseline replay differs"):
            self.probe(capture_path, observe_modules="none", atol=0, rtol=0)
        failed = [json.loads(p.read_text()) for p in self.root.glob("probe_*/report.json")]
        self.assertTrue(all(p["state"] == "failed" for p in failed))

    def test_safe_bundle_integrity_scope_and_partial_capture(self):
        with self.assertRaises(ValueError):
            bundle.output_path(self.root.parent / "escape")
        with self.assertRaises(ValueError):
            bundle.encode_tree(object(), {})
        _, capture_path, _ = self.capture(capture_steps="[1]")
        with self.assertRaisesRegex(ValueError, "not captured"):
            self.probe(capture_path, step=0)
        directory, manifest = bundle.read_manifest(capture_path)
        artifact = directory / manifest["steps"]["1"]
        with artifact.open("ab") as dest:
            dest.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.probe(capture_path, step=1)
        with self.assertRaisesRegex(ValueError, "storage limit"):
            self.capture(max_capture_mb=.001)
        for value in ("[-1]", "[true]", "[3]", "[]"):
            with self.assertRaises(ValueError):
                r.capture_indices(value, 3)

    def test_schema_and_serialization_types(self):
        for name in ("H3ExperimentsReplayCapture", "H3ExperimentsReplayProbe"):
            schema = harness.pack.NODE_CLASS_MAPPINGS[name].define_schema()
            schema.get_v1_info(harness.pack.NODE_CLASS_MAPPINGS[name])
        with self.assertRaises(ValueError):
            observer.select_modules('["wrong"]', ["right"])
        with self.assertRaises(ValueError):
            r.check_sigmas(torch.tensor([1., .2, .3, 0.]))
        value = {"nested": self.latent["samples"], "condition": self.guider().original_conds, "tuple": (2, None, "x")}
        tensors = {}
        tree = bundle.encode_tree(value, tensors)
        restored = bundle.decode_tree(tree, tensors)
        self.assertEqual(restored["tuple"], value["tuple"])
        self.assertTrue(torch.equal(restored["nested"].tensors[0], value["nested"].tensors[0]))

    def test_contribution_measurement_matches_manual_factors_without_modifying_output(self):
        for alpha in (None, 1.):
            write_lora_file(self.root / self.lora, make_lora_state_dict(self.base, rank=2, alpha=alpha))
            adapters = load_selective_adapter(self.model, self.lora)
            key = "diffusion_model.token_refiner.blocks.0.attn.qkv_proj"
            adapter = adapters[key]
            up, down = adapter.weights[:2]
            x = torch.randn(7, down.shape[1])
            out = torch.randn(7, up.shape[0])
            original = out.clone()
            factors = correction_factors(None, adapter, 0., 1., 1.)
            observation = observer.Observation((1, 2, 2))
            watcher = observer.ContributionObserver(key, factors, -2., observation)
            returned = watcher.bypass_forward(lambda inputs: out, x)
            expected = F.linear(F.linear(x, down), up) * (1. if alpha is None else alpha / 2)
            torch.testing.assert_close(observation.pending[0][1][:, 1], expected.square().mean(dim=-1))
            self.assertIs(returned, out)
            self.assertTrue(torch.equal(out, original))
            self.assertEqual(observation.pending[0][0]["effective_strength"], -2.)
            observation.clear()

    def test_upstream_lora_is_preserved_across_capture_and_changed_probe(self):
        speed_name = "tiny_speed.safetensors"
        write_lora_file(self.root / speed_name, make_lora_state_dict(self.base, rank=3, seed=100))
        speed = load_selective_adapter(self.model, speed_name)
        self.model, _ = apply_selective_lora(self.model, speed, DEFAULT_RECIPE_JSON, .8)
        original_patch_counts = {key: len(value) for key, value in self.model.patches.items()}
        _, capture, _ = self.capture()
        self.probe(capture, step=1, mode="verify", observe_modules="all")
        self.probe(capture, step=1, recipe_json='{"version":1,"default_multiplier":0,"overrides":{}}')
        self.assertEqual({key: len(value) for key, value in self.model.patches.items()}, original_patch_counts)
        self.assertFalse(self.model.injections)

    def test_basic_guider_capture_matches_native_and_rejects_custom_guiders(self):
        adapters = load_selective_adapter(self.model, self.lora)
        native_model, _ = apply_selective_lora(self.model, adapters, DEFAULT_RECIPE_JSON)
        native_guider = BasicGuider.execute(native_model, self.positive).result[0]
        expected = native_guider.sample(Noise_RandomNoise(101).generate_noise(self.latent), self.latent["samples"],
            comfy.samplers.ksampler("euler"), self.sigmas, seed=101, disable_pbar=True)
        basic_guider = BasicGuider.execute(self.model, self.positive).result[0]
        output, capture_path, _ = r.H3ReplayCapture.execute(Noise_RandomNoise(101), basic_guider, self.sigmas,
            self.latent, self.lora, output_prefix="capture_basic")
        self.assertTrue(r.comparison(output["samples"], expected, 0, 0)["bit_equal"])
        _, _, raw = self.probe(capture_path, step=0, mode="verify", observe_modules="none", atol=0, rtol=0)
        report = json.loads(raw)
        self.assertTrue(report["baseline_equivalence"]["bit_equal"])
        self.assertTrue(report["continuation_equivalence"]["bit_equal"])
        # Simulate ComfyUI loading nodes_custom_sampler under a separate module object via spec_from_file_location.
        class Guider_Basic(comfy.samplers.CFGGuider):
            def set_conds(self, positive):
                self.inner_set_conds({"positive": positive})
        Guider_Basic.__qualname__ = "Guider_Basic"
        reloaded = Guider_Basic(self.model)
        reloaded.set_conds(self.positive)
        self.assertTrue(r.is_supported_guider(reloaded))
        class FakeBasic(comfy.samplers.CFGGuider):
            def predict_noise(self, *args, **kwargs):
                return super().predict_noise(*args, **kwargs)
        FakeBasic.__qualname__ = "Guider_Basic"
        self.assertFalse(r.is_supported_guider(FakeBasic(self.model)))
        with self.assertRaisesRegex(ValueError, "BasicGuider/CFGGuider"):
            r.H3ReplayCapture.execute(Noise_RandomNoise(101), Guider_DualCFG(self.model), self.sigmas,
                self.latent, self.lora, output_prefix="capture_dual")

    def test_fused_mlp_fc2_observer_preserves_linear_input_act_and_matches_swiglu_math(self):
        _, capture_path, _ = self.capture()
        seen_force_forward = []
        orig_linear_input_act = comfy.ops.linear_input_act

        def spy_linear_input_act(linear, x, input_act, *args, **kwargs):
            seen_force_forward.append(bool(getattr(linear, "comfy_force_forward", False)))
            return orig_linear_input_act(linear, x, input_act, *args, **kwargs)

        with patch.object(comfy.ops, "linear_input_act", side_effect=spy_linear_input_act):
            _, _, raw = self.probe(capture_path, step=0, mode="verify", observe_modules="all", atol=0, rtol=0)
        report = json.loads(raw)
        self.assertTrue(report["baseline_equivalence"]["bit_equal"])
        self.assertTrue(report["continuation_equivalence"]["bit_equal"])
        self.assertTrue(seen_force_forward)
        self.assertTrue(all(flag is False for flag in seen_force_forward))
        self.assertNotIn("forward", self.base.diffusion_model.blocks[0].mlp.__dict__)

        # Direct mathematical check of FusedMLPObserver against manual swiglu(fc1(x)) -> B(A(h))
        adapters = load_selective_adapter(self.model, self.lora)
        key = "diffusion_model.token_refiner.blocks.0.mlp.fc2"
        mlp = self.base.diffusion_model.token_refiner.blocks[0].mlp
        adapter = adapters[key]
        up, down = adapter.weights[:2]
        x = torch.randn(5, mlp.fc1.weight.shape[1])
        expected_out = mlp(x)
        expected_act = observer.swiglu(mlp.fc1(x))
        expected_delta = F.linear(F.linear(expected_act, down), up)
        factors = correction_factors(None, adapter, 0., 1., 1.)
        obs = observer.Observation((1, 2, 2))
        hook = observer.FusedMLPObserver(mlp, key, factors, 1.5, obs)
        hook.inject()
        try:
            self.assertFalse(mlp.fc2.comfy_force_forward)
            actual_out = mlp(x)
            self.assertTrue(torch.equal(actual_out, expected_out))
            torch.testing.assert_close(obs.pending[0][1][:, 0], expected_act.square().mean(dim=-1))
            torch.testing.assert_close(obs.pending[0][1][:, 1], expected_delta.square().mean(dim=-1))
            torch.testing.assert_close(obs.pending[0][1][:, 2], expected_out.square().mean(dim=-1))
        finally:
            hook.eject()
            obs.clear()
        self.assertNotIn("forward", mlp.__dict__)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
