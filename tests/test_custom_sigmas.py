import unittest

import numpy as np
import test_masked_guider as harness
import test_regional_attention as reg_tests
import torch

from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

CustomSigmasNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsCustomSigmas"]
custom_sigmas_mod = harness.pack.sampling.custom_sigmas


def _kj_reference_loglinear(values, num_points):
    arr = np.asarray(values, dtype=np.float64)
    xs = np.linspace(0.0, 1.0, len(arr))
    ys = np.log(arr[::-1])
    new_xs = np.linspace(0.0, 1.0, num_points)
    new_ys = np.interp(new_xs, xs, ys)
    out = np.exp(new_ys)[::-1].copy()
    out[-1] = 0.0
    return torch.tensor(out, dtype=torch.float32)


class CustomSigmasTests(unittest.TestCase):
    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsCustomSigmas", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsCustomSigmas"],
            "H3 Custom Sigmas",
        )
        schema = CustomSigmasNode.define_schema()
        v1 = schema.get_v1_info(CustomSigmasNode)
        self.assertEqual(v1.output, ["SIGMAS", "FLOAT", "FLOAT"])
        self.assertEqual(v1.output_name, ["sigmas", "shift_video", "shift_audio"])

        expected_order = [
            "T2V - Max Surreal (shift 6, denoise 0.75)",
            "T2V - Balanced (shift 7, denoise 0.80)",
            "T2V - Safest (shift 8, denoise 0.85)",
            "I2V - Surreal (shift 7, 1.0 anchor)",
            "I2V - Safe Surreal (shift 8, 1.0 anchor)",
        ]
        self.assertEqual(custom_sigmas_mod.PRESET_NAMES, expected_order)

    def test_exact_20_step_presets_and_shifts(self):
        expected_shifts = {
            "T2V - Max Surreal (shift 6, denoise 0.75)": (6.0, 3.0, 0.9450),
            "T2V - Balanced (shift 7, denoise 0.80)": (7.0, 3.0, 0.9655),
            "T2V - Safest (shift 8, denoise 0.85)": (8.0, 3.0, 0.9757),
            "I2V - Surreal (shift 7, 1.0 anchor)": (7.0, 3.0, 1.0000),
            "I2V - Safe Surreal (shift 8, 1.0 anchor)": (8.0, 3.0, 1.0000),
        }
        for preset, (exp_sv, exp_sa, exp_start) in expected_shifts.items():
            sigmas, shift_video, shift_audio = CustomSigmasNode.execute(preset=preset, steps=20).result
            self.assertEqual(sigmas.dtype, torch.float32)
            self.assertEqual(tuple(sigmas.shape), (21,))
            self.assertAlmostEqual(float(sigmas[0]), exp_start, places=5)
            self.assertEqual(float(sigmas[-1]), 0.0)
            self.assertTrue(bool((sigmas[:-1] > sigmas[1:]).all()), f"Not strictly decreasing: {preset}")
            self.assertEqual(shift_video, exp_sv)
            self.assertEqual(shift_audio, exp_sa)
            # First 20 entries must match the stored reference knots verbatim.
            expected_knots = torch.tensor(custom_sigmas_mod.SIGMA_PRESETS[preset]["sigmas"][:-1], dtype=torch.float32)
            torch.testing.assert_close(sigmas[:-1], expected_knots, atol=1e-6, rtol=0.0)

    def test_interpolation_matches_kjnodes_and_preserves_endpoints(self):
        for preset in custom_sigmas_mod.PRESET_NAMES:
            knots = custom_sigmas_mod.SIGMA_PRESETS[preset]["sigmas"]
            for steps in (1, 4, 10, 16, 25, 40):
                sigmas, shift_video, shift_audio = CustomSigmasNode.execute(preset=preset, steps=steps).result
                self.assertEqual(tuple(sigmas.shape), (steps + 1,))
                self.assertAlmostEqual(float(sigmas[0]), knots[0], places=5)
                self.assertEqual(float(sigmas[-1]), 0.0)
                self.assertTrue(bool((sigmas[:-1] > sigmas[1:]).all()))
                self.assertEqual(shift_audio, 3.0)
                self.assertGreater(shift_video, 0.0)

                ref = _kj_reference_loglinear(knots, steps + 1)
                torch.testing.assert_close(sigmas, ref, atol=1e-5, rtol=1e-5)

    def test_shift_outputs_wire_into_minimax_sigma_shift(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        _, shift_video, shift_audio = CustomSigmasNode.execute(
            preset="I2V - Surreal (shift 7, 1.0 anchor)",
            steps=20,
        ).result
        patched = MiniMaxH3SigmaShift.execute(patcher, shift_video, shift_audio).result[0]
        ms = patched.get_model_object("model_sampling")
        self.assertEqual(ms.shift, 7.0)
        self.assertEqual(ms.audio_shift, 3.0)
        to = patched.model_options["transformer_options"]
        self.assertEqual(to["minimax_h3_sigma_shift_video"], 7.0)
        self.assertEqual(to["minimax_h3_sigma_shift_audio"], 3.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            CustomSigmasNode.execute(preset="Nonexistent Preset", steps=20)
        with self.assertRaises(ValueError):
            CustomSigmasNode.execute(preset=custom_sigmas_mod.DEFAULT_PRESET, steps=0)


if __name__ == "__main__":
    unittest.main()
