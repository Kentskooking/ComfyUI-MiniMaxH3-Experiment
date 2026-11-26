from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_masked_guider as harness
import test_regional_attention as regional_tests
import test_flf_loop as loop_tests
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.samplers
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.lora import LoRAAdapter
from h3_guider_test.sampling.modality_lora import (
    AudioCorrection, AudioTokenRoute, H3ModalityLoRA, PATCH_KEY, correction_factors, route_loras,
)
from h3_guider_test.sampling.continuation import H3ContinuationSampler
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY
from comfy_extras.nodes_custom_sampler import Noise_RandomNoise


def adapter(out_features, in_features, scale=1.):
    return LoRAAdapter(set(), (torch.randn(out_features, 2) * .03 * scale,
        torch.randn(2, in_features) * .03, 2., None, None, None))


def patches(base, seed):
    torch.manual_seed(seed)
    return {f"diffusion_model.{name}.weight": adapter(module.out_features, module.in_features)
        for name, module in base.diffusion_model.named_modules()
        if name.endswith(("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"))}


class ModalityLoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)

    def tearDown(self):
        comfy.model_management.unload_all_models()

    def test_routes_all_audio_kinds_and_only_calls_original_once(self):
        video, audio = adapter(5, 4), adapter(5, 4)
        weight = torch.randn(5, 4)
        x = torch.randn(10, 4)
        layout = SimpleNamespace(seq_len=10, segments=[(0, 2, "text"), (2, 3, "cond_audio"),
            (3, 5, "cond"), (5, 7, "ref_audio"), (7, 8, "audio"), (8, 10, "video")])
        for mix in (0., .25, 1.):
            factors = correction_factors(video, audio, .8, 1.2, mix)
            route = AudioTokenRoute()
            correction = AudioCorrection(factors, route)
            calls = []

            def original(inputs):
                calls.append(1)
                return F.linear(inputs, weight) + .8 * video.h(inputs, None)

            expected = original(x)
            calls.clear()
            for start, stop, kind in layout.segments:
                if kind in ("audio", "cond_audio", "ref_audio"):
                    expected[start:stop] += mix * (1.2 * audio.h(x[start:stop], None) - .8 * video.h(x[start:stop], None))
            if mix == 0:
                self.assertIsNone(factors)
                continue
            actual = route.forward(lambda *args, **kwargs: correction.bypass_forward(original, x),
                None, None, None, {"minimax_h3_layout": layout})
            torch.testing.assert_close(actual, expected)
            self.assertEqual(len(calls), 1)
            self.assertIsNone(route.options.get())
            for start, stop, kind in layout.segments:
                if kind in ("text", "cond", "video"):
                    torch.testing.assert_close(actual[start:stop], original(x)[start:stop], rtol=0, atol=0)

    def test_route_context_clears_on_failure_and_rejects_partial_rows(self):
        route = AudioTokenRoute()
        correction = AudioCorrection(correction_factors(None, adapter(5, 4), 1., 1., 1.), route)
        with self.assertRaisesRegex(RuntimeError, "full token rows"):
            route.forward(lambda *args: correction.bypass_forward(lambda x: torch.zeros(2, 5), torch.zeros(2, 4)),
                None, None, None, {"minimax_h3_layout": SimpleNamespace(seq_len=10)})
        self.assertIsNone(route.options.get())

    def test_zero_mix_is_regular_lora_without_extra_model_or_hooks(self):
        base = regional_tests.tiny_model()
        source = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        video = patches(base, 12)
        result = route_loras(source, video, {}, audio_mix=0)
        self.assertEqual(set(result.patches), set(video))
        self.assertFalse(result.additional_models)
        self.assertFalse(result.injections)
        self.assertFalse(source.patches)

    def test_native_continuation_uses_one_pass_and_restores_hooks_when_switching(self):
        base = regional_tests.tiny_model()
        source = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        video, audio = patches(base, 12), patches(base, 13)
        routed = route_loras(source, video, audio)
        bank = routed.get_additional_models_with_key(PATCH_KEY)[0]
        self.assertGreater(bank.model_size(), 0)
        self.assertEqual(len(bank.model), 8)  # Two blocks; token refiner stays on video LoRA.
        with self.assertRaisesRegex(ValueError, "one H3 Modality"):
            route_loras(routed, video, audio)
        calls = []

        def observe(executor, *args, **kwargs):
            calls.append(1)
            return executor(*args, **kwargs)

        routed.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "count_forwards", observe)
        fixture = loop_tests.FLFLoopTests()
        fixture.setUp()
        positive, _, _ = fixture.schedule()
        positive[0][1][SCHEDULE_KEY]["endpoint_inset_frames"] = -17
        guider = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRegionalInteractionGuider"]().get_guider(
            routed, positive, "frames", 64, .75)[0]
        latent = {"samples": comfy.nested_tensor.NestedTensor([
            torch.zeros(1, 24, 17, 4, 6), torch.zeros(1, 32, 2, 93)])}
        original = base.diffusion_model.blocks[0].mlp.fc2.forward
        factors_calls = []
        handle = bank.model[-1].register_forward_hook(lambda *args: factors_calls.append(1))
        output, state, report = H3ContinuationSampler().sample(Noise_RandomNoise(123), guider,
            comfy.samplers.ksampler("euler"), torch.tensor([1., .5, 0.]), latent,
            cycles=3, save_checkpoints=False, editable_tail_frames=22, editable_tail_profile="ramp")
        handle.remove()
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(factors_calls), 6)  # Includes the fused-activation fc2 path.
        self.assertTrue(all(torch.isfinite(t).all() for t in output["samples"].tensors))
        self.assertEqual(state["completed_cycles"], 3)
        self.assertTrue(state["loop_closed"])
        guider.model_patcher.eject_model()
        self.assertEqual(base.diffusion_model.blocks[0].mlp.fc2.forward, original)
        self.assertFalse(base.diffusion_model.blocks[0].mlp.fc2.comfy_force_forward)
        self.assertFalse(source.injections)
        self.assertFalse(source.additional_models)

    def test_filename_resolution_and_zero_mix_skip_audio_file(self):
        node = H3ModalityLoRA
        schema = node.INPUT_TYPES()["required"]
        self.assertEqual(schema["audio_mix"][1]["default"], 1.)
        self.assertEqual(schema["audio_mix"][1]["display"], "slider")
        with patch("h3_guider_test.sampling.modality_lora.load_adapter", return_value={}) as load, patch(
                "h3_guider_test.sampling.modality_lora.route_loras", return_value="patched"):
            node.execute("model", "visual.safetensors", "audio.safetensors", audio_mix=0)
        self.assertEqual(load.call_count, 1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
