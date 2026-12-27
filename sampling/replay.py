import json

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
from comfy.k_diffusion.sampling import sample_euler
from comfy_api.latest import io
import folder_paths

from ..latents.latent_composite import composite_mask, video_stream
from ..file_io import output_relative
from .replay_bundle import FORMAT, BundleWriter, new_run, read_manifest, read_tensor_file, sha256, write_json
from .replay_observer import Observation, attach_observer, select_modules
from .selective_lora import DEFAULT_RECIPE_JSON, apply_selective_lora, load_selective_adapter, parse_recipe, resolve_lora_path, resolve_recipe


def capture_indices(value, count):
    selected = list(range(count)) if value == "all" else json.loads(value)
    if not isinstance(selected, list) or not selected or any(type(i) is not int or not 0 <= i < count for i in selected):
        raise ValueError(f"capture_steps must be all or a nonempty JSON list of zero-based steps in 0..{count - 1}.")
    return sorted(set(selected))


def check_sigmas(sigmas):
    if sigmas.ndim != 1 or len(sigmas) < 2 or not torch.isfinite(sigmas).all() or sigmas[-1] != 0 or not (sigmas[:-1] > sigmas[1:]).all():
        raise ValueError("H3 Euler capture requires a finite, strictly decreasing sigma schedule ending at zero.")


def cpu_copy(value):
    if isinstance(value, comfy.nested_tensor.NestedTensor):
        return comfy.nested_tensor.NestedTensor([cpu_copy(t) for t in value.unbind()])
    return value.detach().to(device="cpu", copy=True)


def flat_tensor(value):
    if isinstance(value, comfy.nested_tensor.NestedTensor):
        return torch.cat([t.reshape(-1) for t in value.unbind()])
    return value.reshape(-1)


def comparison(actual, expected, atol, rtol):
    a, b = flat_tensor(actual).float().cpu(), flat_tensor(expected).float().cpu()
    if a.shape != b.shape:
        raise ValueError("Replay output shape differs from the capture.")
    diff = (a - b).abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return {"passed": finite and bool(torch.all(diff <= atol + rtol * b.abs())),
            "bit_equal": bool(torch.equal(a, b)), "max_abs": float(diff.max()) if finite else None,
            "mean_abs": float(diff.mean()) if finite else None, "atol": atol, "rtol": rtol}


def is_supported_guider(guider):
    cls = type(guider)
    if cls is comfy.samplers.CFGGuider:
        return True
    return (
        cls.__mro__[:2] == (cls, comfy.samplers.CFGGuider)
        and cls.__qualname__ == "Guider_Basic"
        and all(getattr(cls, name) is getattr(comfy.samplers.CFGGuider, name)
                for name in ("__init__", "set_cfg", "sample", "outer_sample", "inner_sample", "predict_noise"))
    )


def make_guider(model, original_conds, cfg):
    guider = comfy.samplers.CFGGuider(model)
    guider.original_conds = original_conds
    guider.set_cfg(cfg)
    return guider


def rng_state(device):
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def capture_euler(model, x, sigmas, extra_args=None, callback=None, disable=None, *, writer, indices, entries):
    state = {}

    def evaluate(inputs, timestep, **kwargs):
        state["rng"] = rng_state(inputs.device)
        return model(inputs, timestep, **kwargs)

    def on_step(data):
        step = data["i"]
        if step in indices:
            name = f"step-{step:04d}.safetensors"
            writer.save(name, {"x": data["x"], "prediction": data["denoised"], "rng": state["rng"]})
            entries[str(step)] = name
        if callback is not None:
            callback(data)

    return sample_euler(evaluate, x, sigmas, extra_args=extra_args, callback=on_step, disable=disable)


class ReplayEuler(comfy.samplers.Sampler):
    def __init__(self, snapshot, step, mode, observation=None, writer=None, label="probe"):
        self.snapshot, self.step, self.mode = snapshot, step, mode
        self.observation, self.writer, self.label = observation, writer, label
        self.first_prediction = None

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        options = {**extra_args, "denoise_mask": denoise_mask}
        model_k = comfy.samplers.KSamplerX0Inpaint(model_wrap, sigmas)
        model_k.latent_image, model_k.noise = latent_image, noise
        x = self.snapshot["x"].to(noise)
        index = self.step

        def evaluate(inputs, timestep, **kwargs):
            nonlocal index
            if self.observation is not None:
                self.observation.step = index
            result = model_k(inputs, timestep, **kwargs)
            if self.first_prediction is None:
                self.first_prediction = cpu_copy(result)
            if self.observation is not None:
                self.observation.flush(self.writer, f"{self.label}-step-{index:04d}")
            index += 1
            return result

        if self.mode == "prediction":
            return evaluate(x, sigmas[self.step] * x.new_ones([x.shape[0]]), **options)
        result = sample_euler(evaluate, x, sigmas[self.step:], extra_args=options, disable=disable_pbar)
        return model_wrap.inner_model.model_sampling.inverse_noise_scaling(sigmas[-1], result)


def run_replay(model, adapters, recipe, strength, inputs, snapshot, step, mode,
               selected, writer, label, target_mask, preserve_mask, mask_space, max_observation_mb):
    patched, _ = apply_selective_lora(model, adapters, recipe, strength)
    _, _, effective = resolve_recipe(list(adapters), recipe, strength)
    observation = Observation(model.get_model_object("diffusion_model").patch_size,
                              target_mask, preserve_mask, mask_space, max_observation_mb)
    patched = attach_observer(patched, adapters, effective, selected, observation)
    guider = make_guider(patched, inputs["conditions"], inputs["cfg"])
    sampler = ReplayEuler(snapshot, step, mode, observation if selected else None, writer, label)
    device = model.load_device
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(snapshot["rng"]["cpu"])
            if device.type == "cuda" and snapshot["rng"]["cuda"] is not None:
                torch.cuda.set_rng_state(snapshot["rng"]["cuda"], device)
            result = guider.sample(inputs["noise"], inputs["latent"]["samples"], sampler, inputs["sigmas"],
                                   denoise_mask=inputs["latent"].get("noise_mask"), disable_pbar=True, seed=inputs["seed"])
        observation.flush(writer, f"{label}-conditioning")
        return cpu_copy(result), sampler.first_prediction, observation.records
    finally:
        observation.clear()
        # Injections are owned by the temporary clone; never leave its observer on the shared module.
        patched.eject_model()


def prediction_impact(reference, candidate, mask, mask_space):
    a = video_stream({"samples": reference})
    b = video_stream({"samples": candidate})
    squared = (a.float() - b.float()).square().mean(dim=1, keepdim=True)
    weights = composite_mask(mask, a, mask_space).expand_as(squared).clamp(0, 1)
    total = float(weights.sum())
    return (float((squared * weights).sum()) / total) ** .5 if total > 0 else None


class H3ReplayCapture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ExperimentsReplayCapture", display_name="H3 Replay Capture (Beta)",
            category="MiniMax H3 Experiments/lab", is_output_node=True,
            description="Capture native deterministic Euler states. Connect a standard Basic/CFG guider BEFORE the target LoRA; keep the speed LoRA upstream. This node loads the target LoRA once.",
            inputs=[io.Noise.Input("noise"), io.Guider.Input("guider"), io.Sigmas.Input("sigmas"), io.Latent.Input("latent_image"),
                    io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                    io.Float.Input("strength", default=1., min=-100., max=100.),
                    io.String.Input("recipe_json", default=DEFAULT_RECIPE_JSON, multiline=True, dynamic_prompts=False),
                    io.String.Input("capture_steps", default="all", dynamic_prompts=False),
                    io.String.Input("output_prefix", default="h3-replay/capture", dynamic_prompts=False),
                    io.Int.Input("max_capture_mb", default=4096, min=1, max=131072)],
            outputs=[io.Latent.Output(display_name="output"), io.String.Output(display_name="capture_path"), io.String.Output(display_name="report")])

    @classmethod
    def execute(cls, noise, guider, sigmas, latent_image, lora_name, strength=1., recipe_json=DEFAULT_RECIPE_JSON,
                capture_steps="all", output_prefix="h3-replay/capture", max_capture_mb=4096):
        if not is_supported_guider(guider):
            raise ValueError("Replay capture currently supports standard BasicGuider/CFGGuider; regional and custom guiders need their own replay contract.")
        check_sigmas(sigmas)
        indices = capture_indices(capture_steps, len(sigmas) - 1)
        source = guider.model_patcher
        adapters = load_selective_adapter(source, lora_name)
        recipe = parse_recipe(recipe_json)
        patched, audit = apply_selective_lora(source, adapters, recipe, strength, lora_name=lora_name)
        latent = latent_image.copy()
        latent["samples"] = comfy.sample.fix_empty_latent_channels(source, latent["samples"],
            latent.get("downscale_ratio_spacial"), latent.get("downscale_ratio_temporal"))
        inputs = {"noise": noise.generate_noise(latent), "latent": latent, "sigmas": sigmas,
                  "seed": noise.seed, "conditions": guider.original_conds, "cfg": guider.cfg}
        path = new_run(output_prefix)
        writer = BundleWriter(path, max_capture_mb)
        manifest = {"format": FORMAT, "state": "capturing", "sampler": "euler", "lora_name": lora_name,
                    "lora_sha256": sha256(resolve_lora_path(lora_name)), "strength": strength, "recipe": recipe,
                    "steps": {}, "files": writer.files, "torch": str(torch.__version__),
                    "device": str(source.load_device), "audit": json.loads(audit)}
        write_json(path / "manifest.json", manifest)
        try:
            writer.save("inputs.safetensors", inputs)
            def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
                return capture_euler(model, x, sigmas, extra_args, callback, disable,
                                     writer=writer, indices=indices, entries=manifest["steps"])
            sampler = comfy.samplers.KSAMPLER(sample)
            runner = make_guider(patched, guider.original_conds, guider.cfg)
            result = runner.sample(inputs["noise"], latent["samples"], sampler, sigmas,
                                   denoise_mask=latent.get("noise_mask"), seed=noise.seed)
            writer.save("final.safetensors", {"samples": result})
            manifest["state"] = "complete"
            manifest["bytes"] = writer.bytes
            write_json(path / "manifest.json", manifest)
        except (Exception, comfy.model_management.InterruptProcessingException) as exc:
            manifest.update(state="failed", error=type(exc).__name__)
            write_json(path / "manifest.json", manifest)
            raise
        output = {k: v for k, v in latent.items() if k not in ("downscale_ratio_spacial", "downscale_ratio_temporal")}
        output["samples"] = result.to(comfy.model_management.intermediate_device())
        capture_path = output_relative(path / "manifest.json")
        return io.NodeOutput(output, capture_path, json.dumps(manifest),
            ui={"h3_replay": [{"capture_path": capture_path, "state": "complete"}]})


class H3ReplayProbe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ExperimentsReplayProbe", display_name="H3 Replay Probe (Beta)",
            category="MiniMax H3 Experiments/lab", is_output_node=True,
            description="Replay a saved Euler state using the same base + speed-LoRA model, BEFORE the target LoRA. Restores saved conditioning. Verifies baseline prediction before any intervention. Contribution maps are activity, not semantic attribution.",
            inputs=[io.Model.Input("model"), io.String.Input("capture_path", dynamic_prompts=False),
                    io.Int.Input("step", default=0, min=0, max=10000),
                    io.Combo.Input("mode", options=["prediction", "continue", "verify"]),
                    io.String.Input("recipe_json", default="", multiline=True, dynamic_prompts=False),
                    io.String.Input("observe_modules", default="main", multiline=True, dynamic_prompts=False),
                    io.String.Input("output_prefix", default="h3-replay/probe", dynamic_prompts=False),
                    io.Float.Input("atol", default=0.00001, min=0., max=1., step=0.00001),
                    io.Float.Input("rtol", default=0.0001, min=0., max=1., step=0.00001),
                    io.Int.Input("max_observation_mb", default=128, min=1, max=4096),
                    io.Int.Input("max_output_mb", default=4096, min=1, max=131072),
                    io.Combo.Input("mask_space", options=["frames", "latent"]),
                    io.Mask.Input("target_mask", optional=True), io.Mask.Input("preserve_mask", optional=True)],
            outputs=[io.Latent.Output(display_name="output"), io.String.Output(display_name="report_path"), io.String.Output(display_name="report")])

    @classmethod
    def execute(cls, model, capture_path, step=0, mode="prediction", recipe_json="", observe_modules="main",
                output_prefix="h3-replay/probe", atol=1e-5, rtol=1e-4, max_observation_mb=128,
                max_output_mb=4096, mask_space="frames", target_mask=None, preserve_mask=None):
        if mode not in ("prediction", "continue", "verify") or mask_space not in ("frames", "latent"):
            raise ValueError("Unsupported replay mode or mask space.")
        if not 0 <= atol <= 1 or not 0 <= rtol <= 1:
            raise ValueError("Replay tolerances must be finite values between zero and one.")
        directory, manifest = read_manifest(capture_path)
        if str(step) not in manifest["steps"]:
            raise ValueError(f"Step {step} was not captured; available: {list(manifest['steps'])}.")
        if sha256(resolve_lora_path(manifest["lora_name"])) != manifest["lora_sha256"]:
            raise ValueError("Target LoRA has changed since capture; restore the captured checkpoint.")
        inputs = read_tensor_file(directory, "inputs.safetensors", manifest["files"])
        snapshot = read_tensor_file(directory, manifest["steps"][str(step)], manifest["files"])
        check_sigmas(inputs["sigmas"])
        adapters = load_selective_adapter(model, manifest["lora_name"])
        selected = select_modules(observe_modules, adapters)
        candidate = parse_recipe(recipe_json) if recipe_json.strip() else manifest["recipe"]
        if mode == "verify" and candidate != manifest["recipe"]:
            raise ValueError("verify mode requires the original capture recipe.")
        path = new_run(output_prefix)
        writer = BundleWriter(path, max_output_mb)
        report = {"format": "h3-replay-probe-v1", "state": "running", "capture": output_relative(directory / "manifest.json"),
                  "capture_manifest_sha256": sha256(directory / "manifest.json"), "step": step, "mode": mode,
                  "recipe": candidate, "baseline_recipe": manifest["recipe"], "strength": manifest["strength"],
                  "lora_sha256": manifest["lora_sha256"], "files": writer.files,
                  "measurement": "Factorized linear LoRA B(A(x)) activity on the current trajectory; not a cat score or causal semantic attribution. Quantized weight-merge rounding is not isolated by this measurement.",
                  "scope": "One fixed-state prediction" if mode == "prediction" else "Euler suffix; prefix remains the captured baseline",
                  "mask_space": mask_space}
        write_json(path / "report.json", report)
        try:
            if target_mask is not None or preserve_mask is not None:
                writer.save("masks.safetensors", {"target": target_mask, "preserve": preserve_mask})
            args = (selected, writer, "baseline", target_mask, preserve_mask, mask_space, max_observation_mb)
            baseline, prediction, records = run_replay(model, adapters, manifest["recipe"], manifest["strength"],
                inputs, snapshot, step, "prediction", *args)
            report["baseline_equivalence"] = comparison(prediction, snapshot["prediction"], atol, rtol)
            report["baseline_observations"] = records
            if not report["baseline_equivalence"]["passed"]:
                raise ValueError("Baseline replay differs from the saved prediction; no candidate was run. Check upstream model/patches and observer numerical effects; see report.json.")
            if candidate == manifest["recipe"] and mode == "prediction":
                result, records = baseline, records
            else:
                result, _, records = run_replay(model, adapters, candidate, manifest["strength"], inputs, snapshot,
                    step, "prediction" if mode == "prediction" else "continue", selected, writer, "candidate",
                    target_mask, preserve_mask, mask_space, max_observation_mb)
            report["observations"] = records
            if mode == "verify" or (mode == "continue" and candidate == manifest["recipe"]):
                expected = read_tensor_file(directory, "final.safetensors", manifest["files"])["samples"]
                report["continuation_equivalence"] = comparison(result, expected, atol, rtol)
                if not report["continuation_equivalence"]["passed"]:
                    raise ValueError("Unchanged Euler continuation did not reproduce the saved final latent; see report.json.")
            if mode == "prediction":
                report["prediction_change"] = {"global_video_rms": prediction_impact(baseline, result, None, mask_space)}
                for name, mask in (("target", target_mask), ("preserve", preserve_mask)):
                    if mask is not None:
                        report["prediction_change"][f"{name}_rms"] = prediction_impact(baseline, result, mask, mask_space)
            writer.save("output.safetensors", {"samples": result})
            report.update(state="complete", bytes=writer.bytes)
            write_json(path / "report.json", report)
        except (Exception, comfy.model_management.InterruptProcessingException) as exc:
            report.update(state="failed", error=type(exc).__name__)
            write_json(path / "report.json", report)
            raise
        report_path = output_relative(path / "report.json")
        return io.NodeOutput({"samples": result}, report_path, json.dumps(report),
            ui={"h3_replay": [{"report_path": report_path, "state": "complete"}]})
