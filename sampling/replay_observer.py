import json
import math

import torch
import torch.nn.functional as F

from comfy.ldm.minimax.model import MLP as H3MLP
import comfy.model_patcher
import comfy.model_prefetch
import comfy.ops
from comfy.patcher_extension import PatcherInjection, WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase
from comfy.weight_adapter.bypass import BypassInjectionManager

from ..latents.latent_composite import composite_mask
from .modality_lora import correction_factors


OBSERVER_KEY = "h3_replay_observer"


def select_modules(value, available):
    if value == "all":
        return list(available)
    if value == "main":
        return [key for key in available if key.startswith("diffusion_model.blocks.")]
    if value == "none":
        return []
    selected = json.loads(value)
    if not isinstance(selected, list) or any(not isinstance(k, str) for k in selected):
        raise ValueError("observe_modules must be all, main, none, or a JSON list of exact module keys.")
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown observation modules: {sorted(unknown)}.")
    return list(dict.fromkeys(selected))


def weighted_rms(squares, weights):
    total = float(weights.sum())
    return math.sqrt(float((squares * weights).sum()) / total) if total > 0 else None


def swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate).mul_(up)


def fused_mlp_parent(model, key):
    if not key.endswith(".mlp.fc2"):
        return None
    try:
        parent = model.get_submodule(key.rsplit(".", 1)[0])
    except AttributeError:
        return None
    return parent if isinstance(parent, H3MLP) and "forward" not in parent.__dict__ else None


def mask_grid(mask, video_shape, patch_size, mask_space):
    video = torch.empty((), device="cpu").expand(video_shape)
    value = composite_mask(mask.cpu(), video, mask_space).expand(1, 1, *video_shape[2:])[0, 0]
    pt, ph, pw = patch_size
    value = F.pad(value[None, None], (0, -value.shape[2] % pw, 0, -value.shape[1] % ph,
                                     0, -value.shape[0] % pt), mode="replicate")
    return F.avg_pool3d(value, patch_size)[0, 0].clamp(0, 1)


class Observation:
    def __init__(self, patch_size, target_mask=None, preserve_mask=None, mask_space="frames", max_mb=128):
        self.patch_size = tuple(patch_size)
        self.target_mask = target_mask
        self.preserve_mask = preserve_mask
        self.mask_space = mask_space
        self.limit = int(max_mb * 1048576)
        self.pending = []
        self.pending_bytes = 0
        self.records = []
        self.step = None
        self.layout = None
        self.video_shape = None
        self.forward_index = 0

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        layout = (kwargs.get("minimax_payload") or {}).get("layout")
        previous = self.layout, self.video_shape
        self.layout, self.video_shape = layout, tuple(x[0].shape)
        self.forward_index += 1
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.layout, self.video_shape = previous

    def record(self, key, x, out, factors, strength, input_act=None):
        if x.ndim != 2 or out.ndim != 2:
            raise ValueError(f"H3 observer requires full 2D token rows: {key}.")
        refiner = key.startswith("diffusion_model.token_refiner.")
        if not refiner and (self.layout is None or x.shape[0] != self.layout.seq_len):
            raise ValueError("H3 observer needs the native full packed-token layout; split-row patches are unsupported.")
        size = x.shape[0] * 3 * 4
        if self.pending_bytes + size > self.limit:
            raise ValueError("H3 observation memory limit exceeded; select fewer modules or increase max_observation_mb.")
        with comfy.model_prefetch.pause_malloc_graph():
            reduced = torch.empty((x.shape[0], 3), dtype=torch.float32, device=x.device)
            for start in range(0, x.shape[0], 512):
                end = min(start + 512, x.shape[0])
                inputs = x[start:end].detach()
                if input_act == "swiglu":
                    inputs = swiglu(inputs)
                delta = factors(inputs).float()
                reduced[start:end, 0] = inputs.float().square().mean(dim=-1)
                reduced[start:end, 1] = delta.square().mean(dim=-1)
                reduced[start:end, 2] = out[start:end].detach().float().square().mean(dim=-1)
        layout = self.layout
        self.pending.append(({
            "module": key, "step": self.step, "forward": self.forward_index,
            "effective_strength": strength, "phase": "conditioning" if self.step is None else "denoising",
            "segments": [(0, x.shape[0], "refiner_context")] if refiner else list(layout.segments),
            "video_shape": None if refiner else self.video_shape,
        }, reduced.detach()))
        self.pending_bytes += size

    def flush(self, writer, label):
        if not self.pending:
            return
        # One device transfer for the bounded reductions, rather than a sync for every scalar.
        lengths = [t.shape[0] for _, t in self.pending]
        values = torch.cat([t for _, t in self.pending]).cpu().split(lengths)
        maps = {}
        for (metadata, _), reduced in zip(self.pending, values):
            if not torch.isfinite(reduced).all():
                raise ValueError("Nonfinite H3 contribution measurements; probe cannot be ranked.")
            index = len(self.records)
            record = {**metadata, "input_rms": float(reduced[:, 0].mean().sqrt()),
                      "unit_delta_rms": float(reduced[:, 1].mean().sqrt()),
                      "output_rms": float(reduced[:, 2].mean().sqrt())}
            record["applied_delta_rms"] = abs(record["effective_strength"]) * record["unit_delta_rms"]
            record["applied_to_output_ratio"] = record["applied_delta_rms"] / max(record["output_rms"], 1e-20)
            record["map_key"] = None
            record["segment_summaries"] = []
            for start, stop, kind in metadata["segments"]:
                if stop > start:
                    record["segment_summaries"].append({"kind": kind, "rows": stop - start,
                        "unit_delta_rms": float(reduced[start:stop, 1].mean().sqrt()),
                        "output_rms": float(reduced[start:stop, 2].mean().sqrt())})
                if kind != "video":
                    continue
                shape = metadata["video_shape"]
                grid = tuple((n + p - 1) // p for n, p in zip(shape[2:], self.patch_size))
                if math.prod(grid) != stop - start:
                    raise ValueError("H3 video token count does not match the native patch grid.")
                energy = reduced[start:stop, 1].reshape(grid)
                map_key = f"module_{index:04d}"
                maps[map_key] = energy.sqrt().clone()
                record.update(map_key=map_key, grid=list(grid), video_unit_delta_rms=float(energy.mean().sqrt()))
                for name, mask in (("target", self.target_mask), ("preserve", self.preserve_mask)):
                    if mask is not None:
                        weights = mask_grid(mask, shape, self.patch_size, self.mask_space)
                        record[f"{name}_unit_delta_rms"] = weighted_rms(energy, weights)
                        record[f"{name}_outside_unit_delta_rms"] = weighted_rms(energy, 1 - weights)
                        record[f"{name}_coverage"] = float(weights.mean())
            record["maps_file"] = f"{label}-maps.safetensors" if record["map_key"] else None
            self.records.append(record)
        if maps:
            writer.save(f"{label}-maps.safetensors", maps)
        self.pending.clear()
        self.pending_bytes = 0

    def clear(self):
        self.pending.clear()
        self.pending_bytes = 0
        self.layout = self.video_shape = None
        self.target_mask = self.preserve_mask = None


class ContributionObserver(WeightAdapterBase):
    def __init__(self, key, factors, strength, observation):
        self.key, self.factors = key, factors
        self.strength, self.observation = strength, observation

    def bypass_forward(self, original_forward, x, *args, **kwargs):
        out = original_forward(x, *args, **kwargs)
        self.observation.record(self.key, x, out, self.factors, self.strength)
        return out


class FusedMLPObserver:
    def __init__(self, mlp, key, factors, strength, observation):
        self.mlp, self.key, self.factors = mlp, key, factors
        self.strength, self.observation = strength, observation
        self.original_forward = None

    def _forward(self, x):
        hidden = self.mlp.fc1(x)
        out = comfy.ops.linear_input_act(self.mlp.fc2, hidden, "swiglu")
        self.observation.record(self.key, hidden, out, self.factors, self.strength, input_act="swiglu")
        return out

    def inject(self):
        if self.original_forward is not None:
            return
        self.original_forward = self.mlp.forward
        self.mlp.forward = self._forward

    def eject(self):
        if self.original_forward is None:
            return
        self.mlp.__dict__.pop("forward", None)
        self.original_forward = None


def attach_observer(model, adapters, effective, selected, observation):
    if not selected:
        return model
    patched = model.clone()
    if patched.get_injections(OBSERVER_KEY):
        raise ValueError("Only one H3 replay observer may be installed on a model path.")
    bank = torch.nn.ModuleList()
    manager = BypassInjectionManager()
    mlp_hooks = []
    direct_count = 0
    for key in selected:
        factors = correction_factors(None, adapters[key], 0., 1., 1.)
        bank.append(factors)
        mlp = fused_mlp_parent(patched.model, key)
        if mlp is not None:
            mlp_hooks.append(FusedMLPObserver(mlp, key, factors, effective[key], observation))
        else:
            manager.add_adapter(f"{key}.weight", ContributionObserver(key, factors, effective[key], observation))
            direct_count += 1
    injections = manager.create_injections(patched.model) if direct_count else []
    if direct_count and manager.get_hook_count() != direct_count:
        raise ValueError("Some H3 observation targets could not be attached.")
    if mlp_hooks:
        injections.append(PatcherInjection(
            inject=lambda mp: [hook.inject() for hook in mlp_hooks],
            eject=lambda mp: [hook.eject() for hook in mlp_hooks],
        ))
    patched.set_injections(OBSERVER_KEY, injections)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, OBSERVER_KEY, observation.forward)
    weights = comfy.model_patcher.ModelPatcher(bank, model.load_device, model.offload_device)
    patched.set_additional_models(OBSERVER_KEY, [weights])
    return patched
