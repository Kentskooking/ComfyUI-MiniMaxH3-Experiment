import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

if __package__:
    import comfy.utils
    from .selective_lora import (
        DEFAULT_RECIPE_JSON,
        H3_MAIN_BLOCKS,
        H3_REFINER_BLOCKS,
        canonical_h3_keys,
        h3_lora_key_map,
        load_adapters_from_state,
        parse_recipe,
        resolve_recipe,
    )
else:
    _COMFY_ROOT = str(Path(__file__).resolve().parents[3])
    if _COMFY_ROOT not in sys.path:
        sys.path.insert(0, _COMFY_ROOT)
    import comfy.utils
    from selective_lora import (
        DEFAULT_RECIPE_JSON,
        H3_MAIN_BLOCKS,
        H3_REFINER_BLOCKS,
        canonical_h3_keys,
        h3_lora_key_map,
        load_adapters_from_state,
        parse_recipe,
        resolve_recipe,
    )


DTYPE_NAMES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
}

PAIR_SUFFIXES = (
    (".lora_B.weight", ".lora_A.weight"),
    (".lora_up.weight", ".lora_down.weight"),
    ("_lora.up.weight", "_lora.down.weight"),
    (".lora.up.weight", ".lora.down.weight"),
    (".lora_B", ".lora_A"),
    (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
    (".lora_B.default.weight", ".lora_A.default.weight"),
)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _load_lora_file(path):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Source LoRA file not found: {source}")
    if source.suffix.lower() in (".safetensors", ".sft"):
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            state = {key: handle.get_tensor(key).clone() for key in handle.keys()}
            metadata = dict(handle.metadata() or {})
        return state, metadata
    state, metadata = comfy.utils.load_torch_file(str(source), safe_load=True, return_metadata=True)
    return state, dict(metadata or {})


def _load_recipe_arg(recipe=None, recipe_path=None):
    if recipe is not None and recipe_path is not None:
        raise ValueError("Specify either 'recipe' or 'recipe_path', not both.")
    if recipe_path is not None:
        return parse_recipe(Path(recipe_path).read_text(encoding="utf-8"))
    if recipe is None:
        return parse_recipe(DEFAULT_RECIPE_JSON)
    return parse_recipe(recipe)


def _validate_output_target(output_path, source_paths, overwrite):
    output = Path(output_path)
    output_real = os.path.realpath(str(output))
    for src in source_paths:
        if output_real == os.path.realpath(str(src)):
            raise ValueError(f"Output path {output} must not overwrite source checkpoint {src}.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output path already exists: {output}. Pass overwrite=True to replace it.")
    return output


def _save_safetensors_atomic(tensors, output_path, metadata):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=".tmp", dir=str(output.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=metadata)
        os.replace(tmp_name, str(output))
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _parse_dtype(dtype):
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str) and dtype.lower() in DTYPE_NAMES:
        return DTYPE_NAMES[dtype.lower()]
    raise ValueError(f"Unsupported dtype {dtype!r}. Expected one of {sorted(DTYPE_NAMES)} or a torch.dtype.")


def _find_alpha_dtype(state, canonical_key):
    bare = canonical_key[len("diffusion_model."):]
    for prefix in (canonical_key, bare, f"lora_unet_{bare.replace('.', '_')}"):
        alpha_key = f"{prefix}.alpha"
        if alpha_key in state:
            return state[alpha_key].dtype
    return torch.float32


def export_selective_lora(
    source_path,
    output_path,
    *,
    strength=1.0,
    recipe=None,
    recipe_path=None,
    num_blocks=H3_MAIN_BLOCKS,
    num_refiner_blocks=H3_REFINER_BLOCKS,
    overwrite=False,
):
    source = Path(source_path)
    output = _validate_output_target(output_path, [source], overwrite)
    parsed_recipe = _load_recipe_arg(recipe=recipe, recipe_path=recipe_path)

    canonical_keys = canonical_h3_keys(num_blocks, num_refiner_blocks)
    state, source_meta = _load_lora_file(source)
    adapters = load_adapters_from_state(state, h3_lora_key_map(canonical_keys), canonical_keys, str(source))
    parsed, global_strength, effective = resolve_recipe(list(adapters), parsed_recipe, strength)

    out_tensors = {}
    exported = {}
    omitted = []
    alpha_present = 0
    for key, adapter in adapters.items():
        eff = effective[key]
        if eff == 0.0:
            omitted.append(key)
            continue
        up, down, alpha, _, _, _ = adapter.weights
        scaled_up = up.clone() if eff == 1.0 else (up.to(torch.float32) * eff).to(up.dtype)
        out_tensors[f"{key}.lora_A.weight"] = down.clone().contiguous()
        out_tensors[f"{key}.lora_B.weight"] = scaled_up.contiguous()
        if alpha is not None:
            alpha_dtype = _find_alpha_dtype(state, key)
            out_tensors[f"{key}.alpha"] = torch.tensor(alpha, dtype=alpha_dtype)
            alpha_present += 1
        exported[key] = eff

    if not out_tensors:
        raise ValueError("Exported LoRA has no nonzero modules; at least one module must have nonzero effective strength.")

    source_sha256 = _sha256_file(source)
    alpha_absent = len(exported) - alpha_present
    metadata = {
        "h3_selective_lora_format": "static_export_v1",
        "source_file": source.name,
        "source_sha256": source_sha256,
        "strength": repr(global_strength),
        "recipe_json": json.dumps(parsed, separators=(",", ":")),
        "exported_modules": str(len(exported)),
        "omitted_modules": str(len(omitted)),
        "alpha_convention": "absent" if alpha_present == 0 else ("present" if alpha_absent == 0 else "mixed"),
    }
    if source_meta:
        metadata["source_metadata_json"] = json.dumps(source_meta, sort_keys=True, separators=(",", ":"))

    _save_safetensors_atomic(out_tensors, output, metadata)
    return {
        "source_path": str(source),
        "source_sha256": source_sha256,
        "output_path": str(output),
        "output_sha256": _sha256_file(output),
        "strength": global_strength,
        "recipe": parsed,
        "exported_modules": len(exported),
        "omitted_modules": len(omitted),
        "alpha_present_modules": alpha_present,
        "alpha_absent_modules": alpha_absent,
        "exported": exported,
        "omitted": omitted,
    }


def _normalize_compose_spec(spec):
    if isinstance(spec, (str, os.PathLike)):
        return {"path": Path(spec), "strength": 1.0, "recipe": _load_recipe_arg()}
    if not isinstance(spec, dict) or "path" not in spec:
        raise ValueError(f"Each compose spec must be a file path or dict with a 'path' key, got {spec!r}.")
    return {
        "path": Path(spec["path"]),
        "strength": spec.get("strength", 1.0),
        "recipe": _load_recipe_arg(recipe=spec.get("recipe"), recipe_path=spec.get("recipe_path")),
    }


def compose_loras(
    specs,
    output_path,
    *,
    num_blocks=H3_MAIN_BLOCKS,
    num_refiner_blocks=H3_REFINER_BLOCKS,
    dtype=None,
    overwrite=False,
):
    if not specs:
        raise ValueError("compose_loras requires at least one source LoRA spec.")
    normalized = [_normalize_compose_spec(item) for item in specs]
    output = _validate_output_target(output_path, [item["path"] for item in normalized], overwrite)
    target_dtype = _parse_dtype(dtype)

    canonical_keys = canonical_h3_keys(num_blocks, num_refiner_blocks)
    key_map = h3_lora_key_map(canonical_keys)
    per_module = {}
    seen_modules = set()
    source_records = []

    for index, item in enumerate(normalized):
        source = item["path"]
        state, _ = _load_lora_file(source)
        adapters = load_adapters_from_state(state, key_map, canonical_keys, str(source))
        parsed, global_strength, effective = resolve_recipe(list(adapters), item["recipe"], item["strength"])
        seen_modules.update(adapters)

        active_count = 0
        for key, adapter in adapters.items():
            eff = effective[key]
            if eff == 0.0:
                continue
            up, down, alpha, _, _, _ = adapter.weights
            rank = down.shape[0]
            native_scale = (float(alpha) / rank) if alpha is not None else 1.0
            per_module.setdefault(key, []).append((up, down, eff * native_scale, str(source)))
            active_count += 1

        source_records.append({
            "index": index,
            "path": str(source),
            "file": source.name,
            "sha256": _sha256_file(source),
            "strength": global_strength,
            "recipe": parsed,
            "lora_modules": len(adapters),
            "active_modules": active_count,
        })

    out_tensors = {}
    module_ranks = {}
    omitted = []
    for key in canonical_keys:
        if key not in seen_modules:
            continue
        contribs = per_module.get(key)
        if not contribs:
            omitted.append(key)
            continue
        expected_shape = (contribs[0][0].shape[0], contribs[0][1].shape[1])
        out_dtype = target_dtype
        for up, down, _, label in contribs:
            shape = (up.shape[0], down.shape[1])
            if shape != expected_shape:
                raise ValueError(
                    f"Incompatible shapes for module {key!r} while composing LoRAs: "
                    f"{expected_shape} vs {shape} in {label!r}."
                )
            if target_dtype is None:
                pair_dtype = torch.promote_types(up.dtype, down.dtype)
                out_dtype = pair_dtype if out_dtype is None else torch.promote_types(out_dtype, pair_dtype)

        scaled_ups = [(up.to(torch.float32) * total_scale).to(out_dtype) for up, _, total_scale, _ in contribs]
        downs = [down.to(out_dtype) for _, down, _, _ in contribs]
        composed_up = torch.cat(scaled_ups, dim=1).contiguous()
        composed_down = torch.cat(downs, dim=0).contiguous()
        out_tensors[f"{key}.lora_A.weight"] = composed_down
        out_tensors[f"{key}.lora_B.weight"] = composed_up
        module_ranks[key] = int(composed_down.shape[0])

    if not out_tensors:
        raise ValueError("Composed LoRA has no nonzero modules; at least one module must have nonzero effective strength.")

    metadata = {
        "h3_selective_lora_format": "additive_compose_v1",
        "sources_json": json.dumps(source_records, separators=(",", ":")),
        "exported_modules": str(len(module_ranks)),
        "omitted_modules": str(len(omitted)),
        "alpha_convention": "absent",
    }
    _save_safetensors_atomic(out_tensors, output, metadata)
    return {
        "output_path": str(output),
        "output_sha256": _sha256_file(output),
        "sources": source_records,
        "exported_modules": len(module_ranks),
        "omitted_modules": len(omitted),
        "module_ranks": module_ranks,
        "omitted": omitted,
    }


def inspect_lora_modules(
    source_path,
    *,
    num_blocks=H3_MAIN_BLOCKS,
    num_refiner_blocks=H3_REFINER_BLOCKS,
    compute_sha256=False,
):
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source LoRA file not found: {source}")
    canonical_keys = canonical_h3_keys(num_blocks, num_refiner_blocks)
    key_map = h3_lora_key_map(canonical_keys)
    weight_to_canonical = {f"{key}.weight": key for key in canonical_keys}

    if source.suffix.lower() not in (".safetensors", ".sft"):
        raise ValueError(f"inspect_lora_modules requires a .safetensors file, got {source.name!r}.")

    with safe_open(str(source), framework="pt", device="cpu") as handle:
        all_keys = set(handle.keys())
        matched = {}
        consumed = set()
        alpha_tensors = []
        dtypes = set()
        for prefix, weight_key in key_map.items():
            canonical = weight_to_canonical[weight_key]
            alpha_key = f"{prefix}.alpha"
            for up_suffix, down_suffix in PAIR_SUFFIXES:
                up_key = f"{prefix}{up_suffix}"
                down_key = f"{prefix}{down_suffix}"
                if up_key in all_keys and down_key in all_keys:
                    if canonical in matched:
                        raise ValueError(f"Duplicate adapter definition for canonical module {canonical!r} in {source.name!r}.")
                    up_slice = handle.get_slice(up_key)
                    down_slice = handle.get_slice(down_key)
                    up_shape = list(up_slice.get_shape())
                    down_shape = list(down_slice.get_shape())
                    dtypes.add(str(up_slice.get_dtype()))
                    dtypes.add(str(down_slice.get_dtype()))
                    consumed.update((up_key, down_key))
                    has_alpha = alpha_key in all_keys
                    if has_alpha:
                        consumed.add(alpha_key)
                        alpha_tensors.append(alpha_key)
                    matched[canonical] = {
                        "module": canonical,
                        "rank": down_shape[0] if down_shape else None,
                        "A_shape": down_shape,
                        "B_shape": up_shape,
                        "has_alpha": has_alpha,
                    }
                    break

    unmapped = sorted(all_keys - consumed)
    modules = [matched[key] for key in canonical_keys if key in matched]
    missing = [key for key in canonical_keys if key not in matched]
    result = {
        "lora": str(source),
        "tensor_count": len(all_keys),
        "module_pairs": len(modules),
        "expected_modules": len(canonical_keys),
        "missing_modules": missing,
        "alpha_tensors": sorted(alpha_tensors),
        "unmapped_keys": unmapped,
        "ranks": sorted({entry["rank"] for entry in modules if entry["rank"] is not None}),
        "dtypes": sorted(dtypes),
        "modules": modules,
    }
    if compute_sha256:
        result["sha256"] = _sha256_file(source)
    return result


def _parse_cli_spec(raw):
    stripped = raw.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    return {"path": raw}


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Offline static export and exact additive composition for MiniMax H3 LoRAs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    exp = subparsers.add_parser("export", help="Export a standalone static LoRA safetensors for a strength and JSON recipe.")
    exp.add_argument("--source", required=True, help="Source LoRA checkpoint path (never modified).")
    exp.add_argument("--output", required=True, help="Destination .safetensors path.")
    exp.add_argument("--strength", type=float, default=1.0, help="Global multiplier (default: 1.0).")
    exp.add_argument("--recipe-json", default=None, help="Inline JSON recipe string.")
    exp.add_argument("--recipe-file", default=None, help="Path to a JSON recipe file.")
    exp.add_argument("--num-blocks", type=int, default=H3_MAIN_BLOCKS)
    exp.add_argument("--num-refiner-blocks", type=int, default=H3_REFINER_BLOCKS)
    exp.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file (never source).")

    comp = subparsers.add_parser("compose", help="Exact additive composition of compatible H3 LoRAs by stacking A and concatenating scaled B.")
    comp.add_argument("--spec", action="append", default=[], help="Source LoRA path or JSON object {\"path\", \"strength\", \"recipe\"/\"recipe_path\"}. Repeatable.")
    comp.add_argument("--specs-file", default=None, help="Path to a JSON file containing a list of compose spec objects.")
    comp.add_argument("--output", required=True, help="Destination .safetensors path.")
    comp.add_argument("--dtype", default=None, choices=sorted(DTYPE_NAMES), help="Optional output tensor dtype.")
    comp.add_argument("--num-blocks", type=int, default=H3_MAIN_BLOCKS)
    comp.add_argument("--num-refiner-blocks", type=int, default=H3_REFINER_BLOCKS)
    comp.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file (never any source).")

    insp = subparsers.add_parser("inspect", help="Inspect H3 LoRA safetensors header module coverage without loading tensor data.")
    insp.add_argument("--source", required=True, help="Source .safetensors LoRA path.")
    insp.add_argument("--num-blocks", type=int, default=H3_MAIN_BLOCKS)
    insp.add_argument("--num-refiner-blocks", type=int, default=H3_REFINER_BLOCKS)
    insp.add_argument("--sha256", action="store_true", help="Include SHA-256 digest of source file.")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.command == "export":
        summary = export_selective_lora(
            args.source,
            args.output,
            strength=args.strength,
            recipe=args.recipe_json,
            recipe_path=args.recipe_file,
            num_blocks=args.num_blocks,
            num_refiner_blocks=args.num_refiner_blocks,
            overwrite=args.overwrite,
        )
    elif args.command == "compose":
        specs = [_parse_cli_spec(item) for item in args.spec]
        if args.specs_file is not None:
            loaded = json.loads(Path(args.specs_file).read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                raise ValueError("--specs-file must contain a JSON list of LoRA spec objects.")
            specs.extend(loaded)
        summary = compose_loras(
            specs,
            args.output,
            num_blocks=args.num_blocks,
            num_refiner_blocks=args.num_refiner_blocks,
            dtype=args.dtype,
            overwrite=args.overwrite,
        )
    else:
        summary = inspect_lora_modules(
            args.source,
            num_blocks=args.num_blocks,
            num_refiner_blocks=args.num_refiner_blocks,
            compute_sha256=args.sha256,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
