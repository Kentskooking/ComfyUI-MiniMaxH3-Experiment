import hashlib
import json
from pathlib import Path
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.conds
import comfy.nested_tensor
import folder_paths


FORMAT = "h3-euler-replay-v1"
COND_TYPES = {name: getattr(comfy.conds, name) for name in
              ("CONDRegular", "CONDNoiseShape", "CONDCrossAttn", "CONDConstant", "CONDList")}


def output_path(value):
    root = Path(folder_paths.get_output_directory()).resolve()
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if path == root or not path.is_relative_to(root) or ":" in str(path.relative_to(root)):
        raise ValueError("H3 replay files must stay inside ComfyUI/output.")
    return path


def new_run(prefix):
    path = output_path(f"{prefix}_{uuid.uuid4().hex[:12]}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def encode_tree(value, tensors, label="root"):
    if isinstance(value, comfy.nested_tensor.NestedTensor):
        return {"type": "nested", "items": [encode_tree(t, tensors, label) for t in value.unbind()]}
    if isinstance(value, torch.Tensor):
        key = f"t{len(tensors):06d}"
        tensors[key] = value.detach().to(device="cpu", copy=True).contiguous()
        return {"type": "tensor", "key": key}
    if type(value) in COND_TYPES.values():
        return {"type": "condition", "class": type(value).__name__, "value": encode_tree(value.cond, tensors, label)}
    if isinstance(value, uuid.UUID):
        return {"type": "uuid", "value": str(value)}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError(f"Replay requires string dictionary keys at {label}.")
        return {"type": "dict", "items": {k: encode_tree(v, tensors, f"{label}.{k}") for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"type": "tuple" if isinstance(value, tuple) else "list",
                "items": [encode_tree(v, tensors, f"{label}[{i}]") for i, v in enumerate(value)]}
    if value is None or type(value) in (bool, int, float, str):
        return {"type": "value", "value": value}
    raise ValueError(f"Replay cannot serialize {type(value).__name__} at {label}; use plain H3 conditioning without control objects or hooks.")


def decode_tree(tree, tensors):
    kind = tree["type"]
    if kind == "tensor":
        return tensors[tree["key"]]
    if kind == "value":
        value = tree["value"]
        if value is not None and type(value) not in (bool, int, float, str):
            raise ValueError("Invalid replay scalar.")
        return value
    if kind == "uuid":
        return uuid.UUID(tree["value"])
    if kind == "condition":
        return COND_TYPES[tree["class"]](decode_tree(tree["value"], tensors))
    if kind == "dict":
        return {k: decode_tree(v, tensors) for k, v in tree["items"].items()}
    if kind in ("list", "tuple", "nested"):
        items = [decode_tree(v, tensors) for v in tree["items"]]
        return tuple(items) if kind == "tuple" else comfy.nested_tensor.NestedTensor(items) if kind == "nested" else items
    raise ValueError(f"Unknown replay data type: {kind}.")


class BundleWriter:
    def __init__(self, path, max_mb):
        self.path = path
        self.limit = int(max_mb * 1024 * 1024)
        self.bytes = 0
        self.files = {}

    def save(self, name, value):
        tensors = {}
        tree = encode_tree(value, tensors)
        metadata = json.dumps(tree, allow_nan=False)
        size = sum(t.numel() * t.element_size() for t in tensors.values()) + len(metadata.encode("utf-8"))
        if self.bytes + size > self.limit:
            raise ValueError(f"Replay storage limit exceeded ({self.limit // 1048576} MiB); select fewer capture steps or raise max_capture_mb.")
        destination = self.path / name
        temporary = destination.with_suffix(".safetensors.partial")
        save_file(tensors, str(temporary), metadata={"format": FORMAT, "tree": metadata})
        if self.bytes + temporary.stat().st_size > self.limit:
            temporary.unlink()
            raise ValueError("Replay storage limit exceeded including the safetensors header.")
        temporary.replace(destination)
        self.bytes += destination.stat().st_size
        self.files[name] = {"bytes": destination.stat().st_size, "sha256": sha256(destination)}
        return name


def read_tensor_file(directory, name, files):
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("Invalid replay artifact filename.")
    path = output_path(directory / name)
    record = files[name]
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Replay artifact integrity check failed: {name}.")
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata()
        if metadata.get("format") != FORMAT:
            raise ValueError("Unsupported replay tensor format.")
        return decode_tree(json.loads(metadata["tree"]), {k: source.get_tensor(k) for k in source.keys()})


def read_manifest(path):
    path = output_path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("state") != "complete":
        raise ValueError("Choose the manifest.json of a completed H3 replay capture.")
    return path.parent, manifest
