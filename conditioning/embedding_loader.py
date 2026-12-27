import json
from pathlib import Path
import struct

import torch
from safetensors import SafetensorError
import comfy.utils
import folder_paths
from comfy.sd import CLIP
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from comfy_api.latest import io


_WEIGHT_KEY = "minimax_h3_embedding_weight"
_PRE_QWEN_KEY = "qwen3vl_32b"
_POST_QWEN_KEY = "qwen3vl_32b_post"
_POST_QWEN_MEAN_KEY = "chan_mean"
_H3_TEXT_WIDTH = 5120


def _embedding_path(name):
    if ":" in name or name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
        raise ValueError("Choose a relative filename in ComfyUI's embeddings folder.")
    path = folder_paths.get_full_path("embeddings", name)
    if path is None:
        raise FileNotFoundError("Embedding not found. Select an installed embedding.")
    return path


def _load_embedding(path):
    try:
        return comfy.utils.load_torch_file(path, safe_load=True)
    except (OSError, ValueError, SafetensorError):
        raise ValueError(f"Cannot read embedding {Path(path).name}. Check the safetensors file.") from None


def _safetensors_has_key(path, key):
    try:
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 1_048_576:
                return False
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return isinstance(header, dict) and key in header


def _list_embeddings(key):
    matched = []
    for name in folder_paths.get_filename_list("embeddings"):
        if not name.lower().endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path("embeddings", name)
        if path is not None and _safetensors_has_key(path, key):
            matched.append(name)
    return matched


def _weight_conditioning(cond, tokens):
    section = tokens["qwen3vl_32b"][0]
    weights = [token.get(_WEIGHT_KEY, 1.0) if isinstance(token, dict) else 1.0 for token, *_ in section]
    if all(weight == 1.0 for weight in weights):
        return cond
    # H3 expands visual reference tokens before the inserted vectors and caption.
    reference_expansion = cond.shape[-2] - len(section)
    return cond * cond.new_tensor([1.0] * reference_expansion + weights).unsqueeze(-1)


class _H3WeightedCLIP(CLIP):
    def __init__(self, clip):
        self.__dict__.update(clip.__dict__)

    def clone(self, disable_dynamic=False):
        return _H3WeightedCLIP(super().clone(disable_dynamic=disable_dynamic))

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        encoded = super().encode_from_tokens(tokens, return_pooled=return_pooled, return_dict=return_dict)
        if return_dict:
            encoded["cond"] = _weight_conditioning(encoded["cond"], tokens)
            return encoded
        if return_pooled:
            cond, pooled = encoded
            return _weight_conditioning(cond, tokens), pooled
        return _weight_conditioning(encoded, tokens)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={}, show_pbar=True):
        encoded = super().encode_from_tokens_scheduled(tokens, unprojected, add_dict, show_pbar)
        # Without scheduled hooks, CLIP already calls our encode_from_tokens.
        if self.use_clip_schedule and self.patcher.forced_hooks is not None:
            return [[_weight_conditioning(cond, tokens), metadata] for cond, metadata in encoded]
        return encoded


class _H3EmbeddingTokenizer:
    def __init__(self, tokenizer, embeddings):
        self.base = tokenizer
        self.embeddings = embeddings

    def __getattr__(self, name):
        return getattr(self.base, name)

    def tokenize_with_weights(self, text, return_word_ids=False, images=(), minimax_ref_items=None, **kwargs):
        key = self.base.clip
        width = getattr(self.base, key).embedding_size
        token_tail = (1.0, 0) if return_word_ids else (1.0,)
        embedding_tokens = []
        for path, strength, weight in self.embeddings:
            vectors = _load_embedding(path).get(key)
            if (vectors is None or vectors.ndim not in (1, 2) or vectors.shape[-1] != width
                    or vectors.numel() == 0 or not vectors.is_floating_point()):
                raise ValueError(f"Expected {key} embedding vectors of width {width} in {Path(path).name}")
            rows = vectors.reshape(-1, width)
            if strength != 1.0:
                rows = rows.float() * strength
            if weight == 1.0:
                embedding_tokens.extend((row, *token_tail) for row in rows)
            else:
                embedding_tokens.extend(({"type": "embedding", "data": row, _WEIGHT_KEY: weight}, *token_tail)
                                        for row in rows)

        options = dict(kwargs, images=images, minimax_ref_items=minimax_ref_items)
        tokenized = self.base.tokenize_with_weights(text, return_word_ids, **options)
        tokens = tokenized[key][0]
        prefix_length = 0
        if images or minimax_ref_items:
            # Follow H3's reference blocks and precede the user's prompt.
            prefix = self.base.tokenize_with_weights("", return_word_ids, **options)
            prefix_length = len(prefix[key][0])
        elif not text:
            tokens = []  # H3's empty-prompt placeholder is unnecessary with real vectors.
        tokenized[key] = [tokens[:prefix_length] + embedding_tokens + tokens[prefix_length:]]
        return tokenized


class MiniMaxH3EmbeddingLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3EmbeddingLoader",
            display_name="MiniMax H3 Embedding Loader",
            category="MiniMax H3 Experiments/conditioning",
            search_aliases=["h3 embedding", "textual inversion"],
            description="Add a textual inversion embedding to this MiniMax H3 CLIP. Chain loaders to apply embeddings in order.",
            inputs=[
                io.Clip.Input("clip"),
                io.Combo.Input("embedding_name", options=_list_embeddings(_PRE_QWEN_KEY),
                               tooltip="A MiniMax H3 video embedding with qwen3vl_32b vectors."),
                io.Float.Input("strength", default=1.0, min=0.0, max=10.0, step=0.01,
                               tooltip="Multiplier on the embedding vectors before Qwen encodes them. 0 turns the embedding off."),
                io.Float.Input("weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True,
                               tooltip="Multiplier on this embedding's token rows after Qwen encodes them. Negative values flip their sign. 0 turns the embedding off."),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, embedding_name, strength, weight=1.0) -> io.NodeOutput:
        if strength == 0.0 or weight == 0.0:
            return io.NodeOutput(clip)
        tokenizer = clip.tokenizer
        embeddings = ()
        if isinstance(tokenizer, _H3EmbeddingTokenizer):
            embeddings = tokenizer.embeddings
            tokenizer = tokenizer.base
        if not isinstance(tokenizer, MiniMaxH3Tokenizer) or tokenizer.clip != "qwen3vl_32b":
            raise ValueError("Connect a MiniMax H3 video CLIP to the embedding loader.")
        if not embedding_name.lower().endswith(".safetensors"):
            raise ValueError("Choose a MiniMax H3 embedding in safetensors format.")
        path = _embedding_path(embedding_name)
        clip = clip.clone()
        if weight != 1.0 and not isinstance(clip, _H3WeightedCLIP):
            clip = _H3WeightedCLIP(clip)
        clip.tokenizer = _H3EmbeddingTokenizer(tokenizer, embeddings + ((path, strength, weight),))
        return io.NodeOutput(clip)


class MiniMaxH3PostQwenEmbeddingLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3PostQwenEmbeddingLoader",
            display_name="MiniMax H3 Post-Qwen Embedding Loader",
            category="MiniMax H3 Experiments/conditioning",
            search_aliases=["h3 post qwen", "post qwen embedding", "h3 conditioning embedding"],
            description="Append post-Qwen layer-50 conditioning vectors directly onto MiniMax H3 conditioning, bypassing Qwen. Chain loaders to combine embeddings.",
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Combo.Input("embedding_name", options=_list_embeddings(_POST_QWEN_KEY),
                               tooltip="A MiniMax H3 post-Qwen embedding in safetensors format containing qwen3vl_32b_post vectors."),
                io.Float.Input("weight", default=1.0, min=-10.0, max=10.0, step=0.05,
                               tooltip="Scales the learned residual around chan_mean when present (0 disables, 1 uses exact trained vectors, negative flips residual polarity)."),
                io.Float.Input("strength", default=1.0, min=0.0, max=10.0, step=0.01, optional=True,
                               tooltip="Scales the final appended post-Qwen token rows before H3's token refiner (0 disables, 1 uses full amplitude, <1 reduces residual dominance smoothly)."),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, conditioning, embedding_name, weight=1.0, strength=1.0) -> io.NodeOutput:
        if weight == 0.0 or strength == 0.0:
            return io.NodeOutput(conditioning)
        if not embedding_name.lower().endswith(".safetensors"):
            raise ValueError("Choose a MiniMax H3 post-Qwen embedding in safetensors format.")
        path = _embedding_path(embedding_name)
        state = _load_embedding(path)
        vectors = state.get(_POST_QWEN_KEY)
        if (vectors is None or vectors.ndim not in (1, 2) or vectors.shape[-1] != _H3_TEXT_WIDTH
                or vectors.numel() == 0 or not vectors.is_floating_point()):
            raise ValueError(
                f"Expected '{_POST_QWEN_KEY}' vectors of width {_H3_TEXT_WIDTH} in {Path(path).name} "
                f"(use MiniMax H3 Embedding Loader for pre-Qwen 'qwen3vl_32b' embeddings)."
            )
        rows = vectors.reshape(-1, _H3_TEXT_WIDTH)
        if weight != 1.0:
            chan_mean = state.get(_POST_QWEN_MEAN_KEY)
            if chan_mean is not None:
                if chan_mean.ndim not in (1, 2) or chan_mean.shape[-1] != _H3_TEXT_WIDTH or not chan_mean.is_floating_point():
                    raise ValueError(f"Expected '{_POST_QWEN_MEAN_KEY}' of width {_H3_TEXT_WIDTH} in {Path(path).name}.")
                mean = chan_mean.reshape(1, _H3_TEXT_WIDTH).float()
                rows = mean + float(weight) * (rows.float() - mean)
            else:
                rows = rows.float() * float(weight)
        if strength != 1.0:
            rows = rows.float() * float(strength)

        added = rows.shape[0]
        updated = []
        for cond, metadata in conditioning:
            if not torch.is_tensor(cond) or cond.ndim != 3 or cond.shape[-1] != _H3_TEXT_WIDTH:
                raise ValueError(f"Expected MiniMax H3 conditioning with width {_H3_TEXT_WIDTH}.")
            append_rows = rows.to(device=cond.device, dtype=cond.dtype).unsqueeze(0).expand(cond.shape[0], -1, -1)
            merged = torch.cat([cond, append_rows], dim=1)
            meta = metadata.copy()
            tags = metadata.get("minimax_token_tags")
            if tags is not None:
                if tags.shape[-1] != cond.shape[1]:
                    raise ValueError(
                        f"minimax_token_tags length {tags.shape[-1]} does not match conditioning length {cond.shape[1]}."
                    )
                extra_shape = (*tags.shape[:-1], added)
                meta["minimax_token_tags"] = torch.cat(
                    [tags, torch.ones(extra_shape, dtype=tags.dtype, device=tags.device)],
                    dim=-1,
                )
            updated.append([merged, meta])
        return io.NodeOutput(updated)
