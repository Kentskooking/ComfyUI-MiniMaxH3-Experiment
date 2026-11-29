import comfy.utils
import folder_paths
from comfy.sd import CLIP
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from comfy_api.latest import io


_WEIGHT_KEY = "minimax_h3_embedding_weight"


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
            vectors = comfy.utils.load_torch_file(path, safe_load=True).get(key)
            if (vectors is None or vectors.ndim not in (1, 2) or vectors.shape[-1] != width
                    or vectors.numel() == 0 or not vectors.is_floating_point()):
                raise ValueError(f"Expected {key} embedding vectors of width {width} in {path}")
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
                io.Combo.Input("embedding_name", options=[
                    name for name in folder_paths.get_filename_list("embeddings") if name.lower().endswith(".safetensors")
                ], tooltip="A MiniMax H3 video embedding with qwen3vl_32b vectors."),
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
        path = folder_paths.get_full_path_or_raise("embeddings", embedding_name)
        clip = clip.clone()
        if weight != 1.0 and not isinstance(clip, _H3WeightedCLIP):
            clip = _H3WeightedCLIP(clip)
        clip.tokenizer = _H3EmbeddingTokenizer(tokenizer, embeddings + ((path, strength, weight),))
        return io.NodeOutput(clip)
