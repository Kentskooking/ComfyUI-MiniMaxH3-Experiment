from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_masked_guider as harness
import torch
from safetensors.torch import save_file

import folder_paths
from comfy.model_patcher import ModelPatcher
from comfy.sd import CLIP
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer


class EmbeddingLoaderTests(unittest.TestCase):
    def test_chain_adds_independently_scaled_rows_after_the_image_prefix(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(folder_paths.folder_names_and_paths, {
            "embeddings": ([str(folder)], {".safetensors"}),
        }))
        key = "qwen3vl_32b"
        first = torch.stack([torch.ones(5120), torch.full((5120,), 2.0)])
        second = torch.full((1, 5120), 3.0)
        save_file({key: first}, str(folder / "first.safetensors"))
        save_file({key: second}, str(folder / "second.safetensors"))

        device = torch.device("cpu")
        clip = CLIP(no_init=True)
        clip.patcher = ModelPatcher(torch.nn.Module(), device, device)
        clip.cond_stage_model = None
        clip.tokenizer = MiniMaxH3Tokenizer(embedding_directory=[str(folder)])
        clip.layer_idx = None
        clip.tokenizer_options = {}
        clip.use_clip_schedule = False
        clip.apply_hooks_to_conds = None

        loader = harness.pack.NODE_CLASS_MAPPINGS["MiniMaxH3EmbeddingLoader"]
        left, = loader.execute(clip, "first.safetensors", 0.5).result
        both, = loader.execute(left, "second.safetensors", 2.0).result
        off, = loader.execute(both, "missing.safetensors", 0.0).result
        self.assertIs(off, both)

        image = torch.zeros(1, 32, 32, 3)
        caption = "The camera moves forward."
        prefix = clip.tokenize("", images=[image])[key][0]
        original = clip.tokenize(caption, images=[image])[key][0]
        position = len(prefix)
        tokens = both.tokenize(caption, images=[image])[key][0]
        self.assertEqual(tokens[:position], original[:position])
        self.assertEqual(tokens[position + 3:], original[position:])
        torch.testing.assert_close(
            torch.stack([entry[0] for entry in tokens[position:position + 3]]),
            torch.cat([first * 0.5, second * 2.0]),
        )
        left_tokens = left.tokenize("", return_word_ids=True)[key][0]
        self.assertEqual(len(left_tokens), 2)
        self.assertTrue(all(entry[1:] == (1.0, 0) for entry in left_tokens))
        torch.testing.assert_close(torch.stack([entry[0] for entry in left_tokens]), first * 0.5)
        self.assertFalse(any(torch.is_tensor(entry[0]) for entry in original))

        negative, = loader.execute(clip, "first.safetensors", 0.5, weight=-2.0).result
        weighted, = loader.execute(negative, "second.safetensors", 2.0, weight=3.0).result
        skipped, = loader.execute(weighted, "missing.safetensors", 1.0, weight=0.0).result
        self.assertIs(skipped, weighted)
        weighted = weighted.clone()
        weighted_tokens = weighted.tokenize(caption, images=[image])
        rows = weighted_tokens[key][0][position:position + 3]
        torch.testing.assert_close(torch.stack([entry[0]["data"] for entry in rows]),
                                   torch.cat([first * 0.5, second * 2.0]))
        self.assertTrue(all(entry[1] == 1.0 for entry in rows))

        expansion = 4
        before = torch.arange(len(weighted_tokens[key][0]) + expansion, dtype=torch.float32).view(1, -1, 1)
        start = position + expansion
        expected = before.clone()
        expected[:, start:start + 2] *= -2.0
        expected[:, start + 2] *= 3.0
        tags = torch.ones(before.shape[-2], dtype=torch.long)
        tags[position - 3:start] = 0
        with patch.object(CLIP, "encode_from_tokens", return_value={"cond": before, "minimax_token_tags": tags}):
            [encoded, metadata], = weighted.encode_from_tokens_scheduled(weighted_tokens)
        torch.testing.assert_close(encoded, expected)
        self.assertIs(metadata["minimax_token_tags"], tags)
        self.assertEqual(before[0, start].item(), start)
