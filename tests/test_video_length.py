import unittest

import test_masked_guider as harness

from comfy_extras.nodes_minimax_h3 import _empty_av_latent


class VideoLengthTests(unittest.TestCase):
    def test_lengths_match_native_av_layout_and_duration(self):
        node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsVideoLength"]
        for requested, expected in ((0, 5), (5, 5), (21, 22), (73, 73), (120, 124),
                                    (124, 124), (300, 294), (360, 362), (9999, 10001)):
            with self.subTest(requested=requested):
                result = node.execute(requested)
                frames, seconds = result.result
                self.assertEqual(frames, expected)
                self.assertEqual(seconds, frames / 24)
                latent, actual_frames = _empty_av_latent(32, 32, frames)
                self.assertEqual(actual_frames, frames)
                self.assertEqual(latent["samples"].tensors[0].shape[2], 2 + 5 * ((frames - 5) // 17))
                self.assertEqual(result.ui["h3_video_length"], [frames, seconds])

    def test_schema_has_named_outputs_and_one_authoritative_frame_input(self):
        node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsVideoLength"]
        info = node.GET_NODE_INFO_V1()
        self.assertEqual(info["display_name"], "Minimax Video Length")
        self.assertEqual(info["output_name"], ["frames", "seconds"])
        self.assertEqual(info["output"], ["INT", "FLOAT"])
        self.assertEqual(list(info["input"]["required"]), ["frames"])
