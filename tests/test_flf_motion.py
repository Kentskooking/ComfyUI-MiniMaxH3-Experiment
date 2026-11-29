from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation as continuation_tests
import test_flf_chain as chain_tests
import test_prompt_schedule as prompt_tests
import torch

from h3_guider_test.conditioning.flf_motion import H3FLFMotionContinuity
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends
from h3_guider_test.sampling import continuation as c


class FLFMotionTests(unittest.TestCase):
    def test_skip_control_defaults_off_for_existing_workflows(self):
        schema = H3FLFMotionContinuity.INPUT_TYPES()
        self.assertFalse(schema['optional']['skip_every_fourth_image'][1]['default'])

    def test_direct_conditioning_moves_only_destination_and_keeps_inputs(self):
        embedding = torch.zeros(1, 8, 32)
        first = {"resolved_frame_index": 89, "latent": torch.zeros(1, 24, 1, 4, 6)}
        last = {"resolved_frame_index": 119, "latent": torch.ones(1, 24, 1, 4, 6)}
        for anchors in ([first, last], [last, first]):
            positive = [[embedding, {"minimax_keyframes": anchors, "other": "preserved"}]]
            for inset in (-17, 0, 17):
                changed = H3FLFMotionContinuity.execute(positive, inset).result[0]
                self.assertIs(changed[0][0], embedding)
                self.assertEqual(changed[0][1]["other"], "preserved")
                for before, after in zip(anchors, changed[0][1]["minimax_keyframes"]):
                    self.assertIs(after["latent"], before["latent"])
                    self.assertEqual(after["resolved_frame_index"], 119 - inset if before is last else 89)
                self.assertEqual([first["resolved_frame_index"], last["resolved_frame_index"]], [89, 119])

    def test_direct_conditioning_requires_bound_endpoints(self):
        for anchors in ([], [{"resolved_frame_index": 0, "latent": torch.zeros(1)}]):
            with self.assertRaisesRegex(ValueError, "enable Bind frames"):
                H3FLFMotionContinuity.execute([[torch.zeros(1), {"minimax_keyframes": anchors}]], -17)

    def test_inset_moves_pair_consistently_without_changing_embeddings(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, _ = chain.chain()
        for inset in (-17, 0, 17, 34):
            changed = H3FLFMotionContinuity.execute(positive, inset).result[0]
            self.assertIs(changed[0][0], positive[0][0])
            self.assertIs(changed[0][1][SCHEDULE_KEY]['entries'], positive[0][1][SCHEDULE_KEY]['entries'])
            prepared = prepare_prompt_blends([changed[0][1]], 2, 90, 39)[0]
            entries = prepared[SCHEDULE_KEY]['cycle_entries']
            self.assertEqual([[a['resolved_frame_index'] for a in e[1]['minimax_keyframes']] for e in entries],
                             [[0, 89-inset], [89-inset, 140-inset]])
        self.assertNotIn('endpoint_inset_frames', positive[0][1][SCHEDULE_KEY])

    def test_inset_applies_to_every_destination_with_local_clock(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        for reanchor in (False, True):
            positive, _, _ = chain.chain(reanchor_junction=reanchor)
            for inset in (-34, -17, 17, 34):
                changed = H3FLFMotionContinuity.execute(positive, inset).result[0]
                for window in (107, 141):
                    for cycles in (1, 2, 17):
                        entries = prepare_prompt_blends([changed[0][1]], cycles, window, 39)[0][SCHEDULE_KEY]['cycle_entries']
                        for cycle, (embedding, metadata) in enumerate(entries):
                            start = cycle * (window - 39)
                            last = start + window - 1
                            expected_end = last - inset
                            anchors = metadata['minimax_keyframes']
                            self.assertEqual(anchors[-1]['resolved_frame_index'], expected_end)
                            self.assertIs(embedding, positive[0][1][SCHEDULE_KEY]['entries'][min(cycle, 1)][0])
                            self.assertEqual(len(anchors), 2 if cycle == 0 or reanchor else 1)
                            if cycle and reanchor:
                                self.assertEqual(anchors[0]['resolved_frame_index'], start + 38 - inset)
                        layout = c.PackedLayout(8, c.video_latent_t(window), 4, 6, c.audio_tick(window), keyframes=anchors)
                        def positions(*args, **kwargs):
                            return kwargs['minimax_payload']['layout'].position_ids
                        shifted = c.offset_positions(positions, None, None, None, {}, {'layout': layout}, start_frame=start)
                        row = [a for a, _, kind in layout.segments if kind == 'cond'][-1]
                        self.assertAlmostEqual(shifted[row, 0].item(), 8 + (window - 1 - inset) * c.FRAME_RESCALE)

    def test_fourth_image_skip_keeps_shared_anchors_aligned_and_resumes_inset(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        images = [chain.images[i % 3] for i in range(10)]
        for reanchor in (False, True):
            positive, _, cycles = chain.chain(images, reanchor_junction=reanchor)
            for inset in (-17, 0, 17):
                changed = H3FLFMotionContinuity.execute(positive, inset, True).result[0]
                self.assertIs(changed[0][0], positive[0][0])
                self.assertIs(changed[0][1][SCHEDULE_KEY]['entries'], positive[0][1][SCHEDULE_KEY]['entries'])
                for context in (39, 90):
                    entries = prepare_prompt_blends([changed[0][1]], cycles, 107, context)[0][SCHEDULE_KEY]['cycle_entries']
                    previous = None
                    for cycle, (embedding, metadata) in enumerate(entries):
                        anchors = metadata['minimax_keyframes']
                        destination = anchors[-1]['resolved_frame_index']
                        natural_end = cycle * (107 - context) + 106
                        self.assertEqual(destination, natural_end if cycle in (2, 6) else natural_end - inset)
                        self.assertIs(embedding, positive[0][1][SCHEDULE_KEY]['entries'][cycle][0])
                        self.assertIs(anchors[-1]['latent'], positive[0][1][SCHEDULE_KEY]['entries'][cycle][1]['minimax_keyframes'][-1]['latent'])
                        if cycle and reanchor:
                            self.assertEqual(anchors[0]['resolved_frame_index'], previous)
                        self.assertEqual(len(anchors), 2 if cycle == 0 or reanchor else 1)
                        previous = destination
                    if reanchor and inset == -17 and context == 39:
                        self.assertEqual([[a['resolved_frame_index'] for a in e[1]['minimax_keyframes']] for e in entries],
                                         [[0,123], [123,191], [191,242], [242,327], [327,395],
                                          [395,463], [463,514], [514,599], [599,667]])
                self.assertNotIn('skip_every_fourth_image', positive[0][1][SCHEDULE_KEY])

    def test_turning_skip_off_restores_uniform_timing(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, cycles = chain.chain(chain.images * 3)
        enabled = H3FLFMotionContinuity.execute(positive, -17, True).result[0]
        disabled = H3FLFMotionContinuity.execute(enabled, -17, False).result[0]
        original = H3FLFMotionContinuity.execute(positive, -17).result[0]
        self.assertNotIn('skip_every_fourth_image', disabled[0][1][SCHEDULE_KEY])
        self.assertTrue(enabled[0][1][SCHEDULE_KEY]['skip_every_fourth_image'])
        for actual in (disabled, original):
            entries = prepare_prompt_blends([actual[0][1]], cycles, 107, 39)[0][SCHEDULE_KEY]['cycle_entries']
            self.assertEqual([e[1]['minimax_keyframes'][-1]['resolved_frame_index'] for e in entries],
                             [123 + 68*i for i in range(cycles)])

    def test_fourth_image_skip_leaves_loop_closure_context_based(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, cycles = chain.chain([*chain.images, chain.images[0]], reanchor_junction=True)
        schedule = positive[0][1][SCHEDULE_KEY]
        schedule['entries'].append(schedule['entries'][0])
        schedule['loop_all'] = True
        changed = H3FLFMotionContinuity.execute(positive, -17, True).result[0]
        entries = prepare_prompt_blends([changed[0][1]], cycles + 1, 107, 39)[0][SCHEDULE_KEY]['cycle_entries']
        self.assertEqual(entries[-2][1]['minimax_keyframes'][-1]['resolved_frame_index'], 242)
        self.assertEqual(entries[-1][1]['minimax_keyframes'], [])

    def test_fourth_image_skip_native_sampling_matches_resumed_run(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, _ = chain.chain([*chain.images, *chain.images[:2]], reanchor_junction=True)
        changed = H3FLFMotionContinuity.execute(positive, -17, True).result[0]
        fixture = prompt_tests.PromptScheduleTests()
        fixture.setUp()
        fixture.fixture.guider = fixture.guider(changed, 'interaction')
        settings = dict(latent_image=fixture.fixture.latent(107), editable_tail_frames=21, editable_tail_profile='ramp')
        full, state, report = fixture.fixture.run_cycles(4, **settings)
        _, checkpoint, _ = fixture.fixture.run_cycles(2, **settings)
        resumed, _, _ = fixture.fixture.run_cycles(4, resume_state=checkpoint, **settings)
        fixture.assert_same(full, resumed)
        self.assertEqual(state['frames'], 311)
        self.assertIn('3 [FLF anchors 191, 242]', report)
        self.assertIn('4 [FLF anchors 242, 327]', report)

    def test_zero_inset_native_sampling_matches_original(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, _ = chain.chain(reanchor_junction=False)
        fixture = prompt_tests.PromptScheduleTests()
        fixture.setUp()
        fixture.fixture.guider = fixture.guider(positive, 'interaction')
        baseline, _, _ = fixture.fixture.run_cycles(2)
        same = H3FLFMotionContinuity.execute(positive, 0).result[0]
        fixture.fixture.guider = fixture.guider(same, 'interaction')
        actual, _, _ = fixture.fixture.run_cycles(2)
        fixture.assert_same(baseline, actual)

    def test_inset_and_ramp_native_sampling_resume_preserves_fixed_history(self):
        chain = chain_tests.FLFChainTests()
        chain.setUp()
        positive, _, _ = chain.chain([*chain.images, chain.images[0]], reanchor_junction=False)
        changed = H3FLFMotionContinuity.execute(positive, 17).result[0]
        fixture = prompt_tests.PromptScheduleTests()
        fixture.setUp()
        fixture.fixture.guider = fixture.guider(changed, 'interaction')
        first, _, _ = fixture.fixture.run_cycles(1)
        settings = dict(editable_tail_frames=26, editable_tail_profile='ramp')
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, 'get_output_directory', return_value=directory):
            full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True, **settings)
            checkpoint = c.H3LoadContinuationState().load(str(next(Path(directory).rglob('*_cycle0002.safetensors'))))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=checkpoint, **settings)
        fixture.assert_same(full, resumed)
        self.assertEqual(state['editable_tail_profile'], 'ramp')
        torch.testing.assert_close(first['samples'].tensors[0][:,:,:9], full['samples'].tensors[0][:,:,:9], rtol=0, atol=0)
        self.assertIn('FLF anchors 55', report)
        self.assertIn('3 [FLF anchors 72]', report)

    def test_ramp_strength_increases_on_both_streams_and_keeps_new_frames_full(self):
        fixture = continuation_tests.ContinuationTests()
        fixture.setUp()
        for start in (17, 34, 51):
            target = c.carry_prefix(fixture.latent(56), fixture.latent(start+39), start, 56, 39, 26, 1., 'ramp')
            v, a = target['noise_mask'].tensors
            v = v[0,0,:,0,0]
            a = a[0,0,0]
            self.assertTrue((v[:4] == 0).all())
            self.assertTrue((v[12:] == 1).all())
            self.assertTrue((a[65:] == 1).all())
            for mask in (v, a):
                self.assertTrue((mask[1:] >= mask[:-1]).all())
                self.assertTrue(set(mask.tolist()).issubset({0.,.25,.5,.75,1.}))
                self.assertTrue((mask == .25).any())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
