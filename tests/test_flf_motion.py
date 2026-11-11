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
    def test_inset_moves_junction_but_keeps_final_endpoint_without_changing_embeddings(self):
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
                             [[0, 89-inset], [89-inset, 140]])
        self.assertNotIn('endpoint_inset_frames', positive[0][1][SCHEDULE_KEY])

    def test_final_output_exemption_uses_sampler_cycles_with_both_clocks(self):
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
                            expected_end = last if cycle == cycles - 1 else last - inset
                            anchors = metadata['minimax_keyframes']
                            self.assertEqual(anchors[-1]['resolved_frame_index'], expected_end)
                            self.assertIs(embedding, positive[0][1][SCHEDULE_KEY]['entries'][min(cycle, 1)][0])
                            self.assertEqual(len(anchors), 2 if cycle == 0 or reanchor else 1)
                            if cycle and reanchor:
                                self.assertEqual(anchors[0]['resolved_frame_index'], start + 38 - inset)
                        layout = c.PackedLayout(8, c.video_latent_t(window), 4, 6, c.audio_tick(window), keyframes=anchors)
                        def positions(*args, **kwargs):
                            return kwargs['minimax_payload']['layout'].position_ids
                        for clock in ('global', 'window_local'):
                            shifted = c.offset_positions(positions, None, None, None, {}, {'layout': layout},
                                start_frame=start, model_clock=clock)
                            row = [a for a, _, kind in layout.segments if kind == 'cond'][-1]
                            frame = window - 1 if clock == 'window_local' else last
                            self.assertAlmostEqual(shifted[row, 0].item(), 8 + frame * c.FRAME_RESCALE)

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
        settings = dict(editable_tail_frames=26, editable_tail_strength=1., editable_tail_profile='ramp')
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, 'get_output_directory', return_value=directory):
            full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True, **settings)
            first = c.H3LoadContinuationState().load(str(next(Path(directory).rglob('*_cycle0001.safetensors'))))[0]['latent']
            checkpoint = c.H3LoadContinuationState().load(str(next(Path(directory).rglob('*_cycle0002.safetensors'))))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=checkpoint, **settings)
        fixture.assert_same(full, resumed)
        self.assertEqual(state['editable_tail_profile'], 'ramp')
        torch.testing.assert_close(first['samples'].tensors[0][:,:,:9], full['samples'].tensors[0][:,:,:9], rtol=0, atol=0)
        self.assertIn('FLF anchors 55', report)
        self.assertIn('3 [FLF anchors 89]', report)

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
