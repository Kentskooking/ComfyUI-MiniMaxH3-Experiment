import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

import test_segment_review as review_tests
from h3_guider_test.sampling import segment_review as review, segment_storage as storage


class SegmentStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('get_temp_directory', 'get_output_directory'):
            override = patch.object(review.folder_paths, name, return_value=str(self.root))
            override.start()
            self.addCleanup(override.stop)
        self.fixture = review_tests.SegmentReviewTests()
        self.fixture.setUp()
        self.full, self.refs, self.sources, self.request, self.path, _ = self.fixture.make_review_run(self.root)
        self.state = json.loads(self.path.read_text())

    def piece_files(self):
        return set((self.path.parent/'pieces').glob('*.safetensors'))

    def assert_latent_equal(self, actual, expected):
        for a, b in zip(review.av_streams(actual), review.av_streams(expected)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def edited_bridge_end(self, latent, amount):
        tensors = [tensor.clone() for tensor in review.av_streams(latent)]
        segment = self.fixture.segments[5]
        for (name, dimension), tensor in zip(storage.STREAMS, tensors):
            start, end = segment[f'{name}_start'], segment[f'{name}_end']
            tensor.movedim(dimension, -1)[..., (start+end)//2:end] += amount
        return {'samples': review.comfy.nested_tensor.NestedTensor(tuple(tensors))}

    def test_initial_manifest_reuses_source_sidecars_and_writes_only_bridge_pieces(self):
        self.assertTrue(all(not Path(item['sidecar']).is_absolute() for item in self.state['sources']))
        self.assert_latent_equal(storage.assemble(self.state['current'], self.path), self.full['latent'])
        self.assertFalse(list(self.path.parent.glob('*.safetensors')))
        self.assertEqual(len(self.piece_files()), 3)
        for segment, source in zip(self.state['current']['segments'][::2], self.sources):
            self.assertEqual(segment['video'][0]['file'], source['sidecar'])
            self.assertEqual(segment['audio'][0]['file'], source['sidecar'])
        for path in self.piece_files():
            with safe_open(str(path), framework='pt') as stored:
                self.assertEqual(stored.get_slice('video').get_shape()[2], 28)
                self.assertLess(stored.get_slice('audio').get_shape()[-1], 165)

    def test_small_edit_saves_one_patch_and_reuses_every_unchanged_piece(self):
        initial = self.state['current']
        files = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in self.piece_files()}
        changed = self.edited_bridge_end(self.full['latent'], 1)
        with patch.object(storage, 'save_file', wraps=storage.save_file) as save:
            updated = storage.save_changes(changed, self.full['latent'], initial, self.path, {})
            self.assertEqual(save.call_count, 1)
            self.assertEqual(save.call_args.args[0]['video'].shape[2], 14)
            self.assertLess(save.call_args.args[0]['audio'].shape[-1], 84)
        self.state['current'] = updated
        storage.write_state(self.state, self.path)
        first_patch = (self.piece_files() - files.keys()).pop()
        for p, signature in files.items():
            self.assertEqual((p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()), signature)
        for i in (0,1,2,3,4,6):
            self.assertEqual(initial['segments'][i], updated['segments'][i])
        self.assert_latent_equal(storage.assemble(updated,self.path), changed)
        self.assert_latent_equal(storage.assemble(self.state['original'],self.path), self.full['latent'])
        # Overwriting that same region retires the superseded patch, not a full timeline.
        again = self.edited_bridge_end(changed, 2)
        self.state['current'] = storage.save_changes(again, changed, updated, self.path, {})
        storage.write_state(self.state, self.path)
        self.assertFalse(first_patch.exists())
        self.assertEqual(len(self.piece_files()), 4)
        self.assert_latent_equal(storage.assemble(self.state['current'],self.path), again)

    def test_source_reroll_references_its_new_sidecar_without_copying_the_tensors(self):
        latent = self.fixture.fixture.source(124, .9)
        saved = self.fixture.save_source(latent,self.root,'rerolled-source.mp4',self.refs[3])
        updated = review.replace_source(self.full['latent'],self.fixture.segments[6],latent)
        reference = (saved.result[0], saved.ui['h3_clip'][0]['sidecar'])
        with patch.object(storage,'save_file',wraps=storage.save_file) as save:
            current = storage.save_changes(updated,self.full['latent'],self.state['current'],self.path,{'source:3':reference})
            save.assert_not_called()
        self.assertEqual(current['segments'][6]['video'][0]['file'],reference[1])
        self.assert_latent_equal(storage.assemble(current,self.path),updated)

    def test_storage_comparison_preserves_signed_zero_bits(self):
        before = (torch.zeros(1,24,2,4,6), torch.zeros(1,32,2,4))
        after = tuple(tensor.clone() for tensor in before)
        after[0][:,:,1] = -0.0
        sidecar = self.root/'zero.h3.safetensors'
        storage.save_file(dict(zip(('video','audio'),before)),str(sidecar))
        segment = {name:[dict(file=str(sidecar),start=0,end=t.shape[dim])] for (name,dim),t in zip(storage.STREAMS,before)}
        changed = storage.store_changes(segment,before,after,self.path)
        self.assertNotEqual(changed['video'],segment['video'])
        self.assertEqual(changed['audio'],segment['audio'])
        with safe_open(str(storage.piece_path(changed['video'][-1]['file'],self.path)),framework='pt') as saved:
            self.assertTrue(torch.all(torch.signbit(saved.get_tensor('video'))))

    def test_initial_source_edge_edits_save_small_pieces_and_keep_the_source_interior(self):
        streams = [tensor.clone() for tensor in review.av_streams(self.full['latent'])]
        source = self.fixture.segments[2]
        streams[0][:,:,source['video_start']:source['video_start']+2] += 1
        streams[0][:,:,source['video_end']-2:source['video_end']] += 1
        streams[1][...,source['audio_start']:source['audio_start']+3] += 1
        streams[1][...,source['audio_end']-3:source['audio_end']] += 1
        edited = {'samples': review.comfy.nested_tensor.NestedTensor(tuple(streams))}
        path = self.path.parent/'another-session'/'current.json'
        refs = {f'source:{i}': (ref,source['sidecar']) for i,(ref,source) in enumerate(zip(self.refs,self.sources))}
        manifest = storage.save_initial(edited,self.full['vaes'],self.fixture.segments,refs,path)
        self.assertEqual(manifest['segments'][2]['video'][1]['file'],self.sources[1]['sidecar'])
        patch_file = manifest['segments'][2]['video'][0]['file']
        self.assertEqual(manifest['segments'][2]['video'][-1]['file'],patch_file)
        with safe_open(str(storage.piece_path(patch_file,path)),framework='pt') as stored:
            self.assertEqual(stored.get_slice('video').get_shape()[2],4)
            self.assertEqual(stored.get_slice('audio').get_shape()[-1],6)
        self.assert_latent_equal(storage.assemble(manifest,path),edited)

    def test_piece_write_failure_keeps_the_accepted_manifest_and_removes_orphans(self):
        tensors = [tensor.clone() for tensor in review.av_streams(self.full['latent'])]
        tensors[0][:,:,:1] += 1
        tensors[0][:,:,-1:] += 1
        changed = {'samples': review.comfy.nested_tensor.NestedTensor(tuple(tensors))}
        accepted, files = self.path.read_bytes(), self.piece_files()
        save_file = storage.save_file
        calls = 0
        def fail_second(*args,**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2: raise OSError('test storage failure')
            return save_file(*args,**kwargs)
        with patch.object(storage,'save_file',side_effect=fail_second):
            with self.assertRaisesRegex(OSError,'test storage failure'):
                storage.save_changes(changed,self.full['latent'],self.state['current'],self.path,{})
        self.assertEqual(self.path.read_bytes(),accepted)
        self.assertEqual(self.piece_files(),files)
        self.assertFalse(list((self.path.parent/'pieces').glob('*.tmp')))
        self.assert_latent_equal(storage.assemble(self.state['current'],self.path),self.full['latent'])

    def test_manifest_commit_failure_rolls_back_new_pieces(self):
        accepted, files = self.path.read_bytes(), self.piece_files()
        edited = self.edited_bridge_end(self.full['latent'],1)
        self.state['current'] = storage.save_changes(edited,self.full['latent'],self.state['current'],self.path,{})
        with patch.object(Path,'replace',side_effect=OSError('test commit failure')):
            with self.assertRaisesRegex(OSError,'test commit failure'):
                storage.write_state(self.state,self.path)
        self.assertEqual(self.path.read_bytes(),accepted)
        self.assertEqual(self.piece_files(),files)

    def test_mixed_source_lengths_and_audio_rounding_reassemble_exactly(self):
        for lengths,gaps in [([39,56],[12]),([73,124,90],[29,46]),([124,39,73,56],[12,97,29])]:
            full = self.fixture.fixture.source(sum(lengths)+sum(gaps),.2)
            sources = [dict(frames=frames,seed='1') for frames in lengths]
            bridges = [dict(frames=frames,seed='2') for frames in gaps]
            segments = review.timeline(sources,bridges)
            references = {}
            for i,segment in enumerate(segments[::2]):
                latent = review.source_slice(full,segment)
                clip = self.fixture.fixture.clip(lengths[i],.2)
                saved = self.fixture.save_source(latent,self.root,f'{uuid4().hex}.mp4',clip)
                references[segment['id']] = (saved.result[0],saved.ui['h3_clip'][0]['sidecar'])
            path = self.path.parent/uuid4().hex/'current.json'
            manifest = storage.save_initial(full,self.full['vaes'],segments,references,path)
            self.assert_latent_equal(storage.assemble(manifest,path),full)

    def test_piece_paths_and_cleanup_stay_within_the_session(self):
        with self.assertRaisesRegex(ValueError,'Review pieces'):
            storage.piece_path('../escaped.safetensors',self.path)
        with TemporaryDirectory() as outside:
            with self.assertRaisesRegex(ValueError,'input or output'):
                storage.piece_path(str(Path(outside)/'private.safetensors'),self.path)
        unrelated = self.path.parent/'pieces'/'keep-me.safetensors'
        unrelated.write_text('unrelated')
        storage.prune_unreferenced(self.path)
        self.assertTrue(unrelated.is_file())
        for source in self.sources:
            self.assertTrue((self.root/source['sidecar']).is_file())


if __name__ == '__main__':
    unittest.main()
