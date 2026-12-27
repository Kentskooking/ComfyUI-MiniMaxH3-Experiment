import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4
import unittest
from unittest.mock import patch

import torch
import test_seam_refinement
import test_continuation_i2v as image_tests

from comfy_api.latest import io
from h3_guider_test.sampling import bridge, clip_chain, segment_review as review, segment_storage as storage
from h3_guider_test.sampling.continuation import av_streams
from h3_guider_test.latents.bridge_clip import clip_geometry


SETTINGS = dict(motion_prompt="animatediff", gap_frames=97, bind_frames=True, editable_tail=51,
                editable_head=60, edit_profile="ramp", context_a_frames=90, context_b_frames=90, endpoint_inset_frames=0)


class SegmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_seam_refinement.SeamRefinementTests()
        self.fixture.setUp()
        self.sources = [dict(index=i*2, frames=124, seed=str(i+10), video=f"source{i}.mp4") for i in range(4)]
        self.bridges = [dict(frames=97, seed=str(i+20), stale=False) for i in range(3)]
        self.segments = review.timeline(self.sources, self.bridges)

    def test_timeline_matches_native_video_and_audio_rounding(self):
        sources = self.segments[::2]
        self.assertEqual([s["start"] for s in sources], [0, 221, 442, 663])
        self.assertEqual(self.segments[-1]["end"], 787)
        self.assertEqual([s["video_end"] - s["video_start"] for s in sources], [37] * 4)
        self.assertEqual([s["audio_end"] - s["audio_start"] for s in sources], [207] * 4)
        full = self.fixture.source(787, .1)
        for s in sources:
            self.assertEqual(clip_geometry(review.source_slice(full, s)), (124, 96, 64))

    def test_repairs_are_direct_and_bounded_to_the_affected_side(self):
        for selected, expected in [
            (["source:3"], {"bridge:2": ["b"]}),
            (["source:1"], {"bridge:0": ["b"], "bridge:1": ["a"]}),
            (["bridge:0"], {"bridge:1": ["a"]}),
            (["source:3", "bridge:2"], {"bridge:1": ["b"]}),
        ]:
            planned, repairs = review.affected_joins(self.segments, SETTINGS, selected)
            self.assertEqual(planned, set(selected))
            self.assertEqual(repairs, expected)
        with self.assertRaisesRegex(ValueError, "Select"):
            review.affected_joins(self.segments, SETTINGS, ["source:99"])

    def test_source_replacement_preserves_every_unselected_sample(self):
        full = self.fixture.source(787, .1)
        replacement = self.fixture.source(124, .8)
        s = self.segments[2]
        result = review.replace_source(full, s, replacement)
        self.assertEqual(clip_geometry(result), (787,96,64))
        for name, dim, value, original, inserted in zip(("video","audio"),(2,-1),av_streams(result),av_streams(full),av_streams(replacement)):
            value, original, inserted = [x.movedim(dim,-1) for x in (value,original,inserted)]
            start, end = s[f"{name}_start"], s[f"{name}_end"]
            torch.testing.assert_close(value[...,:start],original[...,:start],rtol=0,atol=0)
            torch.testing.assert_close(value[...,end:],original[...,end:],rtol=0,atol=0)
            torch.testing.assert_close(value[...,start:end],inserted,rtol=0,atol=0)

    def test_native_bridge_reroll_preserves_other_bridges_and_source_interiors(self):
        full = self.fixture.source(787, .1)
        references = [self.fixture.clip(124, .1+i/10) for i in range(4)]
        for reference in references:
            reference["vaes"] = [["same",1]]*2
        def refresh(latent, ref, vae, bind):
            return {**ref,"latent":latent,"geometry":clip_geometry(latent)}
        with patch.object(review,"refresh_clip",side_effect=refresh), patch.object(bridge,"vae_identity",return_value=["same",1]):
            positive,target,plan = review.bridge_window(full,self.segments,1,references,image_tests.ImageClip(),None,None,SETTINGS)
        fixture=self.fixture.fixture
        sampled = review.sample_seed(fixture.patcher,positive,fixture.noise,fixture.sampler,fixture.sigmas,target,123)
        result = review.replace_bridge(full,sampled,plan,self.segments[4])
        self.assertEqual(clip_geometry(result),(787,96,64))
        for name,dim,original,value,tail,head in zip(("video","audio"),(2,-1),av_streams(full),av_streams(result),plan.tail_edit,plan.head_edit):
            a_end=self.segments[2][f"{name}_end"]
            b_start=self.segments[4][f"{name}_start"]
            original,value=original.movedim(dim,-1),value.movedim(dim,-1)
            torch.testing.assert_close(value[...,:a_end-tail],original[...,:a_end-tail],rtol=0,atol=0)
            torch.testing.assert_close(value[...,b_start+head:],original[...,b_start+head:],rtol=0,atol=0)
            self.assertTrue(torch.any(value[...,a_end-tail:b_start+head] != original[...,a_end-tail:b_start+head]))

    def test_seed_is_new_stable_on_retry_and_distinct_per_segment(self):
        request=uuid4().hex
        a=review.reroll_seed(request,"source:1",12)
        self.assertEqual(a,review.reroll_seed(request,"source:1",12))
        self.assertNotEqual(a,review.reroll_seed(request,"bridge:1",12))
        self.assertNotEqual(a,review.reroll_seed(request,"source:1",a))

    def make_review_run(self, root):
        full = self.fixture.clip(787, .1)
        full["vaes"] = [["same", 1]] * 2
        refs = [self.fixture.clip(124, .1 + i/10) for i in range(4)]
        for i, ref in enumerate(refs):
            ref["vaes"] = full["vaes"]
            ref["latent"] = review.source_slice(full['latent'], self.segments[i*2])
        sources = []
        for source, ref in zip(self.sources, refs):
            saved = self.save_source(ref['latent'], root, source['video'], ref)
            sources.append({**source, **saved.ui['h3_clip'][0]})
        request = dict(session=uuid4().hex, id=uuid4().hex)
        path = review.state_path(request)
        manifest = review.save_initial(full['latent'], full['vaes'], self.segments,
            {f'source:{i}': (ref, source['sidecar']) for i,(ref,source) in enumerate(zip(refs,sources))}, path)
        state = dict(format=review.REVIEW_FORMAT, sources=sources, bridges=self.bridges,
            request_id=request['id'], original=manifest, current=manifest, report="Initial chain")
        review.write_state(state, path)
        positive = [[torch.zeros(1), {review.SCHEDULE_KEY: dict(frame_chain=True, entries=[[torch.zeros(1),{}]]*7)}]]
        inputs = dict(source_model=None, source_noise=SimpleNamespace(seed=100), source_sampler=None, source_sigmas=None,
            source_positive=positive, source_latent=refs[0]["latent"], model=None, noise=SimpleNamespace(seed=200),
            sampler=None, sigmas=None, clip=image_tests.ImageClip(), video_vae=None, audio_vae=None, filename_prefix="sources")
        return full, refs, sources, request, path, dict(session=request["session"], sampling=inputs, settings=SETTINGS)

    def save_source(self, latent, root, name, reference):
        video=Path(root)/name
        sidecar=video.with_suffix('.h3.safetensors')
        storage.save_file({key: value.contiguous() for key,value in zip(('video','audio'),av_streams(latent))},str(sidecar))
        return io.NodeOutput({**reference,'latent':latent},ui={'h3_clip':[dict(video=video.name,sidecar=sidecar.name)]})

    def test_last_source_repairs_only_last_bridge_end_and_replays_without_sampling(self):
        with TemporaryDirectory() as root, patch.object(review.folder_paths,"get_temp_directory",return_value=root), \
                patch.object(review.folder_paths,"get_output_directory",return_value=root), \
                patch.object(review.H3SegmentReview,"hidden",SimpleNamespace(prompt={},extra_pnginfo={})), \
                patch.object(review,"check_batch"), patch.object(bridge,"vae_identity",return_value=["same",1]):
            full, refs, sources, request, path, data = self.make_review_run(root)
            store = {s['video']: ref for s, ref in zip(sources, refs)}
            def refresh(latent, ref, vae, bind):
                return {**ref, "latent": latent, "geometry": clip_geometry(latent)}
            def sample(model, positive, noise, sampler, sigmas, latent, seed):
                masks = latent.get('noise_mask')
                return {"samples": review.comfy.nested_tensor.NestedTensor(tuple(
                    x + .5 * (mask != 0) for x, mask in zip(av_streams(latent), masks.tensors if masks is not None else (1, 1))))}
            def saved(latent, *args):
                result = self.save_source(latent,root,'rerolled.mp4',refs[3])
                store[result.ui['h3_clip'][0]['video']] = result.result[0]
                return result
            with patch.object(review,"read_clip",side_effect=lambda path:store[path]), \
                    patch.object(review,"save_result",side_effect=saved) as save, \
                    patch.object(review,"refresh_clip",side_effect=refresh), \
                    patch.object(review,"sample_seed",side_effect=sample) as sampling:
                initial = review.H3SegmentReview.execute(data)
                sampling.assert_not_called()
                self.assertEqual(len(initial.result), 1)
                request.update(id=uuid4().hex, selected=['source:3'])
                result = review.H3SegmentReview.execute(data, json.dumps(request))
                self.assertEqual(sampling.call_count, 2)
                self.assertEqual(save.call_count, 1)  # Source sidecar only; no full-video export here.
                payload = result.ui['h3_segment_review'][0]
                self.assertEqual(payload['segments'][5]['repair_sides'], ['b'])
                self.assertNotIn('media', payload)
                a, b = self.segments[4], self.segments[6]
                middle_row = (a['video_end'] + b['video_start']) // 2
                middle_frame = middle_row // 5 * 17 + sum(review.FRAME_PER_TOKEN[:middle_row % 5])
                for old, new, dim, boundary in zip(av_streams(full['latent']), av_streams(result.result[0]), (2,-1), (middle_row,review.audio_tick(middle_frame))):
                    old, new = old.movedim(dim,-1), new.movedim(dim,-1)
                    torch.testing.assert_close(new[...,:boundary],old[...,:boundary],rtol=0,atol=0)
                    self.assertTrue(torch.any(new[...,boundary:] != old[...,boundary:]))
                review.H3SegmentReview.execute(data, json.dumps(request))
                self.assertEqual(sampling.call_count, 2)
                self.assertFalse(list(path.parent.glob('*.safetensors')))
                accepted = path.read_text()
                request.update(id=uuid4().hex, selected=['bridge:2'])
                with patch.object(review,'save_changes',side_effect=OSError(f'test disk failure: {path}')):
                    with self.assertRaisesRegex(OSError,'update the H3 segment review') as failure:
                        review.H3SegmentReview.execute(data,json.dumps(request))
                self.assertNotIn(str(path.parent), str(failure.exception))
                self.assertEqual(path.read_text(),accepted)

    def test_partial_repair_masks_preserve_sources_and_the_opposite_half(self):
        full = self.fixture.source(787, .1)
        references = [self.fixture.clip(124,.1) for _ in range(4)]
        for ref in references:
            ref['vaes'] = [['same',1]]*2
        def refresh(latent, ref, vae, bind):
            return {**ref,'latent':latent,'geometry':clip_geometry(latent)}
        with patch.object(review,'refresh_clip',side_effect=refresh), patch.object(bridge,'vae_identity',return_value=['same',1]):
            _, target, plan = review.bridge_window(full,self.segments,1,references,image_tests.ImageClip(),None,None,
                {**SETTINGS,'editable_tail':0,'editable_head':0})
        a,b = self.segments[2],self.segments[4]
        for sides in [['a'],['b'],['a','b']]:
            repair = review.repair_window(full,target,plan,a,b,sides)
            sampled = {'samples': review.comfy.nested_tensor.NestedTensor(tuple(x+1 for x in av_streams(repair)))}
            protected = review.preserve_locked(sampled,repair)
            result = review.replace_bridge(full,protected,plan,b)
            for old,new,dim,start,end in zip(av_streams(full),av_streams(result),(2,-1),
                    (a['video_end'],a['audio_end']),(b['video_start'],b['audio_start'])):
                old,new = old.movedim(dim,-1),new.movedim(dim,-1)
                torch.testing.assert_close(new[...,:start],old[...,:start],rtol=0,atol=0)
                torch.testing.assert_close(new[...,end:],old[...,end:],rtol=0,atol=0)
                delta = new[...,start:end] != old[...,start:end]
                self.assertTrue(torch.any(delta))
                if sides == ['a']: self.assertFalse(torch.any(delta[...,-1]))
                if sides == ['b']: self.assertFalse(torch.any(delta[...,0]))

    def test_sampler_produces_two_outputs_without_a_full_video_save(self):
        with TemporaryDirectory() as root, patch.object(review.folder_paths,'get_temp_directory',return_value=root), \
                patch.object(review.folder_paths,'get_output_directory',return_value=root), \
                patch.object(review.H3SegmentChainSampler,'hidden',SimpleNamespace(prompt={},extra_pnginfo={},unique_id='43')):
            full,refs,sources,request,path,data = self.make_review_run(root)
            def saved(latent,*args):
                return self.save_source(latent,root,f'{uuid4().hex}.mp4',refs[0])
            with patch.object(review,'sample_seed',return_value=refs[0]['latent']) as sample, \
                    patch.object(review,'save_result',side_effect=saved) as save, \
                    patch.object(review.H3LatentBridgeChainSampler,'execute',return_value=io.NodeOutput(full['latent'],'done')):
                result = review.H3SegmentChainSampler.execute(**data['sampling'],**SETTINGS)
                self.assertEqual(sample.call_count,4)
                self.assertEqual(save.call_count,4)
                self.assertEqual(len(result.result),2)
                self.assertEqual(clip_geometry(result.result[0]),(787,96,64))
                self.assertFalse(result.ui)
                self.assertNotIn('request_json',[f.id for f in review.H3SegmentChainSampler.define_schema().inputs])

    def test_changed_last_pair_rerolls_only_that_source_and_keeps_prior_review_edits(self):
        with TemporaryDirectory() as root, patch.object(review.folder_paths,'get_temp_directory',return_value=root), \
                patch.object(review.folder_paths,'get_output_directory',return_value=root), \
                patch.object(review.H3SegmentReview,'hidden',SimpleNamespace(prompt={},extra_pnginfo={})), \
                patch.object(review,'check_batch'), patch.object(bridge,'vae_identity',return_value=['same',1]):
            original,refs,sources,request,path,data = self.make_review_run(root)
            # A previous review already changed source 2. Image replacement must preserve it.
            prior = review.replace_source(original['latent'],self.segments[2],self.fixture.source(124,.7))
            state=json.loads(path.read_text())
            request['id']=uuid4().hex
            state.update(request_id=request['id'],current=review.save_changes(prior,original['latent'],state['current'],path,{}))
            review.write_state(state,path)
            request.update(id=uuid4().hex,selected=['source:3'])
            entries=[[torch.tensor([float(i)]),{}] for i in range(7)]
            entries[6]=[torch.tensor([99.]),{}]
            positive=[[torch.zeros(1),{review.SCHEDULE_KEY:dict(frame_chain=True,entries=entries)}]]
            updated={**data['sampling'],'source_positive':positive}
            prompt={'47':dict(class_type='H3ExperimentsSegmentReview',inputs=dict(review_data=['43',1],request_json=json.dumps(request)))}
            with patch.object(review.H3SegmentChainSampler,'hidden',SimpleNamespace(prompt=prompt,extra_pnginfo={},unique_id='43')), \
                    patch.object(review,'sample_seed') as sample, patch.object(review,'save_result') as save, \
                    patch.object(review.H3LatentBridgeChainSampler,'execute') as chain:
                result=review.H3SegmentChainSampler.execute(**updated,**SETTINGS)
                sample.assert_not_called();save.assert_not_called();chain.assert_not_called()
            for expected,actual in zip(av_streams(original['latent']),av_streams(result.result[0])):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            new_data=result.result[1]
            self.assertEqual(new_data['session'],data['session'])
            self.assertIs(new_data['sampling']['source_positive'],positive)
            store={s['video']:ref for s,ref in zip(sources,refs)}
            def refresh(latent,ref,vae,bind):
                return {**ref,'latent':latent,'geometry':clip_geometry(latent)}
            def sample(model,positive,noise,sampler,sigmas,latent,seed):
                masks=latent.get('noise_mask')
                return {'samples':review.comfy.nested_tensor.NestedTensor(tuple(
                    x+.5*(mask!=0) for x,mask in zip(av_streams(latent),masks.tensors if masks is not None else (1,1))))}
            def saved(latent,*args):
                return self.save_source(latent,root,'new-source.mp4',refs[3])
            with patch.object(review,'read_clip',side_effect=lambda p:store[p]), patch.object(review,'refresh_clip',side_effect=refresh), \
                    patch.object(review,'sample_seed',side_effect=sample) as sampled, patch.object(review,'save_result',side_effect=saved):
                reviewed=review.H3SegmentReview.execute(new_data,json.dumps(request))
                self.assertEqual(sampled.call_count,2)
                self.assertIs(sampled.call_args_list[0].args[1][0],entries[6])
            for expected,actual,dim,end in zip(av_streams(prior),av_streams(reviewed.result[0]),(2,-1),
                                             (self.segments[4]['video_end'],self.segments[4]['audio_end'])):
                torch.testing.assert_close(actual.movedim(dim,-1)[...,:end],expected.movedim(dim,-1)[...,:end],rtol=0,atol=0)
            for expected,actual in zip(av_streams(original['latent']),av_streams(storage.assemble(state['original'],path))):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertFalse(list(path.parent.glob('*.safetensors')))

    def test_reuse_requires_a_pending_selection_on_this_sampler_and_unchanged_timeline_shape(self):
        with TemporaryDirectory() as root, patch.object(review.folder_paths,'get_temp_directory',return_value=root), \
                patch.object(review.folder_paths,'get_output_directory',return_value=root):
            full,refs,sources,request,path,data=self.make_review_run(root)
            inputs=dict(review_data=['43',1],request_json=json.dumps(request))
            prompt={'47':dict(class_type='H3ExperimentsSegmentReview',inputs=inputs)}
            def reuse(latent=None,settings=None):
                return review.requested_review(prompt,'43',[0,2,4,6],latent or data['sampling']['source_latent'],settings or SETTINGS)
            self.assertIsNone(reuse())  # Already accepted request, no selection.
            request.update(id=uuid4().hex,selected=['source:3'])
            inputs['request_json']=json.dumps(request)
            self.assertIsNotNone(reuse())
            self.assertIsNone(reuse(latent=self.fixture.source(107,.1)))
            self.assertIsNone(reuse(settings={**SETTINGS,'gap_frames':114}))
            inputs['review_data']=['99',1]
            self.assertIsNone(reuse())
            inputs['review_data']=['43',1]
            inputs['request_json']=''
            self.assertIsNone(reuse())


if __name__ == "__main__":
    unittest.main()
