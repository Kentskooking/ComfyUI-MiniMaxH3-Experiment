# Code map

Like ComfyUI's feature-based node modules, implementations are grouped by
function. This smaller pack uses five packages and one explicit registration
entry point. Node schemas and their nearby implementation stay together.

| Location | Responsibility |
| --- | --- |
| [`__init__.py`](../__init__.py) | Stable node IDs, display names, and `WEB_DIRECTORY`. |
| [`masks/`](../masks/) | Spatial mask profiles and preview images. Preserves the incoming frame count. |
| [`conditioning/`](../conditioning/) | Embedding averages, Omni reference blending, and temporal reference curves. |
| [`latents/`](../latents/) | Native AV/video latent compositing and frame-mask conversion to latent groups. |
| [`sampling/`](../sampling/) | Guiders, attention routing/cache, and continuation/checkpoint handling. |
| [`timeline/`](../timeline/) | Video length controls, virtual head start, and generated video/audio position offsets. |
| [`web/`](../web/) | Curve previews, synchronized offsets, and frame-boundary controls. |
| [`tests/`](../tests/) | Routing, tensor, sampler, persistence, and workflow-compatibility checks. |
| [`example_workflows/`](../example_workflows/) | Shareable workflow JSONs and their bundled mask asset. |

## Sampling experiments

- [`masked_guider.py`](../sampling/masked_guider.py): original prediction blend
  and embedding-overlap branches; averages use `conditioning/overlap_conditioning.py`.
- [`regional_attention.py`](../sampling/regional_attention.py): one joint
  evaluation, source routing, and the per-cycle attention-mask cache.
- [`regional_interaction.py`](../sampling/regional_interaction.py): adds the
  interaction slider to regional routing.
- [`continuation.py`](../sampling/continuation.py): advances mask windows and
  timeline positions, protects the previous AV prefix, samples the new suffix,
  and optionally saves/restores latent checkpoints. Optional `window_local`
  clock rebases every non-text attention segment by the same temporal offset,
  preserving relative AV/anchor positions and absolute audio-tick rounding.
  The existing model-patcher wrapper owns this; global bookkeeping is unchanged.
  FLF `loop_all` adds a two-sided closing target: carried past context and a
  copy of the opening AV context. Shared editable-tail settings open its leading
  edge with a reversed ramp (or flat strength); suffix checks cover only the
  remaining protected region. Each edge fits its native latent boundaries and
  absolute audio ticks. Closed checkpoints retain the full
  decode-safe timeline and record `loop_trim_frames`/`loop_window_frames`.
- [`prompt_schedule.py`](../conditioning/prompt_schedule.py): encodes per-branch
  prompts upstream. The continuation sampler selects entries by absolute cycle,
  rebuilds regional token lengths or masked overlap pairs, and invalidates text
  refinement/preparation when the selected embeddings change. No schedule leaves
  the previous sampling path intact. Optional token-overlap windows are prepared
  once by the sampler using its fitted context/window ratio; shared strip storage
  is released after copying the windows. `cycle_blend_weights` supplies normalized
  whole-text travel weights to `blend_cycle_prompts`; that plan uses sampler
  cycles independently of window/context lengths. `blend_cycle_images` uses the
  same timing with independent strength to mix matching Qwen visual prefixes.
  Both prepare once before sampling. Attention routing is unchanged.
- [`continuation_i2v.py`](../conditioning/continuation_i2v.py): combines native
  cycle-1 I2V setup with per-cycle Qwen image/text encoding. Uses the existing
  schedule selection path; later images never add VAE anchors.
  [`web/continuation_i2v.js`](../web/continuation_i2v.js) groups the native dynamic
  inputs into cycle sections and retains prompt drafts when the count changes.
- [`flf_chain.py`](../conditioning/flf_chain.py): native VAE/Qwen conditioning
  for consecutive image pairs. `frame_chain` schedules prepare absolute guide
  positions in `prepare_prompt_blends` using the actual sampler window/overlap.
  A shared endpoint sits at overlap index `context-1`, not window index zero.
  The existing sampler selects each pair without new encode/decode work.
  [`web/flf_chain.js`](../web/flf_chain.js) retains prompt drafts and places
  the native Autogrow image sockets beside their transition sections. Shared
  prompt mode uses one text draft for all pair-specific encodings; the frontend
  keeps controls above the sections and hides the unused prompt widgets.
- [`flf_motion.py`](../conditioning/flf_motion.py): optional signed endpoint
  inset metadata for FLF schedules; `prepare_prompt_blends` applies it to
  absolute anchor positions. No model patch or re-encoding is needed.
- [`video_length.py`](../timeline/video_length.py): snaps a window length to
  `5 + 17*n` and returns frames/seconds. `web/video_length.js` links the editable
  seconds display to the single saved frame input.
- [`loop_output.py`](../timeline/loop_output.py): removes the recorded opening
  overlap from decoded video/audio, once. Keep this after native decoders;
  cropping that overlap in latent space breaks their full-window frame grid.

Masks flow from `masks/` through ComfyUI's Conditioning Set Mask into the guider.
The continuation sampler selects each cycle's mask window. The `composite_mask`
helper in `latents/latent_composite.py` converts frame masks into H3 latent
groups; regional routing then pools them to attention patches. The mask cache
reuses routing biases, not model activations.

## Prompt and image travel work order

1. Implemented for testing: `spread` + `cycle_blend` interpolates whole text
   embeddings across sampler cycles, with slightly mixed endpoints. Existing
   `none` and `token_overlap` modes retain their behavior.
2. Implemented for testing: optional `image_blend` linearly mixes scheduled Qwen
   visual context at the same cycle positions, with independent strength.
   Matching contributing image layouts are required; carried AV latents and
   original VAE anchors remain separate from this image-context experiment.

## Validation

Unimplemented ideas are recorded in [future experiments](FUTURE_EXPERIMENTS.md).

From the ComfyUI checkout, using its verified project interpreter on Windows:

```powershell
& .\.venv\Scripts\python.exe .\custom_nodes\ComfyUI-MiniMaxH3-Experiments\tests\run_tests.py
```

The suite defaults to CPU and uses small native models. For approved GPU tests,
set `H3_EXPERIMENT_TEST_DEVICE` to the intended CUDA device. No model downloads
or full-size renders are needed for import/layout changes.

`tests/test_frame_controls.mjs` checks numeric snapping and arrow stepping with
Node's built-in test runner. Browser checks also cover native widget interaction
and FLF dynamic-input save/reload.

When moving code, update relative imports and test module paths together. Keep
root registration, node schemas, browser asset paths, and example workflows
stable. Backend changes take effect after ComfyUI restarts; coordinate that
restart with the user after active jobs finish.
