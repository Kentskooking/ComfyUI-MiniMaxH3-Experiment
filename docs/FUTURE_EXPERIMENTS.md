# Future experiments

## Per-transition FLF window lengths — deferred

Requested 2026-11-10. Record only; do not implement yet. Allow each transition
in H3 FLF Continuation Schedule (Beta) to use its own generation length.

- Add **uniform length** directly below **shared prompt**, enabled by default
  to preserve the existing shared length and saved workflows.
- When disabled, show a length control for each outgoing image transition:
  N images have N-1 lengths, with none under the final image. Reuse Minimax
  Video Length's valid-frame snapping, arrows and linked seconds behavior.
- Preserve individual values across toggle changes, image-count changes and
  save/reload. Keep context overlap and editable-tail settings shared.

Lengths mean complete generation windows, including carried overlap. Use valid
H3 windows (`5 + 17*n`) longer than the overlap; with 39 context frames, the
smallest continuation window is 56 frames. Plan cumulative starts from the
preceding window minus context, rather than multiplying by one uniform stride.
For example, windows 107/141/73 with context 39 produce 243 output frames
(10.125 seconds at 24 fps).

Implementation needs scheduled window lengths, correctly sized AV latents per
cycle, cumulative image/audio/mask timing, and updated checkpoint/resume and
preparation-cache handling. Preserve direct latent carry, the local model
clock, editable tail and endpoint inset on every destination, including the final one.

Before enabling: verify unchanged uniform behavior, mixed shorter/longer
windows, AV boundary alignment, final-anchor placement, resume equivalence and
UI value persistence. This is a moderate backend extension, not just a UI
toggle; defer the added complexity until explicitly requested.

## Mix generated AV latents before decoding

Requested 2026-11-05. Generate two equal-length videos independently with
different starting/ending images, prompts or seeds. Save their final denoised
video and audio tensors before either VAE decoder runs. Load both results and
blend corresponding video tensors and audio tensors with independent ratios,
then decode the mixed result once. Keep the original tensors for repeat tests.

These are generated latent values, not model weights. Direct capture avoids
the decode/re-encode round trip of the earlier video-latent mixing experiment;
it does not establish a fundamentally different latent space or guarantee more
semantic interaction. Strange, incoherent or double-exposure results are useful
here: the goal is to see what happens, not require a coherent production result.

Start with matching model/VAE, resolution, length, latent layout and audio
timing. Test A-only, B-only and 50/50, then separate video/audio mix sweeps.
Capture the sampler's final joint AV result before decoding; the continuation
checkpoint path is an existing starting point for persistence. Do not change
the current image-context travel experiment for this idea.

Possible later experiment: capture intermediate noisy states at matching
denoising steps/sigmas, mix them, and resume sampling. Saving every state costs
more storage and needs sampler/sigma metadata; it does not automatically save
all attention activations or make the model's calculations reusable.

## First-Last-Frame Restyled Motion Transfer (and Chained Style-Morphing Video)

Requested 2026-11-28. Record only; do not build dedicated nodes/chaining yet.

Inspired by Wan's "restyle first frame" motion transfer (restyle frame 0 externally
with Nano Banana / depth / image-edit, then transfer that look onto the source
video's motion), extended to **both first and last frames** so style/character
transforms continuously along the underlying motion:

1. **Single-segment prototype (already testable with current RF-Inversion nodes):**
   - Invert the unstyled base motion video on base non-turbo **`minimax_h3_fl2va`**
     with `H3EncodeAVLatent` -> `H3RFInvertSampler` (`z_1` + `anchor_latent`).
   - Restyle Frame 0 (Style/Character A) and the final frame (Style/Character B)
     externally.
   - Run `H3RFEditSampler` conditioned on **`MiniMaxH3ImageToVideo`** with both
     restyled `first_frame` and `last_frame` connected, using `eta` + `eta_end`
     (early steps only, e.g. `0.0 -> 0.30`) so early denoising locks the source
     video's motion/camera while FL2VA's native start/end anchors morph Style A
     into Style B across the clip.
2. **Guided attention / smooth-transition follow-ups (if stock FL2VA snaps abruptly
   or source colors bleed through `anchor_latent`):**
   - **Temporal keyframe attention ramp:** Apply per-frame attention logit bias
     across `cond_0` (first-frame tokens) vs. `cond_1` (last-frame tokens) inside
     DiT self-attention (extending the `regional_attention.py` hook pattern) so
     target frames smoothly shift influence from Style A -> Style B on a
     controllable curve rather than snapping mid-clip.
   - **Structure-only / low-color-bleed guidance:** Optionally pair RF-Inversion
     with **MiniMax H3 Fun ControlNet** (depth/canny of the source motion clip) or
     frequency/channel-filtered `eta` guidance if raw VAE `anchor_latent` pulls too
     much of the unstyled video's original colors back in.
3. **Continuous multi-segment chaining:**
   - Slice a long base motion video into consecutive `17k + 5` windows sharing
     boundary keyframes (`K_0 -> K_1`, `K_1 -> K_2`, `K_2 -> K_3`, ...), each
     boundary restyled to a new style/character.
   - Invert each base motion window and run FLF restyled motion transfer per
     window, optionally combining with the pack's existing continuation/seam
     refinement (`sampling/seam_refinement.py` / `sampling/clip_chain.py`) so the
     underlying motion stays seamless while styles and characters transform
     continuously across the full video.
