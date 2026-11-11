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
