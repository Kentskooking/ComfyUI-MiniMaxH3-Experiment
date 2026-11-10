# Future experiments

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
