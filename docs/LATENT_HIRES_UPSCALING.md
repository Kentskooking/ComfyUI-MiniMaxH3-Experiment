# MiniMax H3 Latent Hires-Fix & Flow Continuation Upscaling

Reference record of the native latent-space upscaling research, validated recipes, nodes, tests, and workflows built in December 2026 on the Blackwell PRO 5000 (72 GB, port `8188`) and RTX 4090 (port `8288`).

## Why Native H3 Latent Hires-Fix Works

1. **Area-normalized RoPE (`comfy/ldm/minimax/model.py`)**: H3 normalizes spatial RoPE coordinates by `sqrt(h * w)`, so upscaling a draft video latent lands tokens on the exact same spatial coordinate frame at higher density instead of tiling or zooming.
2. **Single-decode 3D-Conv projection**: `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (`models/latent_upscale_models/`) upscales `[1, 24, T, H/16, W/16]` directly to any multiple-of-32 target with zero intermediate pixel encode/decode round-trips — avoiding the severe red crush (`-22` to `-29` R) seen with double-VAE passes or distilled `fast_h3_vae_v2_24l`, and avoiding the plastic/over-sharpened artifacts of Open-H3-IC, LTX 2.5, and SeedVR2.
3. **Full-resolution keyframe re-anchoring with zero Qwen reload**: Qwen3-VL vision embeddings are resolution-independent, so Pass 2 reuses Pass 1's cached Qwen embeddings while re-encoding the original high-res source photos directly with `video_vae` at target 2K resolution.

## Hard Rules & Proven Limits

- **4× area ceiling (`upscale_area_factor <= 4.0`, 2× width × 2× height, 32px grid)**: Works cleanly across `0.25 MP -> 1.0 MP`, `0.4 MP -> 1.6 MP`, and `0.5 MP -> 2.0 MP` (e.g. `544x960 -> 1088x1920`, `640x832 -> 1280x1664`). Exceeding 4× area breaks down beyond the 3D-Conv upscaler's learned 2× linear scale.
- **Never run 8-step Turbo from `sigma = 1.0` natively at 2K**: Full-denoise 2K with 8-step Turbo introduces chromatic red speckle on skin/saturated areas. Always draft at `<= 0.5 MP` and refine at 2K from a mid-trajectory split `x0` at `sigma <= 0.85`.
- **Keep the Pass 2 model stack clean**: Use **Base H3 + Turbo 8-step LoRA (`1.0`, `1.0 -> 0.0`) + Selective 2K Refiner LoRA (`0.5`, blocks 25–49 MLP, `bypass=True`, `0.85 -> 0.0`) + `MiniMaxH3SigmaShift` (matching Pass 1, e.g. `8.0 / 3.0`) + SageAttention**. Omit Pass 1 motion/audio LoRAs (`H3_Anim2D_Motion_V1`, `H3AudioEnvelopeLoRA`, `H3AudioCFG`, `H3StyleAnchor`) on Pass 2 — Pass 1 already locks motion and timing by the split step.
- **Final decode VAE**: `minimax_h3_video_vae_int8_convrot.safetensors` (~12s) matches `minimax_h3_video_vae_fp16.safetensors` (~17s) visually with clean colors; avoid `fast_h3_vae_v2_24l` for final 2K masters.
- **Pass 1 cache reuse**: Keep Pass 1's seed `fixed` and gate Pass 2 behind lazy `ComfySwitchNode`s so drafting at `0.5 MP` skips Pass 2 completely (`0s`), and flipping `ENABLE 2K UPSCALE = True` hits Pass 1 RAM cache in `0s`.

## Proven Split-Step & Sigma Schedules (`I2V - Safe Surreal`, `sv=8, sa=3`)

| Pass 1 Mode | Split Capture Step | Split Sigma | Pass 2 Sampler & Sigmas |
| --- | --- | --- | --- |
| **8-step Turbo** (`euler`) | **Step 5** (`capture_split_step=5`) | `0.7999` | Turbo 8-step + `euler`, last **3** steps (`SplitSigmas(5).low_sigmas`: `0.7999, 0.6966, 0.4928, 0`) |
| **20-step Base** (`euler` / `er_sde`) | **Step 11** (`capture_split_step=11`) | `0.8429` | Turbo 8-step + `euler`, **4** steps (`ManualSigmas`: `0.8429, 0.6316, 0.38, 0.16, 0`) |

## Multi-Cycle Flow Continuation Hires-Fix (Implemented)

Because multi-cycle Flow Continuation needs each cycle's finished `sigma = 0` tail to start the next cycle, mid-trajectory upscaling is done via **per-cycle split capture + per-cycle windowed 2K refinement**:

1. **Pass 1 (`H3ExperimentsFlowContinuationSampler`)**: Set optional `capture_split_step` (`5` for 8-step Turbo, `11` for 20-step). After that step on every cycle, the sampler captures the unscaled clean `x0` prediction (`process_latent_out(x0.cpu())`) onto CPU inside `continuation_state["split_hires"]` while finishing Pass 1 normally so all downstream cycles get full denoised context. (`sampling/continuation.py` `save_state()` excludes `split_hires` tensors from checkpoint JSON metadata.)
2. **Full-Res Source Retention (`H3ExperimentsFLFContinuationSchedule`)**: Stores compact CPU `uint8` copies of raw input photos in `schedule["source_images_u8"]`.
3. **Pass 2 (`H3ExperimentsFlowContinuationHiresPass` in `sampling/flow_hires.py`)**:
   - Re-encodes each unique raw FLF photo once at target 2K resolution via `video_vae` (zero Qwen3-VL reload; does not mutate Pass 1's cached conditioning).
   - 3D-Conv upscales all cycles' captured split video latents upfront in one GPU load of `upscale_model`.
   - Runs a single DiT residency across all cycles using `_FlowContinuationSamplerImpl`:
     - **Cycle 1**: starts from upscaled Cycle 1 split `x0` (`m = 1.0`).
     - **Cycle 2+**: carries **2K Cycle `i-1`'s finished tail** across the Diffusion-Forcing prefix (`locked_frames` at `m = 0` + cosine ramp `0.157 -> 0.905`) and seeds the unconstrained `m = 1.0` body from Cycle `i`'s upscaled split `x0`.
     - **Closing loop cycle (`loop_all=True`)**: also carries **2K Cycle 1's finished opening** on the suffix, validates `check_flow_loop_suffix`, and returns a `H3_CONTINUATION_STATE` directly compatible with `H3ExperimentsLoopOutputTrim`.
   - **`audio_mode="lock_pass1"` (default)**: locks Pass 1's finished `sigma = 0` audio across every cycle (`audio_mask = 0`, honoring Pass 1's `opening_editable_a` for `song_audio` / `loop_audio_bridge`), guaranteeing exact audio parity while still feeding clean audio conditioning to the video stream.

To keep a Multi Image Flow draft across sessions, use [H3 Save Continuation State](NODES.md#h3-save-continuation-state-beta)
on the Pass 1 branch. Automatic checkpoints only save the finished latents and resume metadata.

### Live Validation Result (Dec 25, 2026 — Blackwell PRO 5000)

- **Case**: 4-image `3:4` FLF seamless loop (`length = 73`, `loop_all = True`, 238 trimmed frames / 9.92s @ 24 fps, `640x832` 0.53 MP → `1280x1664` 2.13 MP, 8-step Turbo split @ step 5 + 3 Pass 2 steps).
- **Files under the output folder**
  - 2.0 MP master `video/H3_FlowHires_Test_Hires_2MP_00001_.mp4`
  - 0.5 MP draft `video/H3_FlowHires_Test_Draft_05MP_00001_.mp4`
- **Measured metrics**:
  - Pass 1 sampling: `2m 04s` (`28s / 27s / 27s / 41s`); Pass 2 sampling: `4m 22s` (`57s / 56s / 56s / 93s`); Pass 2 prep (4 full-res VAE encodes + 4× 3D-Conv upscales): `~14s`, zero Qwen reload.
  - Detail: **4.00× Laplacian variance** (`27.9 -> 111.4`), clean macro textures, zero speckle.
  - Color lock: mean delta across 238f `dR = +2.01, dG = +0.17, dB = +0.01`.
  - Seams & loop: `locked-prefix` and `locked-opening` max error = `0` on every Pass 2 cycle; loop wrap MAD `23.65` (draft `23.87`).
  - Audio (`lock_pass1`): `MAD = 0.00000`, `corr = 1.000000` across all 317,440 samples.

## File & Workflow Map

### Code and tests in the Git checkout
- `sampling/flow_hires.py` — `H3ExperimentsFlowContinuationHiresPass` (`H3 Flow Continuation Hires Pass (Beta)`).
- `sampling/video_flow_hires.py` — `H3ExperimentsVideoFlowHiresPass` (`H3 Video Flow Hires Pass (Beta)`), per-transition 2K latent hires-fix for `H3VideoFlowSampler` (`capture_split_step` + `source_frames_u8` in `conditioning/video_flow.py`).
- `sampling/flow_continuation.py` — `H3ExperimentsFlowContinuationSampler` optional `capture_split_step`.
- `sampling/video_flow_sampler.py` — `H3ExperimentsVideoFlowSampler` optional `capture_split_step`.
- `sampling/continuation.py` — `save_state()` excludes non-JSON `split_hires` tensors.
- `conditioning/flf_chain.py` — `H3FLFContinuationSchedule` retains CPU `uint8` `source_images_u8`.
- `latents/hires_sidecar.py` — `H3ExperimentsSaveHiresSidecar` / `H3ExperimentsLoadHiresSidecar` for saving deferred single-clip split-step latents + Qwen cond + sigmas to disk.
- `tests/test_flow_hires.py` (6 unit tests), `tests/test_video_flow_hires.py` (4 unit tests), and `tests/test_hires_sidecar.py` (7 unit tests).

### Example workflows

The [multi-image](../example_workflows/H3_Multi_Image_Flow.json),
[audio-reactive](../example_workflows/H3_Multi_Image_Flow_Audio_Reactive.json)
and [multi-video](../example_workflows/H3_Multi_Video_Flow.json) examples
include optional hires passes. See the [setup notes](../example_workflows/README.md).

### Local validation workflows (not bundled)
- `H3_Multi_Image_Flow_Audio_Reactive_HiresSwitch.json` — Built directly on `example_workflows/H3_Multi_Image_Flow_Audio_Reactive.json` with a right-hand `2K Flow Hires Add-On (Beta)` group (`ENABLE 2K UPSCALE` lazy switch, independent `Pass 2 Seed`, auto 5/11 split sync).
- `H3_Multi_Video_Flow_2K_HiresSwitch.json` — Multi-Video Flow workflow with a right-hand `6. 2K Video Flow Hires Add-On (Beta)` panel (`0.56 MP` draft `73f` bridges → `1152x2048` 2K master anchored to original 2K clips, lazy `ENABLE 2K UPSCALE` switch, independent `Pass 2 Seed`).
- `H3_FLF_Audio_Reactive_Switch_Upscale.json` — Single-clip FLF audio-reactive workflow with lazy 2K switch, 20-step mode toggle, and 3 independent fixed seeds.
- `H3_FLF_Audio_Reactive_Split11.json` — Single-clip FLF audio-reactive workflow wired to `H3SaveHiresSidecar` at split step 11.

### Local research artifacts (not bundled)
- `h3_realstack_hiresfix_research_report.md` — 0.4/0.5 MP to 2K ablation report and proof crops.
- `recon_00036_2k_master_report.md` — 2K multi-act reconstruction report.
- `scratch/flow_hires_inspect/` — native crop comparisons from the four-image validation run.
