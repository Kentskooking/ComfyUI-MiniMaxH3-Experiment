import torch

from comfy_api.latest import io

NODE_ID = "H3ExperimentsCustomSigmas"
CATEGORY = "MiniMax H3 Experiments/sampling"

# Each preset stores a 20-step reference sigma curve (21 positive knots; final entry is
# overwritten to 0.0 after optional log-linear interpolation) paired with the matching
# ModelSamplingMiniMaxH3 (shift_video, shift_audio) values.
SIGMA_PRESETS = {
    "T2V - Max Surreal (shift 6, denoise 0.75)": {
        "sigmas": (
            0.9450, 0.9345, 0.9232, 0.9108, 0.8974, 0.8825, 0.8662, 0.8481,
            0.8279, 0.8053, 0.7797, 0.7506, 0.7171, 0.6783, 0.6326, 0.5782,
            0.5123, 0.4308, 0.3273, 0.1916, 0.0900,
        ),
        "shift_video": 6.0,
        "shift_audio": 3.0,
    },
    "T2V - Balanced (shift 7, denoise 0.80)": {
        "sigmas": (
            0.9655, 0.9568, 0.9474, 0.9370, 0.9256, 0.9130, 0.8991, 0.8835,
            0.8660, 0.8462, 0.8235, 0.7975, 0.7671, 0.7313, 0.6885, 0.6364,
            0.5714, 0.4884, 0.3784, 0.2258, 0.1000,
        ),
        "shift_video": 7.0,
        "shift_audio": 3.0,
    },
    "T2V - Safest (shift 8, denoise 0.85)": {
        "sigmas": (
            0.9757, 0.9682, 0.9600, 0.9512, 0.9413, 0.9302, 0.9182, 0.9045,
            0.8889, 0.8716, 0.8512, 0.8276, 0.8005, 0.7674, 0.7273, 0.6788,
            0.6160, 0.5333, 0.4232, 0.2597, 0.1200,
        ),
        "shift_video": 8.0,
        "shift_audio": 3.0,
    },
    "I2V - Surreal (shift 7, 1.0 anchor)": {
        "sigmas": (
            1.0000, 0.9680, 0.9589, 0.9490, 0.9380, 0.9260, 0.9125, 0.8975,
            0.8805, 0.8613, 0.8394, 0.8140, 0.7844, 0.7493, 0.7071, 0.6555,
            0.5908, 0.5073, 0.3955, 0.2381, 0.0500,
        ),
        "shift_video": 7.0,
        "shift_audio": 3.0,
    },
    "I2V - Safe Surreal (shift 8, 1.0 anchor)": {
        "sigmas": (
            1.0000, 0.9780, 0.9702, 0.9617, 0.9522, 0.9418, 0.9301, 0.9170,
            0.9021, 0.8851, 0.8656, 0.8429, 0.8161, 0.7841, 0.7451, 0.6966,
            0.6347, 0.5528, 0.4393, 0.2719, 0.0500,
        ),
        "shift_video": 8.0,
        "shift_audio": 3.0,
    },
}

PRESET_NAMES = list(SIGMA_PRESETS.keys())
DEFAULT_PRESET = "T2V - Balanced (shift 7, denoise 0.80)"


def loglinear_interp(sigmas: torch.Tensor, num_points: int) -> torch.Tensor:
    """Log-linearly resample a decreasing positive sigma schedule to num_points."""
    if num_points < 2:
        raise ValueError(f"num_points must be at least 2, got {num_points}.")
    ys = torch.log(sigmas.to(torch.float64).flip(0))
    pos = torch.linspace(0.0, float(ys.numel() - 1), num_points, dtype=torch.float64)
    idx0 = pos.floor().long().clamp(max=ys.numel() - 2)
    frac = pos - idx0.to(torch.float64)
    interped = torch.lerp(ys[idx0], ys[idx0 + 1], frac)
    return torch.exp(interped).flip(0).to(torch.float32)


def build_preset_sigmas(preset: str, steps: int) -> tuple[torch.Tensor, float, float]:
    if preset not in SIGMA_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of: {', '.join(PRESET_NAMES)}.")
    steps = int(steps)
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}.")

    entry = SIGMA_PRESETS[preset]
    sigmas = torch.tensor(entry["sigmas"], dtype=torch.float32)
    target_len = steps + 1
    if sigmas.numel() != target_len:
        sigmas = loglinear_interp(sigmas, target_len)
    else:
        sigmas = sigmas.clone()
    sigmas[-1] = 0.0
    return sigmas, float(entry["shift_video"]), float(entry["shift_audio"])


class H3CustomSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Custom Sigmas",
            search_aliases=["custom sigmas", "minimax sigmas", "surreal sigmas", "h3 sigmas"],
            category=CATEGORY,
            description=(
                "Preset MiniMax H3 T2V and I2V custom sigma schedules with log-linear step "
                "interpolation and matched shift_video / shift_audio float outputs for "
                "ModelSamplingMiniMaxH3."
            ),
            inputs=[
                io.Combo.Input(
                    "preset",
                    options=PRESET_NAMES,
                    default=DEFAULT_PRESET,
                    tooltip="T2V presets start below 1.0 to loosen high-noise layout lock; I2V presets include a 1.0 anchor step to preserve first-frame continuity.",
                ),
                io.Int.Input(
                    "steps",
                    default=20,
                    min=1,
                    max=200,
                    step=1,
                    tooltip="Number of sampling steps. Returns exact preset values at 20 steps or log-linearly interpolates to steps + 1 sigmas ending at 0.0.",
                ),
            ],
            outputs=[
                io.Sigmas.Output(
                    display_name="sigmas",
                    tooltip="Decreasing sigma schedule (length steps + 1, ending at 0.0) for SamplerCustomAdvanced.",
                ),
                io.Float.Output(
                    display_name="shift_video",
                    tooltip="Matched video flow shift to wire into ModelSamplingMiniMaxH3 (shift_video).",
                ),
                io.Float.Output(
                    display_name="shift_audio",
                    tooltip="Matched audio flow shift (3.0) to wire into ModelSamplingMiniMaxH3 (shift_audio).",
                ),
            ],
        )

    @classmethod
    def execute(cls, preset=DEFAULT_PRESET, steps=20) -> io.NodeOutput:
        sigmas, shift_video, shift_audio = build_preset_sigmas(preset, steps)
        return io.NodeOutput(sigmas, shift_video, shift_audio)
