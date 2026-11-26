from .latents.latent_composite import H3LatentCompositeMasked
from .latents.bridge_clip import H3LoadBridgeClip, H3SaveBridgeClip
from .sampling.bridge import H3AssembleBridge, H3PrepareBridge
from .sampling.seam_refinement import H3BridgeEndpointFrames, H3PrepareAVSeamRefinement
from .sampling.masked_guider import H3MaskedConditioningGuider
from .sampling.regional_attention import H3RegionalAttentionGuider
from .sampling.regional_interaction import H3RegionalInteractionGuider
from .sampling.continuation import H3ContinuationSampler, H3LoadContinuationState
from .sampling.modality_lora import H3ModalityLoRA
from .sampling.selective_lora import H3SelectiveLoRA
from .sampling.replay import H3ReplayCapture, H3ReplayProbe
from .masks.mask_profile import H3MaskProfile
from .masks.mask_profile_preview import H3MaskProfilePreview
from .conditioning.reference_blend import H3OmniReferenceBlend
from .conditioning.prompt_schedule import H3ContinuationPromptSchedule
from .conditioning.continuation_i2v import H3ContinuationI2VSchedule
from .conditioning.flf_chain import H3FLFContinuationSchedule
from .conditioning.flf_motion import H3FLFMotionContinuity
from .timeline.virtual_head_start import H3VirtualHeadStart
from .timeline.timeline_offset import H3GeneratedTimelineOffset
from .timeline.video_length import MiniMaxVideoLength
from .timeline.loop_output import H3LoopOutputTrim

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "H3ExperimentsSaveBridgeClip": H3SaveBridgeClip,
    "H3ExperimentsLoadBridgeClip": H3LoadBridgeClip,
    "H3ExperimentsPrepareBridge": H3PrepareBridge,
    "H3ExperimentsAssembleBridge": H3AssembleBridge,
    "H3ExperimentsBridgeEndpointFrames": H3BridgeEndpointFrames,
    "H3ExperimentsPrepareAVSeamRefinement": H3PrepareAVSeamRefinement,
    "H3ExperimentsReplayCapture": H3ReplayCapture,
    "H3ExperimentsReplayProbe": H3ReplayProbe,
    "H3ExperimentsModalityLoRA": H3ModalityLoRA,
    "H3ExperimentsSelectiveLoRA": H3SelectiveLoRA,
    "H3ExperimentsLatentCompositeMasked": H3LatentCompositeMasked,
    "H3ExperimentsMaskedConditioningGuider": H3MaskedConditioningGuider,
    "H3ExperimentsRegionalAttentionGuider": H3RegionalAttentionGuider,
    "H3ExperimentsRegionalInteractionGuider": H3RegionalInteractionGuider,
    "H3ExperimentsContinuationSampler": H3ContinuationSampler,
    "H3ExperimentsLoadContinuationState": H3LoadContinuationState,
    "H3ExperimentsContinuationPromptSchedule": H3ContinuationPromptSchedule,
    "H3ExperimentsContinuationI2VSchedule": H3ContinuationI2VSchedule,
    "H3ExperimentsFLFContinuationSchedule": H3FLFContinuationSchedule,
    "H3ExperimentsFLFMotionContinuity": H3FLFMotionContinuity,
    "H3ExperimentsMaskProfile": H3MaskProfile,
    "H3ExperimentsMaskProfilePreview": H3MaskProfilePreview,
    "H3ExperimentsOmniReferenceBlend": H3OmniReferenceBlend,
    "H3ExperimentsVirtualHeadStart": H3VirtualHeadStart,
    "H3ExperimentsGeneratedTimelineOffset": H3GeneratedTimelineOffset,
    "H3ExperimentsVideoLength": MiniMaxVideoLength,
    "H3ExperimentsLoopOutputTrim": H3LoopOutputTrim,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ExperimentsSaveBridgeClip": "H3 Save Bridge Clip (Beta)",
    "H3ExperimentsLoadBridgeClip": "H3 Load Bridge Clip (Beta)",
    "H3ExperimentsPrepareBridge": "H3 Prepare AV Bridge (Beta)",
    "H3ExperimentsAssembleBridge": "H3 Assemble AV Bridge (Beta)",
    "H3ExperimentsBridgeEndpointFrames": "H3 Bridge Endpoint Frames (Beta)",
    "H3ExperimentsPrepareAVSeamRefinement": "H3 Prepare AV Seam Refinement (Beta)",
    "H3ExperimentsReplayCapture": "H3 Replay Capture (Beta)",
    "H3ExperimentsReplayProbe": "H3 Replay Probe (Beta)",
    "H3ExperimentsModalityLoRA": "H3 Modality LoRA (Beta)",
    "H3ExperimentsSelectiveLoRA": "H3 Selective LoRA (Beta)",
    "H3ExperimentsLatentCompositeMasked": "H3 Latent Composite Masked",
    "H3ExperimentsMaskedConditioningGuider": "H3 Masked Conditioning Guider",
    "H3ExperimentsRegionalAttentionGuider": "H3 Regional Attention Guider (Beta)",
    "H3ExperimentsRegionalInteractionGuider": "H3 Regional Interaction Guider (Beta)",
    "H3ExperimentsContinuationSampler": "H3 Continuation Sampler (Beta)",
    "H3ExperimentsLoadContinuationState": "H3 Load Continuation State (Beta)",
    "H3ExperimentsContinuationPromptSchedule": "H3 Continuation Prompt Schedule (Beta)",
    "H3ExperimentsContinuationI2VSchedule": "H3 Continuation I2V Schedule (Beta)",
    "H3ExperimentsFLFContinuationSchedule": "H3 FLF Continuation Schedule (Beta)",
    "H3ExperimentsFLFMotionContinuity": "H3 FLF Motion Continuity (Beta)",
    "H3ExperimentsMaskProfile": "H3 Mask Profile",
    "H3ExperimentsMaskProfilePreview": "H3 Mask Profile Preview",
    "H3ExperimentsOmniReferenceBlend": "H3 Omni Reference Blend",
    "H3ExperimentsVirtualHeadStart": "H3 Virtual Head Start",
    "H3ExperimentsGeneratedTimelineOffset": "H3 Generated Timeline Forward Offset (Beta)",
    "H3ExperimentsVideoLength": "Minimax Video Length",
    "H3ExperimentsLoopOutputTrim": "H3 Loop Output Trim (Beta)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
