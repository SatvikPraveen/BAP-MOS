"""MedSAM baseline: SAM ViT-B with MedSAM weights, fine-tuned with box prompts.

Only the mask decoder is trained, with CE + Dice. This is not MedSAM used as it is.
The MedSAM encoder weights are loaded again when resuming and at test time, because the
checkpoints only hold the decoder.

Run verify_weights first. For the Zenodo medsam_vit_b.pth it should report about 0-10 missing keys.
"""

from bapmos.external_baselines.medsam_init.weight_loader import (
    MedsamLoadReport,
    apply_medsam_encoder_init,
    is_medsam_init_config,
    verify_medsam_checkpoint,
)

__all__ = [
    "MedsamLoadReport",
    "apply_medsam_encoder_init",
    "is_medsam_init_config",
    "verify_medsam_checkpoint",
]
