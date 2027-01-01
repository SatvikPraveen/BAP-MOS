"""Baselines trained on the same data: U-Net, MedSAM and nnU-Net.

unet          multiclass U-Net from segmentation_models_pytorch
medsam_init   SAM ViT-B with MedSAM weights, only the mask decoder is trained, box prompts
nnunet2d      nnU-Net v2 with our splits, schedule and checkpoint rule

They all use CE + Dice. The boundary loss is only for BAP-MOS (see losses/loss_policy.py).
Commands are in docs/RUNNING.md.
"""
