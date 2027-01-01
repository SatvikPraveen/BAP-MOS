"""Baselines trained on the same data.

unet           multiclass U-Net from segmentation_models_pytorch
nnunet         nnU-Net v2 with our splits, schedule and checkpoint rule
sam            SAM ViT-B with box or point prompts, only the mask decoder is trained
medsam         the same with MedSAM weights and box prompts
single_organ   SAM trained on one organ at a time (Table I)

They all use CE + Dice. The boundary loss is only for BAP-MOS (see losses/loss_policy.py).
Commands are in docs/RUNNING.md.
"""
