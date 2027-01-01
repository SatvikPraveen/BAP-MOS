"""nnU-Net v2 baseline.

nnU-Net itself runs from its own environment (requirements_nnunet.txt). This package exports our
data to its format, adds a trainer with our schedule, splits and checkpoint rule, and scores the
predictions like every other method. The loss stays nnU-Net's own Dice + CE.

    python -m bapmos.external_baselines.nnunet2d.export_nnunet_dataset --data_root data/prostate/pooled --dataset_id 505
    nnUNetv2_plan_and_preprocess -d 505 --verify_dataset_integrity
    nnUNetv2_train 505 2d 0 -tr nnUNetTrainerBapMosProtocol
"""
