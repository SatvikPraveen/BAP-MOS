"""Multi-organ dataset and the SAM baselines with box or point prompts.

    python -m bapmos.multiorgan.train_sam_multiorgan_decoder_box
    python -m bapmos.multiorgan.train_sam_multiorgan_decoder_points
"""

from bapmos.multiorgan.dataset_multi_organ import (
    MultiOrganDataset,
    multi_organ_collate_fn,
    sample_per_organ_points_with_negatives,
)

__all__ = [
    "MultiOrganDataset",
    "multi_organ_collate_fn",
    "sample_per_organ_points_with_negatives",
]
