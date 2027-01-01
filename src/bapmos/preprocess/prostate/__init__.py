"""Prostate preprocessing: masks from RTSTRUCT, splits, and the pooled dataset.

python -m bapmos.preprocess.prostate builds data/prostate/pooled/. The steps before it are
run_rtstruct_masks and create_stratified_splits. See docs/PREPROCESS.md.
"""

from bapmos.preprocess.prostate.build_pooled import build_pooled, main

__all__ = ["build_pooled", "main"]
