"""Result tables: metrics of each seed, and mean and std over seeds 42, 43 and 44.

results/README.md shows the folders.
"""

from bapmos.results.layout import (
    PROSTATE_METHOD_IDS,
    BLADDER_METHOD_IDS,
    corpus_results_root,
    method_by_seed_dir,
    method_combined_dir,
)

__all__ = [
    "PROSTATE_METHOD_IDS",
    "BLADDER_METHOD_IDS",
    "corpus_results_root",
    "method_by_seed_dir",
    "method_combined_dir",
]
