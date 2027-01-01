"""Names and paths for the earlier ablation runs.

The training code is in bapmos.legacy.optimization.trainer. See docs/EXPERIMENT_LADDER.md.
"""

from .paths import (
    ABLATION_LOG_ROOT,
    ABLATION_RUN_ROOT,
    default_ablation_run_name_prefix,
)

__all__ = [
    "ABLATION_LOG_ROOT",
    "ABLATION_RUN_ROOT",
    "default_ablation_run_name_prefix",
]
