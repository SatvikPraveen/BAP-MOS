"""Score every method at the size of the original annotation.

SAM predicts at 256 x 256 and U-Net at its input size, so predictions are enlarged with nearest
neighbour first. The annotation is never resized. Scoring at 256 x 256 with the original pixel
spacing would give wrong distances in mm.
"""

from __future__ import annotations

import cv2
import numpy as np

EVALUATION_GRID = "native_reference_grid"


def to_reference_grid(pred_labels: np.ndarray, reference_labels: np.ndarray) -> np.ndarray:
    """Return `pred_labels` as a `uint8` label map on `reference_labels`' grid.

    Nearest-neighbour interpolation keeps class ids intact. A prediction already on
    the reference grid is returned unchanged (as `uint8`).
    """
    pred = np.asarray(pred_labels)
    ref = np.asarray(reference_labels)
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValueError(
            f"expected 2-D label maps, got prediction {pred.shape} and reference {ref.shape}"
        )
    if pred.size:
        if not np.array_equal(pred, np.round(pred)):
            raise ValueError("prediction must hold integer class ids")
        if pred.min() < 0 or pred.max() > 255:
            raise ValueError(
                f"class ids must lie in [0, 255], got [{pred.min()}, {pred.max()}]"
            )
    pred = pred.astype(np.uint8, copy=False)
    if pred.shape == ref.shape:
        return pred
    height, width = ref.shape
    return cv2.resize(pred, (width, height), interpolation=cv2.INTER_NEAREST)
