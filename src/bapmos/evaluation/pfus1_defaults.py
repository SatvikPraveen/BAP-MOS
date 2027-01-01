"""Shared defaults for stratified test exports under `inference_output/`.

Canonical viz protocol: see `bapmos.evaluation.export_protocol`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from bapmos.evaluation.export_protocol import (
    DEFAULT_VIZ_PDF_MAX,
    export_viz_protocol_kwargs,
)

# old name
DEFAULT_PFUS1_VIZ_PER_PATIENT = DEFAULT_VIZ_PDF_MAX


def export_viz_kwargs_for_data_root(
    data_root: Union[str, Path],
    *,
    per_patient_max: Optional[int] = None,
    viz_pdf_max: Optional[int] = None,
) -> Dict[str, Any]:
    """Image settings for export_stratified_test_bundle.

    Images for the first viz_pdf_max slices (10 by default), metrics for all. per_patient_max is ignored;
    it is still accepted because older commands pass it.
    """
    del data_root, per_patient_max  # corpus-agnostic protocol
    return export_viz_protocol_kwargs(viz_pdf_max=viz_pdf_max)
