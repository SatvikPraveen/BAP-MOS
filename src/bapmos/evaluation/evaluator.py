"""Score slices organ by organ, then aggregate over slices and write the CSV files.

Distances are in the unit of pixel_spacing: mm for prostate, pixels for PFUS1 (spacing 1, 1)."""

import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from bapmos.evaluation.boundary_metrics import compute_all_metrics

# Optional parallel scoring: with BAPMOS_METRIC_WORKERS=N > 0, multiclass slices are queued in
# chunks and scored by N worker processes. Each (slice, organ) result comes from the same pure
# function on the same inputs and is appended in submission order, so per_slice_metrics is
# identical to serial scoring. Unset or 0 keeps the serial path.
_METRIC_CHUNK = 64
_POOL: Optional[ProcessPoolExecutor] = None


def _metric_workers() -> int:
    try:
        return max(0, int(os.environ.get("BAPMOS_METRIC_WORKERS", "0")))
    except ValueError:
        return 0


def _pool(n: int) -> ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("forkserver"))
    return _POOL


def _score_multiclass_slice(job):
    """Worker: metrics of one slice for each organ, in class_mapping order."""
    pred_multiclass, gt_multiclass, pixel_spacing, class_mapping, slice_idx, image_id = job
    out = []
    for class_id, organ_name in class_mapping.items():
        pred_mask = (pred_multiclass == class_id).astype(np.uint8)
        gt_mask = (gt_multiclass == class_id).astype(np.uint8)
        metrics = compute_all_metrics(pred_mask, gt_mask, pixel_spacing, organ_name)
        metrics["slice_idx"] = slice_idx
        metrics["image_id"] = image_id
        out.append(metrics)
    return out


class MetricsEvaluator:
    """Collects per-slice metrics for the given organs."""
    
    def __init__(
        self,
        pixel_spacing: Tuple[float, float] = (1.0, 1.0),
        organs: List[str] = None
    ):
        if organs is None:
            organs = ["Rectum", "Bladder", "PTV1"]
        
        self.pixel_spacing = pixel_spacing
        self.organs = organs
        
        self._per_slice_metrics = []  # List of dicts
        self._pending = []  # queued multiclass slices (parallel scoring only)

    @property
    def per_slice_metrics(self):
        """One dict per (slice, organ). Scores any queued slices first."""
        self._flush()
        return self._per_slice_metrics

    @per_slice_metrics.setter
    def per_slice_metrics(self, value):
        self._pending = []
        self._per_slice_metrics = value

    def _flush(self):
        if not self._pending:
            return
        jobs, self._pending = self._pending, []
        for rows in _pool(_metric_workers()).map(_score_multiclass_slice, jobs, chunksize=4):
            self._per_slice_metrics.extend(rows)
    
    def evaluate_slice(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        organ_name: str,
        slice_idx: int,
        image_id: str
    ):
        """Score one organ on one slice (binary masks)."""
        metrics = compute_all_metrics(
            pred_mask, gt_mask, self.pixel_spacing, organ_name
        )
        
        metrics["slice_idx"] = slice_idx
        metrics["image_id"] = image_id
        
        # Store (after any queued slices, so the order matches serial scoring)
        self.per_slice_metrics.append(metrics)
    
    def evaluate_multiclass_slice(
        self,
        pred_multiclass: np.ndarray,
        gt_multiclass: np.ndarray,
        slice_idx: int,
        image_id: str,
        class_mapping: Dict[int, str] = None
    ):
        """Score every organ on one slice (label maps).

        class_mapping is {class id: organ}, by default {1: "Rectum", 2: "Bladder", 3: "PTV1"}."""
        if class_mapping is None:
            class_mapping = {1: "Rectum", 2: "Bladder", 3: "PTV1"}

        if _metric_workers() > 0:
            self._pending.append(
                (np.asarray(pred_multiclass), np.asarray(gt_multiclass), self.pixel_spacing,
                 dict(class_mapping), slice_idx, image_id)
            )
            if len(self._pending) >= _METRIC_CHUNK:
                self._flush()
            return

        for class_id, organ_name in class_mapping.items():
            pred_mask = (pred_multiclass == class_id).astype(np.uint8)
            gt_mask = (gt_multiclass == class_id).astype(np.uint8)
            
            self.evaluate_slice(
                pred_mask, gt_mask, organ_name, slice_idx, image_id
            )
    
    def aggregate_metrics(self, organ_name: Optional[str] = None) -> Dict:
        """Aggregate over slices for one organ, or for all of them when organ_name is None.

        Gives mean, std, median, IQR and the 90th percentile (worst10) for HD95 and MSD, and mean, std
        and median for Dice and IoU. Distances only use slices where both masks are non-empty."""
        if organ_name is not None:
            metrics_list = [
                m for m in self.per_slice_metrics if m["organ"] == organ_name
            ]
        else:
            metrics_list = self.per_slice_metrics
        
        if len(metrics_list) == 0:
            return None
        
        valid_boundary = [m for m in metrics_list if m["valid_boundary"]]
        
        hd95_values = [m["hd95_mm"] for m in valid_boundary if m["hd95_mm"] is not None]
        msd_values = [m["msd_mm"] for m in valid_boundary if m["msd_mm"] is not None]
        
        dice_values = [m["dice"] for m in metrics_list]
        iou_values = [m["iou"] for m in metrics_list]
        
        n_slices = len(metrics_list)
        n_valid_boundary = len(valid_boundary)
        n_empty_pred = sum(m["empty_pred_failure"] for m in metrics_list)
        n_false_positive = sum(m["false_positive_empty_gt"] for m in metrics_list)
        
        empty_pred_rate = n_empty_pred / n_slices if n_slices > 0 else 0.0
        false_positive_rate = n_false_positive / n_slices if n_slices > 0 else 0.0
        
        result = {
            "organ": organ_name if organ_name else "all",
            "n_slices": n_slices,
            "n_valid_boundary": n_valid_boundary,
            "empty_pred_rate": empty_pred_rate,
            "false_positive_rate": false_positive_rate
        }
        
        if len(hd95_values) > 0:
            result["hd95_mm_mean"] = float(np.mean(hd95_values))
            result["hd95_mm_std"] = float(np.std(hd95_values))
            result["hd95_mm_median"] = float(np.median(hd95_values))
            result["hd95_mm_iqr"] = (
                float(np.percentile(hd95_values, 25)),
                float(np.percentile(hd95_values, 75))
            )
            result["hd95_mm_worst10"] = float(np.percentile(hd95_values, 90))
        else:
            result["hd95_mm_mean"] = None
            result["hd95_mm_std"] = None
            result["hd95_mm_median"] = None
            result["hd95_mm_iqr"] = (None, None)
            result["hd95_mm_worst10"] = None
        
        if len(msd_values) > 0:
            result["msd_mm_mean"] = float(np.mean(msd_values))
            result["msd_mm_std"] = float(np.std(msd_values))
            result["msd_mm_median"] = float(np.median(msd_values))
            result["msd_mm_iqr"] = (
                float(np.percentile(msd_values, 25)),
                float(np.percentile(msd_values, 75))
            )
            result["msd_mm_worst10"] = float(np.percentile(msd_values, 90))
        else:
            result["msd_mm_mean"] = None
            result["msd_mm_std"] = None
            result["msd_mm_median"] = None
            result["msd_mm_iqr"] = (None, None)
            result["msd_mm_worst10"] = None
        
        result["dice_mean"] = float(np.mean(dice_values))
        result["dice_std"] = float(np.std(dice_values))
        result["dice_median"] = float(np.median(dice_values))
        
        result["iou_mean"] = float(np.mean(iou_values))
        result["iou_std"] = float(np.std(iou_values))
        result["iou_median"] = float(np.median(iou_values))
        
        return result
    
    def export_per_slice_csv(self, output_path: Path):
        df = pd.DataFrame(self.per_slice_metrics)
        
        # Reorder columns for readability
        column_order = [
            "image_id", "slice_idx", "organ",
            "hd95_mm", "msd_mm", "boundary_dist_mm",
            "dice", "iou",
            "gt_empty", "pred_empty", "valid_boundary",
            "false_positive_empty_gt", "empty_pred_failure"
        ]
        
        column_order = [c for c in column_order if c in df.columns]
        df = df[column_order]
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Per-slice metrics saved to: {output_path}")
    
    def export_summary_csv(self, output_path: Path):
        """One row per organ plus one for all organs."""
        summaries = []
        
        for organ in self.organs:
            agg = self.aggregate_metrics(organ)
            if agg is not None:
                summaries.append(agg)
        
        overall = self.aggregate_metrics(organ_name=None)
        if overall is not None:
            summaries.append(overall)
        
        df = pd.DataFrame(summaries)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Summary metrics saved to: {output_path}")
    
    def export_failure_analysis_csv(self, output_path: Path, top_n: int = 20):
        """The top_n slices with the highest HD95 for each organ."""
        failure_cases = []
        
        for organ in self.organs:
            organ_metrics = [
                m for m in self.per_slice_metrics
                if m["organ"] == organ and m["valid_boundary"]
            ]
            
            # Sort by HD95 (descending)
            organ_metrics_sorted = sorted(
                organ_metrics,
                key=lambda x: x["hd95_mm"] if x["hd95_mm"] is not None else -1,
                reverse=True
            )
            
            # Take top N
            worst_cases = organ_metrics_sorted[:top_n]
            
            for case in worst_cases:
                failure_cases.append({
                    "organ": case["organ"],
                    "image_id": case["image_id"],
                    "slice_idx": case["slice_idx"],
                    "hd95_mm": case["hd95_mm"],
                    "msd_mm": case["msd_mm"],
                    "dice": case["dice"],
                    "iou": case["iou"]
                })
        
        df = pd.DataFrame(failure_cases)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Failure analysis saved to: {output_path}")
    
    def reset(self):
        self.per_slice_metrics = []
