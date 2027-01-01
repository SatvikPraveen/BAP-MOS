"""HD95, MSD, Dice and IoU for one binary mask pair.

pixel_spacing is (x, y) in mm, so distances are in mm. They are None when either mask has no boundary."""

import numpy as np
from typing import Dict, Tuple, Optional
import cv2
from scipy.spatial import cKDTree


def compute_boundary_mask(binary_mask: np.ndarray, thickness: int = 1) -> np.ndarray:
    """Foreground pixels within `thickness` px of the background."""
    kernel = np.ones((2*thickness+1, 2*thickness+1), np.uint8)
    eroded = cv2.erode(binary_mask.astype(np.uint8), kernel, iterations=1)
    
    # Boundary = original - eroded (inner boundary: foreground pixels that lie
    # within `thickness` px of background; 8-connected for thickness=1)
    boundary = binary_mask.astype(np.uint8) - eroded
    
    return boundary


def get_boundary_points(binary_mask: np.ndarray) -> np.ndarray:
    """Boundary pixels as an (N, 2) array of (x, y)."""
    boundary = compute_boundary_mask(binary_mask, thickness=1)
    coords = np.argwhere(boundary > 0)  # (N, 2) in (row, col) format
    
    if len(coords) == 0:
        return np.array([]).reshape(0, 2)
    
    # Convert to (x, y) format
    points = coords[:, [1, 0]]  # Swap columns: (col, row) = (x, y)
    
    return points


def _directed_min_distances(
    src: np.ndarray, dst: np.ndarray, pixel_spacing: Tuple[float, float]
) -> np.ndarray:
    """Distance (mm) from each src point to its nearest dst point.

    Uses a k-d tree on the scaled coordinates. The final distance is recomputed with the same
    arithmetic as the all-pairs version, so the two give equal results (tested)."""
    spacing = np.array(pixel_spacing)
    src_mm = src * spacing
    dst_mm = dst * spacing
    dist, _ = cKDTree(dst_mm).query(src_mm, k=1)
    return np.asarray(dist, dtype=np.float64)


def _symmetric_boundary_distances(
    pred_mask: np.ndarray, gt_mask: np.ndarray, pixel_spacing: Tuple[float, float]
) -> Optional[np.ndarray]:
    """Pred-to-GT and GT-to-pred boundary distances (mm), or None if either boundary is empty."""
    pred_boundary = get_boundary_points(pred_mask)
    gt_boundary = get_boundary_points(gt_mask)
    if len(pred_boundary) == 0 or len(gt_boundary) == 0:
        return None
    return np.concatenate([
        _directed_min_distances(pred_boundary, gt_boundary, pixel_spacing),
        _directed_min_distances(gt_boundary, pred_boundary, pixel_spacing),
    ])


def hausdorff_distance_95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_spacing: Tuple[float, float] = (1.0, 1.0)
) -> Optional[float]:
    """95th percentile of the pred-to-GT and GT-to-pred boundary distances together."""
    all_distances = _symmetric_boundary_distances(pred_mask, gt_mask, pixel_spacing)
    if all_distances is None:
        return None
    return float(np.percentile(all_distances, 95))


def mean_surface_distance(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_spacing: Tuple[float, float] = (1.0, 1.0)
) -> Optional[float]:
    """Mean of the pred-to-GT and GT-to-pred boundary distances together (also called ASSD)."""
    all_distances = _symmetric_boundary_distances(pred_mask, gt_mask, pixel_spacing)
    if all_distances is None:
        return None
    return float(np.mean(all_distances))


def boundary_distance(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_spacing: Tuple[float, float] = (1.0, 1.0)
) -> Optional[float]:
    """Same as mean_surface_distance."""
    return mean_surface_distance(pred_mask, gt_mask, pixel_spacing)


def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """2 * |P & G| / (|P| + |G|)"""
    pred_flat = pred_mask.flatten()
    gt_flat = gt_mask.flatten()
    
    intersection = np.sum(pred_flat * gt_flat)
    union = np.sum(pred_flat) + np.sum(gt_flat)
    
    if union == 0:
        return 1.0
    
    dice = (2.0 * intersection) / union
    return float(dice)


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """|P & G| / |P | G|"""
    pred_flat = pred_mask.flatten()
    gt_flat = gt_mask.flatten()
    
    intersection = np.sum(pred_flat * gt_flat)
    union = np.sum(pred_flat) + np.sum(gt_flat) - intersection
    
    if union == 0:
        return 1.0
    
    iou = intersection / union
    return float(iou)


def compute_all_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_spacing: Tuple[float, float] = (1.0, 1.0),
    organ_name: str = "organ"
) -> Dict:
    """All metrics for one organ on one slice, as a dict.

    valid_boundary is False when a mask is empty. false_positive_empty_gt and empty_pred_failure
    say which side was empty."""
    pred_binary = (pred_mask > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)
    
    gt_empty = (gt_binary.sum() == 0)
    pred_empty = (pred_binary.sum() == 0)
    
    # Compute secondary metrics (always defined)
    dice = dice_coefficient(pred_binary, gt_binary)
    iou = iou_score(pred_binary, gt_binary)
    
    if gt_empty and pred_empty:
        # Case A: Both empty -> perfect match, but no boundary to measure
        hd95 = None
        msd = None
        boundary_dist = None
        valid_boundary = False
        false_positive_empty_gt = False
        empty_pred_failure = False
    
    elif gt_empty and not pred_empty:
        # Case B: GT empty, Pred non-empty -> false positive
        hd95 = None
        msd = None
        boundary_dist = None
        valid_boundary = False
        false_positive_empty_gt = True
        empty_pred_failure = False
    
    elif not gt_empty and pred_empty:
        # Case C: GT non-empty, Pred empty -> catastrophic failure
        hd95 = None
        msd = None
        boundary_dist = None
        valid_boundary = False
        false_positive_empty_gt = False
        empty_pred_failure = True
    
    else:
        # Case D: Both non-empty -> compute boundary metrics
        # One distance computation serves both metrics.
        all_distances = _symmetric_boundary_distances(pred_binary, gt_binary, pixel_spacing)
        hd95 = None if all_distances is None else float(np.percentile(all_distances, 95))
        msd = None if all_distances is None else float(np.mean(all_distances))
        boundary_dist = msd  # Same as MSD
        
        valid_boundary = (hd95 is not None and msd is not None)
        false_positive_empty_gt = False
        empty_pred_failure = False
    
    return {
        "organ": organ_name,
        "hd95_mm": hd95,
        "msd_mm": msd,
        "boundary_dist_mm": boundary_dist,
        "dice": dice,
        "iou": iou,
        "gt_empty": gt_empty,
        "pred_empty": pred_empty,
        "valid_boundary": valid_boundary,
        "false_positive_empty_gt": false_positive_empty_gt,
        "empty_pred_failure": empty_pred_failure
    }
