"""Pixel-level checks and detection boxes in original image coordinates."""
import numpy as np
from scipy.ndimage import find_objects, label

from .types import Rejected


def validate_edit(source, generated, projection, old_gt, *, min_pixels=8, min_iou=0.8,
                  min_delta=2, exclude_old=True):
    if not (min_pixels >= 1 and 0 < min_iou <= 1 and 1 <= min_delta <= 255):
        raise ValueError("Invalid edit quality thresholds")
    if generated.shape != source.shape or generated.dtype != np.uint8:
        raise Rejected("Generated raster has wrong shape or dtype")
    intended = projection.mask
    if intended.shape != source.shape[:2] or old_gt.shape != intended.shape:
        raise Rejected("Mask raster shape mismatch")
    difference = np.max(np.abs(generated.astype(np.int16) - source.astype(np.int16)), axis=2)
    if (difference[~intended] > 0).any():
        raise Rejected("Appearance changed outside projected defect")
    observed = difference >= min_delta
    if projection.visibility != "visible":
        if intended.any() or observed.any():
            raise Rejected("Hidden view carries a defect")
        return observed, {"changed_pixels": 0, "iou": None}
    union = np.count_nonzero(intended | observed)
    iou = np.count_nonzero(intended & observed) / union if union else 0
    if np.count_nonzero(observed) < min_pixels or iou < min_iou:
        raise Rejected("Generated defect support diverges from projection")
    if exclude_old and (observed & old_gt).any():
        raise Rejected("New defect overlaps original GT")
    return observed, {"changed_pixels": int(observed.sum()), "iou": iou}


def annotations(mask, class_id):
    components, _ = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    return [
        {"class_id": class_id, "bbox": [cols.start, rows.start, cols.stop, rows.stop]}
        for rows, cols in find_objects(components)
    ]
