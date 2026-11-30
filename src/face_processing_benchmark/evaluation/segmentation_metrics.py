"""Metrics for foreground predictions and normalized alpha references."""

import numpy as np
from numpy.typing import NDArray


def boundary_tolerance_px(width: int, height: int, *, diagonal_fraction: float = 0.002,
                          min_px: float = 2.0, max_px: float = 10.0) -> float:
    """Return the shared tolerance in original-image pixels."""
    from math import hypot, isfinite

    if width <= 0 or height <= 0:
        raise ValueError("Original image dimensions must be positive")
    if not all(isfinite(value) for value in (diagonal_fraction, min_px, max_px)) or not (
        diagonal_fraction > 0 and 0 <= min_px <= max_px
    ):
        raise ValueError("Invalid Boundary F1 tolerance policy")
    return min(max_px, max(min_px, diagonal_fraction * hypot(width, height)))


def boundary_identity(config: dict) -> dict:
    if "boundary_policy" in config:
        return {"boundary_policy": config["boundary_policy"]}
    return {"boundary_tolerance_px": config.get("boundary_tolerance_px")}


def evaluate_binary_segmentation(
    prediction: NDArray[np.uint8],
    reference_alpha: NDArray[np.float32],
    *,
    threshold: float,
    boundary_tolerance_px: float | None = None,
) -> dict[str, float | None]:
    """Use the binary 0/1 prediction as an alpha approximation."""
    if not np.all((prediction == 0) | (prediction == 1)):
        raise ValueError("Expected a nonempty 0/1 foreground prediction")
    return evaluate_alpha_segmentation(
        prediction, reference_alpha, threshold=threshold, boundary_tolerance_px=boundary_tolerance_px,
    )


def evaluate_alpha_segmentation(
    prediction: NDArray[np.float32] | NDArray[np.uint8],
    reference_alpha: NDArray[np.float32],
    *,
    threshold: float,
    boundary_tolerance_px: float | None = None,
) -> dict[str, float | None]:
    """Evaluate continuous alpha and threshold both masks for IoU and Dice.

    IoU and Dice equal one when both binarized masks are empty. Alpha
    errors include every pixel and SAD is reported as the unscaled sum.
    """
    return AlphaReference(reference_alpha, threshold, boundary_tolerance_px).score(prediction)


class AlphaReference:
    """Reuse one reference across predictions without retaining a distance field."""

    def __init__(self, alpha, threshold, tolerance_px, *, reuse_boundary=False):
        if not (0 < threshold <= 1):
            raise ValueError("Expected a binary threshold in (0, 1]")
        if not np.all((alpha >= 0) & (alpha <= 1)):
            raise ValueError("Expected a finite alpha reference in [0, 1]")
        self.alpha = alpha
        self.threshold = threshold
        self.foreground = alpha >= threshold
        self.foreground_count = np.count_nonzero(self.foreground)
        self.tolerance_px = tolerance_px
        self.reuse_boundary = reuse_boundary
        self.reference_edge = None
        self.reference_near = None

    def score(self, prediction):
        if prediction.ndim != 2 or prediction.shape != self.alpha.shape:
            raise ValueError("Expected two masks with the same 2D shape")
        if not prediction.size or not np.all((prediction >= 0) & (prediction <= 1)):
            raise ValueError("Expected a nonempty finite alpha prediction in [0, 1]")
        foreground = prediction >= self.threshold
        intersection = np.count_nonzero(foreground & self.foreground)
        area_sum = np.count_nonzero(foreground) + self.foreground_count
        union = area_sum - intersection
        error = np.subtract(prediction, self.alpha)
        np.abs(error, out=error)
        sad = float(error.sum(dtype=np.float64))
        np.square(error, out=error)
        mse = float(error.mean(dtype=np.float64))
        del error
        metrics = {
            "iou": intersection / union if union else 1.0,
            "dice": 2 * intersection / area_sum if area_sum else 1.0,
            "sad": sad, "mse": mse, "mae": sad / prediction.size,
        }
        if self.tolerance_px is not None:
            if self.reference_edge is None:
                self.reference_edge = _boundary(self.foreground)
            metrics["boundary_f1"] = _boundary_score(_boundary(foreground), self.reference_edge,
                                                      self.tolerance_px, self)
        return metrics


def _boundary(mask):
    import cv2

    binary = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return binary - cv2.erode(binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _edge_distance(edge):
    import cv2

    return cv2.distanceTransform(1 - edge, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _boundary_score(predicted_edge, reference_edge, tolerance_px, reference=None):
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")
    if not predicted_edge.any() or not reference_edge.any():
        return 0.0 if predicted_edge.any() or reference_edge.any() else None
    if reference is not None and reference.reuse_boundary:
        if reference.reference_near is None:
            reference.reference_near = _edge_distance(reference_edge) <= tolerance_px
        precision = float(np.mean(reference.reference_near[predicted_edge != 0]))
    else:
        precision = float(np.mean(_edge_distance(reference_edge)[predicted_edge != 0] <= tolerance_px))
    recall = float(np.mean(_edge_distance(predicted_edge)[reference_edge != 0] <= tolerance_px))
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def boundary_f1(
    prediction: NDArray[np.bool_], reference: NDArray[np.bool_], *, tolerance_px: float
) -> float | None:
    """Match inner 8-connected boundaries by nearest Euclidean distance."""
    return _boundary_score(_boundary(prediction), _boundary(reference), tolerance_px)
