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
    if prediction.ndim != 2 or prediction.shape != reference_alpha.shape:
        raise ValueError("Expected two masks with the same 2D shape")
    if not prediction.size or not np.all((prediction >= 0) & (prediction <= 1)):
        raise ValueError("Expected a nonempty finite alpha prediction in [0, 1]")
    if not (0 < threshold <= 1):
        raise ValueError("Expected a binary threshold in (0, 1]")
    if not np.all((reference_alpha >= 0) & (reference_alpha <= 1)):
        raise ValueError("Expected a finite alpha reference in [0, 1]")

    predicted_fg = prediction >= threshold
    reference_fg = reference_alpha >= threshold
    intersection = np.count_nonzero(predicted_fg & reference_fg)
    area_sum = np.count_nonzero(predicted_fg) + np.count_nonzero(reference_fg)
    union = area_sum - intersection
    error = np.abs(prediction - reference_alpha)
    sad = float(error.sum(dtype=np.float64))
    metrics = {
        "iou": intersection / union if union else 1.0,
        "dice": 2 * intersection / area_sum if area_sum else 1.0,
        "sad": sad,
        "mse": float(np.square(error).mean(dtype=np.float64)),
        "mae": sad / prediction.size,
    }
    if boundary_tolerance_px is not None:
        metrics["boundary_f1"] = boundary_f1(
            predicted_fg, reference_fg, tolerance_px=boundary_tolerance_px
        )
    return metrics


def boundary_f1(
    prediction: NDArray[np.bool_], reference: NDArray[np.bool_], *, tolerance_px: float
) -> float | None:
    """Match inner 8-connected boundaries by nearest Euclidean distance."""
    import cv2

    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")
    kernel = np.ones((3, 3), dtype=np.uint8)

    def boundary(mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
        binary = mask.astype(np.uint8)
        return binary - cv2.erode(
            binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )

    predicted_edge = boundary(prediction)
    reference_edge = boundary(reference)
    if not predicted_edge.any() or not reference_edge.any():
        return 0.0 if predicted_edge.any() or reference_edge.any() else None

    def match_rate(source: NDArray[np.uint8], target: NDArray[np.uint8]) -> float:
        distance = cv2.distanceTransform(1 - target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return float(np.mean(distance[source != 0] <= tolerance_px))

    precision = match_rate(predicted_edge, reference_edge)
    recall = match_rate(reference_edge, predicted_edge)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
