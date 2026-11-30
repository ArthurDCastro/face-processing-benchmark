"""Reference geometry for the existing translation and crop aligners."""

from time import perf_counter

import cv2
import numpy as np

from .e2 import PROCESSING_ERRORS
from .segmentation_metrics import evaluate_alpha_segmentation

CONDITIONS = ("C0", "C1", "C2")


def rectangle(mask):
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    return [int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)] if xs.size else None


def intersect(first, second):
    if first is None or second is None:
        return None
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    return [left, top, right, bottom] if right > left and bottom > top else None


def area(bounds):
    return (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) if bounds else 0


def region(array, bounds):
    left, top, right, bottom = bounds
    return array[top:bottom, left:right]


def affine(array, matrix, size):
    return cv2.warpAffine(
        array, matrix, size, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def prepare_geometry(image, detect, aligners, *, timings=None):
    """Call the detector once and return serializable geometry and live aligned images."""
    height, width = image.shape[:2]
    source_bounds = [0, 0, width, height]
    shapes = {"C0": {
        "status": "ok", "matrix": [[1, 0, 0], [0, 1, 0]],
        "source_bounds": source_bounds, "valid_bounds": source_bounds,
        "output_size": [width, height], "alignment_ms": 0.0,
    }}
    aligned = {"C0": image}
    started = perf_counter()
    try:
        result = detect(image)
        box = result.largest_face if result.status == "ok" else None
        detection = {
            "status": result.status,
            "error": None if box is not None else (result.error_reason or "No face detected"),
            "box": list(map(float, box)) if box is not None else None,
        }
        if box is not None and not np.isfinite(box).all():
            detection.update(status="error", box=None, error="Detector returned a nonfinite box")
        if box is None and detection["status"] == "ok":
            detection["status"] = "no_face"
    except PROCESSING_ERRORS as exc:
        detection = {"status": "error", "error": str(exc), "box": None}
    detection["ms"] = (perf_counter() - started) * 1000
    if timings is not None:
        timings.values["detection_ms"] = detection["ms"]

    for condition, aligner in aligners.items():
        if detection["box"] is None:
            shapes[condition] = {
                "status": "error", "stage": "detection", "error": detection["error"],
            }
            continue
        started = perf_counter()
        try:
            box = tuple(detection["box"])
            result = (aligner.align(image, box) if timings is None else timings.call(
                f"{condition}_render_ms", aligner.align, image, box,
            ))
            elapsed = (perf_counter() - started) * 1000
            shape = {
                "status": "ok", "matrix": result.matrix.tolist(),
                "output_size": list(result.image.shape[:2][::-1]), "alignment_ms": elapsed,
            }
            if condition == "C2":
                shape["source_bounds"] = list(result.crop_bounds_xyxy)
                shape["valid_bounds"] = [0, 0, *shape["output_size"]]
            else:
                shape["valid_bounds"] = rectangle(result.valid_mask)
                if shape["valid_bounds"] is None:
                    raise ValueError("Padding retained no valid original pixels")
                shape["rectangular_coverage"] = bool(
                    np.count_nonzero(result.valid_mask) == area(shape["valid_bounds"])
                )
                inverse = cv2.invertAffineTransform(result.matrix)
                support = affine(result.valid_mask.astype(np.float32), inverse, (width, height))
                shape["source_bounds"] = rectangle(support == 1)
            shapes[condition] = shape
            aligned[condition] = result.image
        except PROCESSING_ERRORS as exc:
            shapes[condition] = {
                "status": "error", "stage": "alignment", "error": str(exc),
                "alignment_ms": (perf_counter() - started) * 1000,
            }
    common = source_bounds
    for condition in CONDITIONS[1:]:
        common = intersect(common, shapes[condition].get("source_bounds"))
    return {
        "detection": detection, "conditions": shapes, "common_bounds": common,
        "source_size": [width, height],
    }, aligned


def transform_reference(reference, condition, shape):
    if condition == "C0":
        return reference
    if condition == "C2":
        return region(reference, shape["source_bounds"])
    if shape["matrix"][0][2] == shape["matrix"][1][2] == 0:
        return reference
    alpha = affine(reference, np.asarray(shape["matrix"]), tuple(shape["output_size"]))
    left, top, right, bottom = shape["valid_bounds"]
    alpha[:top] = alpha[bottom:] = 0
    alpha[top:bottom, :left] = alpha[top:bottom, right:] = 0
    return alpha


def common_prediction(mask, condition, shape, bounds):
    if condition == "C0" or (
        condition == "C1" and shape["matrix"][0][2] == shape["matrix"][1][2] == 0
    ):
        return region(mask, bounds)
    left, top, right, bottom = bounds
    if condition == "C2":
        x, y = shape["source_bounds"][:2]
        return region(mask, (left - x, top - y, right - x, bottom - y))
    inverse = cv2.invertAffineTransform(np.asarray(shape["matrix"]))
    inverse[:, 2] -= (left, top)
    # Binary predictions are alpha approximations during subpixel reprojection.
    return affine(mask.astype(np.float32, copy=False), inverse, (right - left, bottom - top))


def score_mask(mask, transformed, original, condition, shape, common, *, threshold, tolerance,
               full=None, timings=None):
    def score(prediction, reference):
        return evaluate_alpha_segmentation(
            prediction, reference, threshold=threshold, boundary_tolerance_px=tolerance,
        )

    if full is None:
        full = (score(mask, transformed) if timings is None
                else timings.call("full_metrics_ms", score, mask, transformed))
    scores = {f"{key}_full": value for key, value in full.items()}
    if area(common):
        same_domain = (
            condition == "C0" and area(common) == original.size
            or condition == "C2" and tuple(common) == tuple(shape["source_bounds"])
            or condition == "C1" and area(common) == original.size
            and shape["matrix"][0][2] == shape["matrix"][1][2] == 0
        )
        if same_domain:
            controlled = full
        else:
            def score_common():
                return score(common_prediction(mask, condition, shape, common), region(original, common))

            controlled = (score_common() if timings is None else timings.call("common_metrics_ms", score_common))
        scores.update({f"{key}_common": value for key, value in controlled.items()})
    return scores
