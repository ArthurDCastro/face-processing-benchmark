"""Reference geometry for the existing crop aligner."""

from time import perf_counter

import numpy as np

from .e2 import PROCESSING_ERRORS
from .segmentation_metrics import evaluate_alpha_segmentation

CONDITIONS = ("C0", "C2")


def area(bounds):
    return (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) if bounds else 0


def region(array, bounds):
    left, top, right, bottom = bounds
    return array[top:bottom, left:right]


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
            shape["source_bounds"] = list(result.crop_bounds_xyxy)
            shape["valid_bounds"] = [0, 0, *shape["output_size"]]
            shapes[condition] = shape
            aligned[condition] = result.image
        except PROCESSING_ERRORS as exc:
            shapes[condition] = {
                "status": "error", "stage": "alignment", "error": str(exc),
                "alignment_ms": (perf_counter() - started) * 1000,
            }
    common = shapes["C2"].get("source_bounds")
    return {
        "detection": detection, "conditions": shapes, "common_bounds": common,
        "source_size": [width, height],
    }, aligned


def transform_reference(reference, condition, shape):
    return reference if condition == "C0" else region(reference, shape["source_bounds"])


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
        same_domain = condition == "C2" or area(common) == original.size
        if same_domain:
            controlled = full
        else:
            def score_common():
                return score(region(mask, common), region(original, common))

            controlled = (score_common() if timings is None else timings.call("common_metrics_ms", score_common))
        scores.update({f"{key}_common": value for key, value in controlled.items()})
    return scores
