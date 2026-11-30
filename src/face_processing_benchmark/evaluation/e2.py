"""In-memory E2 processing for an RGB image and an aligned reference loader."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns

from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
from numpy.typing import NDArray

from face_processing_benchmark.core.interfaces import PersonSegmenter
from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.evaluation.segmentation_metrics import evaluate_alpha_segmentation

METRICS = ("iou", "dice", "boundary_f1", "sad", "mse", "mae")
PROCESSING_ERRORS = (OSError, ValueError, RuntimeError, ImportError, MemoryError, cv2.error)
SUCCESS = ("ok", "skipped_uniform")


@dataclass(frozen=True)
class Configuration:
    identifier: str
    method: str
    refined: bool
    semantics: str


def update_result(record: dict, result: PersonSegmentationResult) -> None:
    size = getattr(result, "internal_size_wh", None)
    if size is not None:
        record["internal_width"], record["internal_height"] = size
    for name in ("preprocess_ms", "initialization_ms", "inference_ms", "postprocess_ms"):
        record[name] = getattr(result, name)


def checked_alpha(
    mask: NDArray | None, shape: tuple[int, int], *, binary: bool
) -> NDArray:
    """Reuse normalized uint8 labels or the adapter's original float32 alpha."""
    dtype = np.uint8 if binary else np.float32
    if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype != dtype:
        raise ValueError(f"Expected an aligned {dtype.__name__} mask")
    return mask


def evaluate_image(
    image: NDArray[np.uint8],
    reference: Callable[[], NDArray[np.float32]] | None,
    *,
    segmenter: PersonSegmenter,
    configurations: tuple[Configuration, ...],
    refiner,
    refiner_error: str | None = None,
    threshold: float,
    boundary_tolerance_px: float | None,
    profile_rss: bool = False,
    before_refinement: Callable[[Configuration], None] | None = None,
    score=None,
    on_prediction=None,
) -> Iterator[dict]:
    """Evaluate one method group. Predictions never receive the reference."""
    shape = image.shape[:2]
    stages: dict[str, float] = {}
    rss_peaks = {}

    @contextmanager
    def measure(stage: str):
        with sample_rss(profile_rss) as samples:
            started = perf_counter_ns()
            try:
                yield
            finally:
                stages[stage] = (perf_counter_ns() - started) / 1e6
        if samples:
            rss_peaks[stage] = max(samples)

    base = {}
    initial = None
    try:
        device = getattr(segmenter, "device", None)
        if getattr(device, "type", None) == "cuda":
            segmenter.torch.cuda.reset_peak_memory_stats(device)
        with measure("base_ms"):
            initial = segmenter.segment(image)
        update_result(base, initial)
        if initial.status != "ok":
            base.update(
                status="error", failure_stage=initial.failure_stage or "segmentation",
                error_reason=initial.error_reason,
            )
    except PROCESSING_ERRORS as exc:
        base.update(status="error", failure_stage="segmentation", error_reason=str(exc))
    base.update(base_ms=stages.get("base_ms"), total_ms=stages.get("base_ms"))
    base.update(processing_memory(segmenter))
    if rss_peaks:
        base["sampled_peak_rss_mib"] = max(rss_peaks.values())

    predictions = []
    for config in configurations:
        record = {**base, "configuration_id": config.identifier, "output_semantics": config.semantics}
        mask = None
        trimap = None
        if "failure_stage" not in record:
            stage = "output"
            try:
                if config.refined:
                    if refiner_error is not None:
                        stage = "refiner_load"
                        raise RuntimeError(refiner_error)
                    stage = "refinement"
                    if before_refinement is not None:
                        before_refinement(config)
                    result = refiner.refine(image, initial, measure=measure)
                    record.update(
                        status=result.status, failure_stage=result.failure_stage,
                        error_reason=result.error_reason,
                    )
                    trimap = result.trimap
                    # Base stage details remain available in the paired baseline row.
                    for name in (
                        "internal_width", "internal_height", "preprocess_ms",
                        "initialization_ms", "inference_ms", "postprocess_ms",
                    ):
                        record.pop(name, None)
                    if result.matting is not None:
                        update_result(record, result.matting)
                    if result.status in SUCCESS:
                        stage = "output"
                        mask = checked_alpha(result.alpha, shape, binary=False)
                else:
                    mask = checked_alpha(
                        initial.mask, shape, binary=config.semantics == "binary_mask"
                    )
                    record["status"] = "ok"
            except PROCESSING_ERRORS as exc:
                record.update(status="error", failure_stage=stage, error_reason=str(exc))
        if config.refined:
            record.update(
                trimap_ms=stages.get("trimap"), refinement_ms=stages.get("refinement"),
                total_ms=sum(stages.values()) if stages else None,
            )
            record.update(processing_memory(segmenter))
            if rss_peaks:
                record["sampled_peak_rss_mib"] = max(rss_peaks.values())
        if trimap is not None and reference is not None:
            foreground = np.count_nonzero(trimap == 1)
            background = np.count_nonzero(trimap == 0)
            record.update(
                trimap_foreground_fraction=foreground / trimap.size,
                trimap_background_fraction=background / trimap.size,
                trimap_unknown_fraction=(trimap.size - foreground - background) / trimap.size,
            )
        predictions.append((record, mask))

    if reference is None:
        for record, mask in predictions:
            if mask is not None and on_prediction is not None:
                on_prediction(record, mask)
            yield record
        return

    yield from score_predictions(
        predictions, reference, shape, threshold, boundary_tolerance_px, score, on_prediction,
    )


def score_predictions(predictions, reference, shape, threshold, boundary_tolerance_px,
                      score=None, on_prediction=None):
    """Score already measured predictions without invoking the segmenter."""
    try:
        reference_alpha = None
        if any(mask is not None for _, mask in predictions):
            reference_alpha = checked_alpha(reference(), shape, binary=False)
        reference_error = None
    except PROCESSING_ERRORS as exc:
        reference_error = str(exc)
    for record, mask in predictions:
        if mask is not None:
            if reference_error is not None:
                record.update(status="error", failure_stage="reference", error_reason=reference_error)
            else:
                try:
                    if score is None:
                        record.update(evaluate_alpha_segmentation(
                            mask, reference_alpha, threshold=threshold,
                            boundary_tolerance_px=boundary_tolerance_px,
                        ))
                    else:
                        record.update(score(mask, reference_alpha))
                    if on_prediction is not None:
                        record.update(on_prediction(record, mask))
                except PROCESSING_ERRORS as exc:
                    record.update(status="error", failure_stage="evaluation", error_reason=str(exc))
        yield record


def processing_memory(segmenter: PersonSegmenter) -> dict:
    """Measure process high-water RSS and the current image's CUDA allocation peak."""
    import sys

    stats = {}
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["process_peak_rss_mib"] = rss / (1024**2 if sys.platform == "darwin" else 1024)
    device = getattr(segmenter, "device", None)
    if getattr(device, "type", None) == "cuda":
        stats["peak_vram_mib"] = segmenter.torch.cuda.max_memory_allocated(device) / 1024**2
    return stats


@contextmanager
def sample_rss(enabled: bool):
    """Sample Linux RSS outside the timing setup/teardown, at 2 ms intervals."""
    import os

    samples = []
    statm = Path("/proc/self/statm")
    if not enabled or not statm.is_file():
        yield samples
        return
    page_mib = os.sysconf("SC_PAGE_SIZE") / 1024**2
    stop = Event()

    def observe():
        try:
            samples.append(int(statm.read_text().split()[1]) * page_mib)
        except (OSError, ValueError, IndexError):
            pass

    def monitor():
        while not stop.wait(0.002):
            observe()

    observe()
    sampler = Thread(target=monitor, daemon=True)
    sampler.start()
    try:
        yield samples
    finally:
        stop.set()
        sampler.join()
        observe()
