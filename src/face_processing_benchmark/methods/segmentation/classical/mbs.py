"""Minimum Barrier Saliency baseline using dlib's distance transform."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import dlib
import numpy as np
import yaml
from numpy.typing import NDArray

from face_processing_benchmark.core.types import PersonSegmentationResult


@dataclass(frozen=True)
class MBSConfig:
    iterations: int
    do_left_right_scans: bool
    max_side_px: int | None
    saliency_threshold: float
    min_component_area_ratio: float

    def __post_init__(self) -> None:
        if type(self.iterations) is not int or not 0 < self.iterations < 2**31:
            raise ValueError("iterations must be a positive 32-bit integer")
        if type(self.do_left_right_scans) is not bool:
            raise ValueError("do_left_right_scans must be a boolean")
        if self.max_side_px is not None and (
            type(self.max_side_px) is not int or not 3 <= self.max_side_px < 2**31
        ):
            raise ValueError("max_side_px must be null or an integer of at least 3")
        for name, include_zero in (
            ("saliency_threshold", False),
            ("min_component_area_ratio", True),
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not 0 <= value <= 1
                or (value == 0 and not include_zero)
            ):
                raise ValueError(f"Invalid {name}: expected a fraction in [0, 1]")

    @classmethod
    def from_yaml(cls, path: Path) -> "MBSConfig":
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            if config["schema_version"] != 2 or config["kind"] != "methods":
                raise ValueError("Expected a version 2 methods registry")
            params = config["methods"]["mbs"]["parameters"]
            if params["normalization"] != "min_max":
                raise ValueError("MBS requires min_max normalization")
            return cls(
                iterations=params["iterations"],
                do_left_right_scans=params["do_left_right_scans"],
                max_side_px=params["resolution_policy"]["max_side_px"],
                **params["postprocessing"],
            )
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid MBS configuration: {exc}") from exc


@dataclass(frozen=True)
class MBSResult(PersonSegmentationResult):
    """The binary mask and float32 saliency map share original RGB coordinates."""

    mask: NDArray[np.uint8] | None
    saliency: NDArray[np.float32] | None = None
    internal_size_wh: tuple[int, int] | None = None


class MBSSegmenter:
    def __init__(self, config: MBSConfig) -> None:
        self.config = config

    def segment(self, image: NDArray[np.uint8]) -> MBSResult:
        started = stage_started = perf_counter()
        stage = "preprocess"
        timings: dict[str, float] = {}
        size = None
        mask = saliency = None
        failure = None
        try:
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
                or not image.size
            ):
                raise ValueError("Expected a nonempty uint8 RGB image")
            height, width = image.shape[:2]
            original_size = size = (width, height)
            limit = self.config.max_side_px
            if limit is not None and max(original_size) > limit:
                scale = limit / max(original_size)
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
            # dlib seeds the entire outer pixel border, so both axes need an interior.
            if min(size) < 3:
                raise ValueError("MBS requires at least 3 pixels per processing axis")
            if size != original_size:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            image = np.ascontiguousarray(image)
            tick = perf_counter()
            timings["preprocess_ms"] = (tick - stage_started) * 1000

            stage, stage_started = "inference", tick
            barrier = dlib.min_barrier_distance(
                image,
                iterations=self.config.iterations,
                do_left_right_scans=self.config.do_left_right_scans,
            )
            if barrier.shape != image.shape[:2] or barrier.dtype != np.uint8:
                raise ValueError("Expected a single-channel uint8 barrier map from dlib")
            tick = perf_counter()
            timings["inference_ms"] = (tick - stage_started) * 1000

            stage, stage_started = "postprocess", tick
            low, high = int(barrier.min()), int(barrier.max())
            saliency = barrier.astype(np.float32) - low
            if high > low:
                saliency /= high - low
            mask = (saliency >= self.config.saliency_threshold).astype(np.uint8)
            ratio = self.config.min_component_area_ratio
            if ratio > 0 and mask.any():
                _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                areas = stats[1:, cv2.CC_STAT_AREA]
                keep = np.r_[False, areas >= ratio * areas.max()]
                mask = keep[labels].astype(np.uint8)
            if size != original_size:
                saliency = cv2.resize(saliency, original_size, interpolation=cv2.INTER_LINEAR)
                np.clip(saliency, 0, 1, out=saliency)
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
        except (ValueError, RuntimeError, TypeError, MemoryError, cv2.error) as exc:
            failure = str(exc).strip() or type(exc).__name__
            mask = saliency = None
        finished = perf_counter()
        timings[f"{stage}_ms"] = (finished - stage_started) * 1000
        return MBSResult(
            mask=mask,
            status="ok" if failure is None else "error",
            total_ms=(finished - started) * 1000,
            failure_stage=stage if failure is not None else None,
            error_reason=failure,
            saliency=saliency,
            internal_size_wh=size,
            **timings,
        )
