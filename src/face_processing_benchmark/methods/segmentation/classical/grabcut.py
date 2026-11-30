"""Automatic GrabCut for RGB portraits."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from face_processing_benchmark.core.types import PersonSegmentationResult


@dataclass(frozen=True)
class GrabCutConfig:
    iterations: int
    max_side_px: int | None
    border_fraction: float
    foreground_inset_fraction_xy: tuple[float, float]
    rng_seed: int

    def __post_init__(self) -> None:
        if type(self.iterations) is not int or not 1 <= self.iterations < 2**31:
            raise ValueError("GrabCut iterations must be a positive 32-bit integer")
        if self.max_side_px is not None and (
            type(self.max_side_px) is not int or not 3 <= self.max_side_px < 2**31
        ):
            raise ValueError("max_side_px must be null or an integer in [3, 2**31)")
        if type(self.rng_seed) is not int or not 0 <= self.rng_seed < 2**31:
            raise ValueError("Expected a nonnegative 32-bit OpenCV RNG seed")
        if (
            type(self.border_fraction) not in (float, int)
            or not 0 < self.border_fraction < 0.5
        ):
            raise ValueError("border_fraction must lie in (0, 0.5)")
        if len(self.foreground_inset_fraction_xy) != 2 or any(
            type(value) not in (float, int) or not self.border_fraction < value < 0.5
            for value in self.foreground_inset_fraction_xy
        ):
            raise ValueError("Expected two foreground insets in (border_fraction, 0.5)")

    @classmethod
    def from_yaml(cls, path: Path, *, rng_seed: int) -> "GrabCutConfig":
        try:
            with path.open(encoding="utf-8") as stream:
                registry = yaml.safe_load(stream)
            if registry["schema_version"] != 2 or registry["kind"] != "methods":
                raise ValueError("Expected a version 2 methods registry")
            params = registry["methods"]["grabcut"]["parameters"]
            resolution = params["resolution_policy"]
            init = params["initialization"]
            if init["rule"] != "border_and_center_prior":
                raise ValueError("Unsupported GrabCut initialization rule")
            if resolution["mask_restoration"] != "nearest_neighbor":
                raise ValueError("GrabCut requires nearest_neighbor mask restoration")
            return cls(
                iterations=params["iterations"],
                max_side_px=resolution["max_side_px"],
                border_fraction=init["border_fraction"],
                foreground_inset_fraction_xy=tuple(
                    init["foreground_inset_fraction_xy"]
                ),
                rng_seed=rng_seed,
            )
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid GrabCut configuration: {exc}") from exc


@dataclass(frozen=True)
class GrabCutResult(PersonSegmentationResult):
    """The original OpenCV seed labels are kept at processing resolution."""

    initialization_mask: NDArray[np.uint8] | None = None
    internal_size_wh: tuple[int, int] | None = None


class GrabCutSegmenter:
    def __init__(self, config: GrabCutConfig) -> None:
        self.config = config

    def _initial_labels(self, width: int, height: int) -> NDArray[np.uint8]:
        """Use a definite background rim and a centered probable foreground."""
        border_x = max(1, int(width * self.config.border_fraction))
        border_y = max(1, int(height * self.config.border_fraction))
        inset_x, inset_y = self.config.foreground_inset_fraction_xy
        foreground_x = max(border_x, int(width * inset_x))
        foreground_y = max(border_y, int(height * inset_y))

        foreground_pixels = (width - 2 * foreground_x) * (height - 2 * foreground_y)
        if (
            width <= 2 * foreground_x
            or height <= 2 * foreground_y
            or foreground_pixels < 5
            or width * height - foreground_pixels < 5
        ):
            raise ValueError("Image or seed regions are too small for GrabCut")

        labels = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
        inner = np.s_[border_y : height - border_y, border_x : width - border_x]
        labels[inner] = cv2.GC_PR_BGD
        labels[
            foreground_y : height - foreground_y,
            foreground_x : width - foreground_x,
        ] = cv2.GC_PR_FGD
        return labels

    def segment(self, image: NDArray[np.uint8]) -> GrabCutResult:
        started = stage_started = perf_counter()
        stage = "preprocess"
        timings: dict[str, float] = {}
        initialization = None
        internal_size = None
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
            original_size = (width, height)
            internal_size = original_size
            limit = self.config.max_side_px
            if limit is not None and max(original_size) > limit:
                scale = limit / max(original_size)
                internal_size = (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                )
                image = cv2.resize(image, internal_size, interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            stage_finished = perf_counter()
            timings["preprocess_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "initialization", stage_finished
            initialization = self._initial_labels(*internal_size)
            labels = initialization.copy()
            background_model = np.zeros((1, 65), dtype=np.float64)
            foreground_model = np.zeros_like(background_model)
            stage_finished = perf_counter()
            timings["initialization_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "inference", stage_finished
            cv2.setRNGSeed(self.config.rng_seed)
            cv2.grabCut(
                bgr, labels, None, background_model, foreground_model,
                self.config.iterations, cv2.GC_INIT_WITH_MASK,
            )
            stage_finished = perf_counter()
            timings["inference_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "postprocess", stage_finished
            mask = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
            if internal_size != original_size:
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
            finished = perf_counter()
            timings["postprocess_ms"] = (finished - stage_started) * 1000
        except (ValueError, cv2.error) as exc:
            finished = perf_counter()
            timings[f"{stage}_ms"] = (finished - stage_started) * 1000
            return GrabCutResult(
                mask=None,
                status="error",
                total_ms=(finished - started) * 1000,
                error_reason=str(exc),
                failure_stage=stage,
                initialization_mask=initialization,
                internal_size_wh=internal_size,
                **timings,
            )

        return GrabCutResult(
            mask=mask,
            status="ok",
            total_ms=(finished - started) * 1000,
            initialization_mask=initialization,
            internal_size_wh=internal_size,
            **timings,
        )
