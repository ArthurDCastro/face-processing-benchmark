"""Closed-form alpha matting with a caller-supplied trimap."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from face_processing_benchmark.core.types import PersonSegmentationResult


@dataclass(frozen=True)
class ClosedFormMattingConfig:
    epsilon: float
    radius: int
    maxiter: int
    rtol: float
    atol: float
    max_side_px: int | None

    def __post_init__(self) -> None:
        for name in ("epsilon", "rtol", "atol"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        for name in ("radius", "maxiter"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_side_px is not None and (
            type(self.max_side_px) is not int
            or not 2 * self.radius + 1 <= self.max_side_px < 2**31
        ):
            raise ValueError("max_side_px must be null or fit the Laplacian window")

    @classmethod
    def from_yaml(cls, path: Path) -> "ClosedFormMattingConfig":
        try:
            registry = yaml.safe_load(path.read_text(encoding="utf-8"))
            if registry["schema_version"] != 2 or registry["kind"] != "methods":
                raise ValueError("Expected a version 2 methods registry")
            params = registry["methods"]["closed_form_matting"]["parameters"]
            resolution = params["resolution_policy"]
            if resolution["mask_restoration"] != "bilinear":
                raise ValueError("Closed-Form Matting requires bilinear alpha restoration")
            return cls(**params["solver"], max_side_px=resolution["max_side_px"])
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid Closed-Form Matting configuration: {exc}") from exc


def processing_size(
    width: int, height: int, limit: int | None
) -> tuple[int, int]:
    if limit is None or max(width, height) <= limit:
        return width, height
    scale = limit / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def processing_rgb(
    image: NDArray[np.uint8], size_wh: tuple[int, int]
) -> NDArray[np.float64]:
    if size_wh != image.shape[:2][::-1]:
        image = cv2.resize(image, size_wh, interpolation=cv2.INTER_AREA)
    return image.astype(np.float64) / 255.0


@dataclass(frozen=True)
class ClosedFormMattingResult(PersonSegmentationResult):
    """The trimap values 0, 0.5 and 1 are kept at processing resolution."""

    mask: NDArray[np.float32] | None
    trimap: NDArray[np.float64] | None = None
    internal_size_wh: tuple[int, int] | None = None


class ClosedFormMattingSegmenter:
    def __init__(self, config: ClosedFormMattingConfig) -> None:
        from pymatting import estimate_alpha_cf

        self.config = config
        self._estimate_alpha = estimate_alpha_cf

    def refine(
        self, image: NDArray[np.uint8], trimap: NDArray[np.floating]
    ) -> ClosedFormMattingResult:
        """Refine RGB using an aligned trimap with values 0, 0.5 and 1."""
        started = stage_started = perf_counter()
        stage = "preprocess"
        timings: dict[str, float] = {}
        prepared_trimap = None
        internal_size = None
        alpha = None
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
            original_size = (width, height)
            internal_size = processing_size(width, height, self.config.max_side_px)
            if min(internal_size) < 2 * self.config.radius + 1:
                raise ValueError("Image is smaller than the configured Laplacian window")
            rgb = processing_rgb(image, internal_size)
            stage_finished = perf_counter()
            timings["preprocess_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "initialization", stage_finished
            if not isinstance(trimap, np.ndarray) or trimap.shape != (height, width):
                raise ValueError("Expected a trimap aligned with the original image")
            if set(np.unique(trimap)) != {0, 0.5, 1}:
                raise ValueError("Trimap must contain exactly the labels 0, 0.5 and 1")
            prepared_trimap = trimap.astype(np.float64)
            if internal_size != original_size:
                prepared_trimap = cv2.resize(
                    prepared_trimap, internal_size, interpolation=cv2.INTER_NEAREST
                )
                if set(np.unique(prepared_trimap)) != {0, 0.5, 1}:
                    raise ValueError("Resized trimap lost a required label")
            stage_finished = perf_counter()
            timings["initialization_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "inference", stage_finished
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                solution = self._estimate_alpha(
                    rgb,
                    prepared_trimap,
                    laplacian_kwargs={
                        "epsilon": self.config.epsilon,
                        "radius": self.config.radius,
                    },
                    cg_kwargs={
                        "rtol": self.config.rtol,
                        "atol": self.config.atol,
                        "maxiter": self.config.maxiter,
                    },
                )
            if (
                not isinstance(solution, np.ndarray)
                or solution.shape != prepared_trimap.shape
                or not np.all((solution >= 0) & (solution <= 1))
            ):
                raise ValueError("PyMatting returned an invalid alpha solution")
            stage_finished = perf_counter()
            timings["inference_ms"] = (stage_finished - stage_started) * 1000

            stage, stage_started = "postprocess", stage_finished
            alpha = solution.astype(np.float32)
            if internal_size != original_size:
                alpha = cv2.resize(alpha, original_size, interpolation=cv2.INTER_LINEAR)
                np.clip(alpha, 0, 1, out=alpha)
        except (
            ValueError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
            MemoryError,
            cv2.error,
        ) as exc:
            failure = str(exc).strip() or type(exc).__name__
            alpha = None
        finished = perf_counter()
        timings[f"{stage}_ms"] = (finished - stage_started) * 1000
        return ClosedFormMattingResult(
            mask=alpha,
            status="ok" if failure is None else "error",
            total_ms=(finished - started) * 1000,
            failure_stage=stage if failure is not None else None,
            error_reason=failure,
            trimap=prepared_trimap,
            internal_size_wh=internal_size,
            **timings,
        )
