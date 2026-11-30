"""Optional alpha refinement of an existing binary segmentation."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.methods.segmentation.classical.closed_form_matting import (
    ClosedFormMattingConfig,
    ClosedFormMattingResult,
    ClosedFormMattingSegmenter,
)

KERNEL_SHAPES = {"ellipse": cv2.MORPH_ELLIPSE, "rectangle": cv2.MORPH_RECT}


@dataclass(frozen=True)
class TrimapConfig:
    strategy: Literal["ellipse", "rectangle"]
    erosion_kernel_size: int
    dilation_kernel_size: int
    unknown_band_radius_px: int

    def __post_init__(self) -> None:
        if self.strategy not in KERNEL_SHAPES:
            raise ValueError("Expected an ellipse or rectangle trimap strategy")
        for size in (self.erosion_kernel_size, self.dilation_kernel_size):
            if type(size) is not int or size < 1 or size % 2 == 0:
                raise ValueError("Kernel sizes must be positive odd integers")
        if type(self.unknown_band_radius_px) is not int or self.unknown_band_radius_px < 0:
            raise ValueError("unknown_band_radius_px must be a nonnegative integer")


@dataclass(frozen=True)
class RefinementConfig:
    enabled: bool
    trimap: TrimapConfig

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")

    @classmethod
    def from_yaml(cls, path: Path) -> "RefinementConfig":
        try:
            experiment = yaml.safe_load(path.read_text(encoding="utf-8"))
            if (
                experiment["schema_version"] != 2
                or experiment["kind"] != "experiment"
                or experiment["experiment_id"] != "e2_background_removal"
            ):
                raise ValueError("Expected a version 2 E2 experiment configuration")
            params = experiment["classical_refinement"]
            return cls(enabled=params["enabled"], trimap=TrimapConfig(**params["trimap"]))
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid refinement configuration: {exc}") from exc


def mask_to_trimap(
    mask: NDArray[np.uint8], config: TrimapConfig
) -> NDArray[np.float32]:
    """Convert a binary mask to aligned 0/0.5/1 labels at source resolution."""
    if mask.ndim != 2 or not mask.size or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected a nonempty 2D mask with binary values 0 and 1")
    binary = mask.astype(np.uint8, copy=False)
    shape = KERNEL_SHAPES[config.strategy]
    erosion_size = config.erosion_kernel_size + 2 * config.unknown_band_radius_px
    dilation_size = config.dilation_kernel_size + 2 * config.unknown_band_radius_px
    # Repeat edge pixels so the image frame does not imply foreground or background.
    inside = cv2.erode(
        binary, cv2.getStructuringElement(shape, (erosion_size, erosion_size)),
        borderType=cv2.BORDER_REPLICATE,
    )
    outside = cv2.dilate(
        binary, cv2.getStructuringElement(shape, (dilation_size, dilation_size)),
        borderType=cv2.BORDER_REPLICATE,
    )
    return (inside + outside).astype(np.float32) * 0.5


@dataclass(frozen=True)
class RefinementResult:
    initial: PersonSegmentationResult
    status: Literal["disabled", "skipped_uniform", "ok", "error"]
    trimap: NDArray[np.float32] | None = None
    alpha: NDArray[np.float32] | None = None
    matting: ClosedFormMattingResult | None = None
    failure_stage: str | None = None
    error_reason: str | None = None

    @property
    def mask(self) -> NDArray[np.uint8] | NDArray[np.float32] | None:
        return self.initial.mask if self.status == "disabled" else self.alpha


def unmeasured_stage(_stage: str) -> AbstractContextManager:
    return nullcontext()


class ClassicalMattingRefiner:
    """Refine a GrabCut or MBS result without repeating segmentation."""

    def __init__(
        self, config: RefinementConfig, matting_config: ClosedFormMattingConfig
    ) -> None:
        self.config = config
        self.matting_config = matting_config

    @cached_property
    def segmenter(self) -> ClosedFormMattingSegmenter:
        return ClosedFormMattingSegmenter(self.matting_config)

    def refine(
        self,
        image: NDArray[np.uint8],
        initial: PersonSegmentationResult,
        *,
        measure: Callable[[str], AbstractContextManager] = unmeasured_stage,
    ) -> RefinementResult:
        if initial.status != "ok" or initial.mask is None:
            return RefinementResult(
                initial, "error", failure_stage="base", error_reason=initial.error_reason
            )
        if not self.config.enabled:
            return RefinementResult(initial, "disabled")

        trimap = None
        stage = "trimap"
        try:
            with measure(stage):
                if initial.mask.shape != image.shape[:2]:
                    raise ValueError("Initial mask must have the same dimensions as the image")
                trimap = mask_to_trimap(initial.mask, self.config.trimap)
                labels = set(np.unique(trimap))
                if labels not in ({0}, {1}, {0, 0.5, 1}):
                    raise ValueError("Trimap requires foreground, background and unknown pixels")

            stage = "refinement"
            with measure(stage):
                if labels in ({0}, {1}):
                    return RefinementResult(
                        initial, "skipped_uniform", trimap=trimap, alpha=trimap.copy(),
                    )
                matting = self.segmenter.refine(image, trimap)
                if matting.mask is None or matting.status != "ok":
                    return RefinementResult(
                        initial, "error", trimap=trimap, matting=matting,
                        failure_stage=stage, error_reason=matting.error_reason,
                    )
                alpha = matting.mask.copy()
                # Bilinear restoration can mix alpha into known source pixels.
                alpha[trimap == 0] = 0
                alpha[trimap == 1] = 1
                return RefinementResult(initial, "ok", trimap, alpha, matting)
        except (ValueError, ImportError, RuntimeError, MemoryError, cv2.error) as exc:
            return RefinementResult(
                initial, "error", trimap=trimap, failure_stage=stage, error_reason=str(exc)
            )
