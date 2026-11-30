"""Interfaces for benchmark methods."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .types import (
    FaceBox,
    FaceDetectionResult,
    ImageAlignmentResult,
    PersonSegmentationResult,
)


class FaceDetector(Protocol):
    def detect(self, image: NDArray[np.uint8]) -> FaceDetectionResult:
        """Detect faces in an RGB image and return boxes in its original pixel space."""
        ...


class ImageAligner(Protocol):
    def align(
        self, image: NDArray[np.uint8], face_box: FaceBox
    ) -> ImageAlignmentResult:
        """Align an RGB image using a face box in its original pixel space."""
        ...


class PersonSegmenter(Protocol):
    def segment(self, image: NDArray[np.uint8]) -> PersonSegmentationResult:
        """Segment a person from an RGB image in its original pixel space."""
        ...
