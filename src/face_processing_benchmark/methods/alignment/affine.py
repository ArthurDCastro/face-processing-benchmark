"""Shared forward affine rendering in RGB pixel coordinates."""

import cv2
import numpy as np
from numpy.typing import NDArray


def warp_rgb(
    image: NDArray[np.uint8],
    matrix: NDArray[np.float64],
    size_wh: tuple[int, int],
) -> NDArray[np.uint8]:
    """Render with bilinear interpolation and a constant black border."""
    return cv2.warpAffine(
        image, matrix, size_wh, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
