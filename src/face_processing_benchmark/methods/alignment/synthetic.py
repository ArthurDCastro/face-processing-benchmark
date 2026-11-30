"""Generate and replay E1 affine inputs independently of face detectors."""

import hashlib
import json
import random
from dataclasses import dataclass
from math import ceil, floor, isfinite

import cv2
import numpy as np
from numpy.typing import NDArray

from .affine import warp_rgb

MATRIX_FIELDS = ("m00", "m01", "m02", "m10", "m11", "m12")
Point = tuple[float, float]
Size = tuple[int, int]


@dataclass(frozen=True)
class SyntheticConfig:
    canvas_wh: Size
    target_fraction_xy: Point
    angles: tuple[float, ...]
    scales: tuple[float, ...]
    seed: int

    def __post_init__(self) -> None:
        if len(self.canvas_wh) != 2 or any(
            type(side) is not int or side <= 0 for side in self.canvas_wh
        ):
            raise ValueError("Expected two positive canvas dimensions")
        if len(self.target_fraction_xy) != 2 or not all(
            0 < value < 1 for value in self.target_fraction_xy
        ):
            raise ValueError("Expected two target fractions strictly between 0 and 1")
        if not self.angles or not all(isfinite(value) for value in self.angles):
            raise ValueError("Expected finite rotation levels")
        if not self.scales or not all(isfinite(value) and value > 0 for value in self.scales):
            raise ValueError("Expected finite positive scale levels")
        if len(set(self.angles)) != len(self.angles) or len(set(self.scales)) != len(self.scales):
            raise ValueError("Expected unique rotation and scale levels")
        if type(self.seed) is not int:
            raise ValueError("Expected an integer seed")

    @property
    def target_xy(self) -> Point:
        return tuple(side * fraction for side, fraction in zip(
            self.canvas_wh, self.target_fraction_xy, strict=True
        ))


def transform_point(matrix: NDArray[np.float64], point: Point) -> Point:
    x, y = matrix @ (*point, 1)
    return float(x), float(y)


def source_center(source_wh: Size) -> Point:
    return source_wh[0] / 2, source_wh[1] / 2


def centered_matrix(
    source_wh: Size, target_xy: Point, angle: float, scale: float,
) -> NDArray[np.float64]:
    pivot = source_center(source_wh)
    matrix = cv2.getRotationMatrix2D(pivot, angle, scale)
    matrix[:, 2] += np.asarray(target_xy) - pivot
    return matrix


def offset_limits(
    matrix: NDArray[np.float64], source_wh: Size, canvas_wh: Size,
) -> tuple[int, int, int, int]:
    width, height = source_wh
    corners = np.array(((0, 0), (width, 0), (0, height), (width, height)))
    mapped = corners @ matrix[:, :2].T + matrix[:, 2]
    lower = mapped.min(axis=0)
    upper = mapped.max(axis=0)
    return (
        ceil(-lower[0]), floor(canvas_wh[0] - upper[0]),
        ceil(-lower[1]), floor(canvas_wh[1] - upper[1]),
    )


def sample_offset(limits: tuple[int, int, int, int], rng: random.Random) -> tuple[int, int]:
    low_x, high_x, low_y, high_y = limits
    if not (low_x <= 0 <= high_x and low_y <= 0 <= high_y):
        raise ValueError("Centered image does not fit the synthetic canvas")
    width, height = high_x - low_x + 1, high_y - low_y + 1
    if width * height == 1:
        raise ValueError("No nonzero offset fits the synthetic canvas")
    zero = -low_y * width - low_x
    index = rng.randrange(width * height - 1)
    row, column = divmod(index + (index >= zero), width)
    return low_x + column, low_y + row


def validate_geometry(source_wh: Size, config: SyntheticConfig) -> None:
    if min(source_wh) <= 0:
        raise ValueError("Invalid source dimensions")
    # S4 can draw any combination; validate each source size once.
    for angle in set(config.angles) | {0}:
        for scale in set(config.scales) | {1}:
            matrix = centered_matrix(source_wh, config.target_xy, angle, scale)
            lo_x, hi_x, lo_y, hi_y = offset_limits(matrix, source_wh, config.canvas_wh)
            if not (lo_x <= 0 <= hi_x and lo_y <= 0 <= hi_y):
                raise ValueError("Source cannot fit the synthetic canvas at all configured levels")
            if lo_x == hi_x and lo_y == hi_y:
                raise ValueError("Source leaves no room for a nonzero synthetic offset")


def input_identity(
    image_id: str, canvas_wh: Size, matrix: NDArray[np.float64],
) -> str:
    coefficients = [0.0 if value == 0 else float(value) for value in matrix.flat]
    key = json.dumps((image_id, canvas_wh, coefficients), separators=(",", ":")).encode()
    return hashlib.sha256(key).hexdigest()[:24]


def variants(image_id: str, source_wh: Size, config: SyntheticConfig):
    # Per-image random streams do not depend on candidate or iteration order.
    rng = random.Random(f"{config.seed}:{image_id}")
    specs = [
        ("E1-S1", "centered", 0, 1, False),
        ("E1-S1", "offset", 0, 1, True),
        *(("E1-S2", f"rotation_{i}", angle, 1, False)
          for i, angle in enumerate(config.angles)),
        *(("E1-S3", f"scale_{i}", 0, scale, False)
          for i, scale in enumerate(config.scales)),
        ("E1-S4", "combined", rng.choice(config.angles), rng.choice(config.scales), True),
    ]
    for scenario, variant, angle, scale, vary_offset in specs:
        matrix = centered_matrix(source_wh, config.target_xy, angle, scale)
        offset = (0, 0)
        if vary_offset:
            offset = sample_offset(offset_limits(matrix, source_wh, config.canvas_wh), rng)
            matrix[:, 2] += offset
        face_x, face_y = transform_point(matrix, source_center(source_wh))
        yield {
            "sample_id": f"{image_id}:{scenario}:{variant}",
            "input_id": input_identity(image_id, config.canvas_wh, matrix),
            "scenario_id": scenario, "variant_id": variant,
            "rotation_deg": angle, "scale": scale, "offset_x": offset[0], "offset_y": offset[1],
            "reference_x": face_x, "reference_y": face_y,
            **dict(zip(MATRIX_FIELDS, map(float, matrix.flat), strict=True)),
        }


def render_variant(
    image: NDArray[np.uint8], row: dict, canvas_wh: Size,
) -> NDArray[np.uint8]:
    """Replay a CSV row with one resampling of its source RGB image."""
    source_wh = int(row["source_width"]), int(row["source_height"])
    if image.dtype != np.uint8 or image.shape != (source_wh[1], source_wh[0], 3):
        raise ValueError("Expected an RGB uint8 image matching the manifest source dimensions")
    matrix = np.array([float(row[field]) for field in MATRIX_FIELDS], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Expected finite affine coefficients")
    return warp_rgb(image, matrix.reshape(2, 3), canvas_wh)
