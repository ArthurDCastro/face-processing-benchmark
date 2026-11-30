"""MBS checks using synthetic imagery and controlled barrier maps."""

from dataclasses import replace
from pathlib import Path

import dlib
import numpy as np
import pytest

from face_processing_benchmark.methods.segmentation.classical.mbs import (
    MBSConfig,
    MBSSegmenter,
)

METHODS = Path(__file__).resolve().parents[1] / "configs" / "methods.yaml"


@pytest.fixture
def config() -> MBSConfig:
    return MBSConfig.from_yaml(METHODS)


def test_dlib_preserves_geometry_and_normalizes_saliency(config):
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[10:38, 16:48] = (200, 160, 120)
    result = MBSSegmenter(replace(config, max_side_px=32)).segment(image)

    assert result.status == "ok", result.error_reason
    assert result.internal_size_wh == (32, 24)
    assert result.mask.shape == result.saliency.shape == (48, 64)
    assert result.saliency.dtype == np.float32
    assert result.mask.dtype == np.uint8
    assert np.isfinite(result.saliency).all()
    assert result.saliency.min() == 0 and result.saliency.max() == 1
    assert result.mask[24, 32] == 1 and result.mask[0, 0] == 0
    assert np.unique(result.mask).tolist() == [0, 1]


def test_component_filter_keeps_large_regions_and_preserves_map(config, monkeypatch):
    barrier = np.zeros((32, 32), dtype=np.uint8)
    barrier[4:14, 4:14] = 100
    barrier[15:20, 15:20] = 80
    barrier[24, 24] = 100
    monkeypatch.setattr(dlib, "min_barrier_distance", lambda *args, **kwargs: barrier)
    segmenter = MBSSegmenter(replace(
        config, saliency_threshold=0.5, min_component_area_ratio=0.1
    ))
    result = segmenter.segment(np.zeros((32, 32, 3), dtype=np.uint8))

    assert result.status == "ok"
    assert result.mask.sum() == 125
    assert result.mask[24, 24] == 0
    assert result.saliency[24, 24] == 1
    assert result.saliency[16, 16] == pytest.approx(0.8)


def test_uniform_image_has_no_foreground(config):
    result = MBSSegmenter(config).segment(np.full((12, 16, 3), 120, dtype=np.uint8))
    assert result.status == "ok", result.error_reason
    assert not result.saliency.any()
    assert not result.mask.any()


@pytest.mark.parametrize(
    "image",
    [np.zeros((8, 8), dtype=np.uint8), np.zeros((2, 8, 3), dtype=np.uint8)],
)
def test_invalid_image_is_reported(config, image):
    result = MBSSegmenter(config).segment(image)
    assert result.status == "error"
    assert result.failure_stage == "preprocess"
    assert result.saliency is None and result.mask is None


def test_dlib_failure_is_reported(config, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(dlib, "min_barrier_distance", fail)
    result = MBSSegmenter(config).segment(np.zeros((8, 8, 3), dtype=np.uint8))

    assert result.status == "error"
    assert result.failure_stage == "inference"
    assert "simulated failure" in result.error_reason
    assert result.inference_ms >= 0
    assert result.postprocess_ms is None


@pytest.mark.parametrize(
    "changes",
    [
        {"iterations": 0},
        {"do_left_right_scans": 1},
        {"saliency_threshold": 0},
        {"min_component_area_ratio": -0.1},
    ],
)
def test_invalid_configuration_is_rejected(config, changes):
    with pytest.raises(ValueError):
        replace(config, **changes)
