"""Check GrabCut without accessing a dataset or a reference matte."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from face_processing_benchmark.evaluation.segmentation_metrics import (
    evaluate_binary_segmentation,
)
from face_processing_benchmark.methods.segmentation.classical.grabcut import (
    GrabCutConfig,
    GrabCutSegmenter,
)


@pytest.fixture
def segmenter() -> GrabCutSegmenter:
    return GrabCutSegmenter(GrabCutConfig(
        iterations=2,
        max_side_px=48,
        border_fraction=0.05,
        foreground_inset_fraction_xy=(0.25, 0.15),
        rng_seed=42,
    ))


@pytest.fixture
def portrait() -> np.ndarray:
    image = np.full((64, 80, 3), (0, 120, 255), dtype=np.uint8)
    image[12:54, 24:56] = (255, 20, 0)
    return image


def test_binary_mask_is_restored_to_input_size(segmenter, portrait):
    original = portrait.copy()

    result = segmenter.segment(portrait)

    assert result.status == "ok", result.error_reason
    assert result.internal_size_wh == (48, 38)
    assert result.mask.shape == portrait.shape[:2]
    assert result.mask.dtype == np.uint8
    assert np.unique(result.mask).tolist() == [0, 1]
    assert result.mask[32, 40] == 1
    assert result.mask[0, 0] == 0
    assert result.initialization_ms >= 0
    assert result.inference_ms >= 0
    assert result.total_ms >= result.initialization_ms + result.inference_ms
    np.testing.assert_array_equal(portrait, original)


def test_initialization_labels_are_auditable_and_output_is_repeatable(
    segmenter, portrait
):
    first = segmenter.segment(portrait)
    second = segmenter.segment(portrait)

    assert first.status == second.status == "ok"
    seeds = np.full((38, 48), cv2.GC_BGD, dtype=np.uint8)
    seeds[1:-1, 2:-2] = cv2.GC_PR_BGD
    seeds[5:-5, 12:-12] = cv2.GC_PR_FGD
    np.testing.assert_array_equal(first.initialization_mask, seeds)
    np.testing.assert_array_equal(second.initialization_mask, seeds)
    np.testing.assert_array_equal(first.mask, second.mask)


@pytest.mark.parametrize(
    ("bad_image", "stage"),
    [
        (np.zeros((8, 8), dtype=np.uint8), "preprocess"),
        (np.zeros((8, 8, 3), dtype=np.float32), "preprocess"),
        (np.zeros((2, 8, 3), dtype=np.uint8), "initialization"),
    ],
)
def test_invalid_image_returns_a_structured_error(segmenter, bad_image, stage):
    result = segmenter.segment(bad_image)

    assert result.status == "error"
    assert result.failure_stage == stage
    assert result.error_reason
    assert result.mask is None
    assert result.inference_ms is None
    assert result.total_ms >= 0


def test_opencv_error_preserves_initialization(segmenter, portrait, monkeypatch):
    def fail(*args):
        raise cv2.error("simulated GrabCut failure")

    monkeypatch.setattr(cv2, "grabCut", fail)
    result = segmenter.segment(portrait)

    assert result.status == "error"
    assert result.failure_stage == "inference"
    assert "simulated GrabCut failure" in result.error_reason
    assert result.initialization_mask is not None
    assert result.inference_ms >= 0
    assert result.postprocess_ms is None
    assert result.mask is None


def test_yaml_configuration_rejects_invalid_initialization(tmp_path: Path):
    path = tmp_path / "methods.yaml"
    path.write_text(
        "schema_version: 2\nkind: methods\nmethods:\n  grabcut:\n    parameters:\n"
        "      iterations: 2\n"
        "      resolution_policy:\n"
        "        max_side_px: null\n        mask_restoration: nearest_neighbor\n"
        "      initialization:\n"
        "        rule: border_and_center_prior\n"
        "        border_fraction: 0.2\n        foreground_inset_fraction_xy: [0.1, 0.3]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="foreground insets"):
        GrabCutConfig.from_yaml(path, rng_seed=42)


def test_binary_and_alpha_metrics_share_the_original_pixel_space():
    prediction = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    alpha = np.array([[0.75, 0.5, 0.25, 0]], dtype=np.float32)

    metrics = evaluate_binary_segmentation(prediction, alpha, threshold=0.5)

    assert metrics == pytest.approx({
        "iou": 1 / 3,
        "dice": 0.5,
        "sad": 1.5,
        "mse": 0.21875,
        "mae": 0.375,
    })
