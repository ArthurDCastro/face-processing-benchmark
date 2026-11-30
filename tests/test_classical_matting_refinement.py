"""Validate shared trimap generation and optional refinement."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.evaluation.segmentation_metrics import (
    evaluate_alpha_segmentation,
)
from face_processing_benchmark.methods.segmentation.classical.closed_form_matting import (
    ClosedFormMattingConfig,
    ClosedFormMattingResult,
)
from face_processing_benchmark.methods.segmentation.classical.grabcut import (
    GrabCutConfig,
    GrabCutSegmenter,
)
from face_processing_benchmark.methods.segmentation.classical.mbs import (
    MBSConfig,
    MBSSegmenter,
)
from face_processing_benchmark.methods.segmentation.classical.refinement import (
    ClassicalMattingRefiner,
    RefinementConfig,
    TrimapConfig,
    mask_to_trimap,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TRIMAP = TrimapConfig("rectangle", 3, 3, 0)


@pytest.fixture
def refiner():
    return ClassicalMattingRefiner(
        RefinementConfig(True, TRIMAP),
        ClosedFormMattingConfig.from_yaml(CONFIGS / "methods.yaml"),
    )


def test_trimap_keeps_disconnected_and_edge_touching_objects():
    mask = np.zeros((13, 15), dtype=np.uint8)
    mask[:5, :5] = 1
    mask[7:12, 9:14] = 1

    trimap = mask_to_trimap(mask, TRIMAP)

    expected = np.zeros_like(mask, dtype=np.float32)
    expected[:6, :6] = 0.5
    expected[6:13, 8:15] = 0.5
    expected[:4, :4] = 1
    expected[8:11, 10:13] = 1
    np.testing.assert_array_equal(trimap, expected)
    assert trimap.dtype == np.float32


@pytest.mark.parametrize("value", [0, 1])
def test_uniform_mask_keeps_its_label_without_calling_solver(value, refiner):
    mask = np.full((10, 12), value, dtype=np.uint8)
    initial = PersonSegmentationResult(mask, "ok", 1.0)
    solver = Mock()
    refiner.segmenter = solver

    result = refiner.refine(np.zeros((*mask.shape, 3), dtype=np.uint8), initial)

    assert result.status == "skipped_uniform"
    np.testing.assert_array_equal(result.trimap, mask)
    np.testing.assert_array_equal(result.alpha, mask)
    assert result.alpha.dtype == np.float32
    solver.refine.assert_not_called()


def test_band_radius_and_kernel_strategy_change_uncertain_region():
    mask = np.zeros((21, 21), dtype=np.uint8)
    mask[6:15, 6:15] = 1
    narrow = mask_to_trimap(mask, TRIMAP)
    wide = mask_to_trimap(mask, replace(TRIMAP, unknown_band_radius_px=1))
    ellipse = mask_to_trimap(mask, replace(TRIMAP, strategy="ellipse"))

    assert np.count_nonzero(wide == 0.5) > np.count_nonzero(narrow == 0.5)
    assert narrow[5, 5] == 0.5
    assert ellipse[5, 5] == 0


def test_missing_seeds_are_reported_and_trimap_is_preserved(refiner):
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[5, 5] = 1
    initial = PersonSegmentationResult(mask, "ok", 1.0)

    result = refiner.refine(np.zeros((*mask.shape, 3), dtype=np.uint8), initial)

    assert result.status == "error"
    assert result.failure_stage == "trimap"
    assert result.alpha is None
    assert set(np.unique(result.trimap)) == {0, 0.5}
    assert result.initial.mask is mask


@pytest.mark.parametrize("method", ["grabcut", "mbs"])
def test_refiner_uses_existing_segmenter_output(method, refiner):
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[10:38, 16:48] = (200, 160, 120)
    methods = CONFIGS / "methods.yaml"
    if method == "grabcut":
        segmenter = GrabCutSegmenter(GrabCutConfig.from_yaml(methods, rng_seed=42))
    else:
        segmenter = MBSSegmenter(MBSConfig.from_yaml(methods))
    initial = segmenter.segment(image)
    assert initial.status == "ok", initial.error_reason
    original = initial.mask.copy()
    solver = Mock()
    solver.refine.return_value = ClosedFormMattingResult(
        np.full(image.shape[:2], 0.25, dtype=np.float32), "ok", 1.0
    )
    refiner.segmenter = solver

    disabled = ClassicalMattingRefiner(
        replace(refiner.config, enabled=False), refiner.matting_config
    )
    unchanged = disabled.refine(image, initial)
    assert unchanged.status == "disabled"
    assert unchanged.initial is initial and unchanged.mask is initial.mask
    assert unchanged.trimap is unchanged.alpha is None
    assert "segmenter" not in vars(disabled)

    result = refiner.refine(image, initial)
    assert result.status == "ok", result.error_reason
    forwarded_image, forwarded_trimap = solver.refine.call_args.args
    assert forwarded_image is image and forwarded_trimap is result.trimap
    assert result.alpha.shape == initial.mask.shape
    assert result.alpha.dtype == np.float32
    assert np.all(result.alpha[result.trimap == 0] == 0)
    assert np.all(result.alpha[result.trimap == 1] == 1)
    assert np.all(result.alpha[result.trimap == 0.5] == 0.25)
    np.testing.assert_array_equal(initial.mask, original)


def test_refines_with_existing_closed_form_solver(refiner):
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[5:19, 8:24] = 1
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask == 1] = (180, 140, 100)
    initial = PersonSegmentationResult(mask, "ok", 1.0)

    result = refiner.refine(image, initial)

    assert result.status == "ok", result.error_reason
    assert result.alpha.shape == mask.shape
    assert result.alpha.dtype == np.float32
    assert np.all((result.alpha >= 0) & (result.alpha <= 1))


def test_boundary_f1_uses_pixel_tolerance():
    prediction = np.zeros((9, 9), dtype=np.float32)
    reference = prediction.copy()
    prediction[4, 4] = reference[4, 5] = 1

    for tolerance, expected in ((0, 0), (1, 1)):
        metrics = evaluate_alpha_segmentation(
            prediction, reference, threshold=0.5, boundary_tolerance_px=tolerance
        )
        assert metrics["boundary_f1"] == expected
