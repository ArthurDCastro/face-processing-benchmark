"""Synthetic tests for E3 geometry, baseline provenance and resumability."""

import argparse
import csv
import importlib
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from face_processing_benchmark.core.types import FaceDetectionResult, PersonSegmentationResult
from face_processing_benchmark.evaluation.e3_geometry import (
    area,
    prepare_geometry,
    region,
    score_mask,
    transform_reference,
)
from face_processing_benchmark.methods.alignment.cropping import CroppingAligner
from face_processing_benchmark.methods.alignment.padding import PaddingAligner
from face_processing_benchmark.methods.segmentation.classical import refinement

ROOT = Path(__file__).resolve().parents[1]
BOX = (4, 4, 9, 9)
ALIGNERS = {"C1": PaddingAligner(), "C2": CroppingAligner()}


def found(_):
    return FaceDetectionResult((BOX,), BOX, 0, 0, "ok")


def test_subpixel_padding_and_exact_crop_align_alpha_and_rgb():
    gray = np.tile(np.arange(32, dtype=np.uint8) * 7, (32, 1))
    image = np.repeat(gray[..., None], 3, axis=-1)
    alpha = gray.astype(np.float32) / 255
    detect = Mock(side_effect=found)
    geometry, aligned = prepare_geometry(image, detect, ALIGNERS)
    detect.assert_called_once()
    shapes = geometry["conditions"]
    bounds = shapes["C1"]["valid_bounds"]
    padded = transform_reference(alpha, "C1", shapes["C1"])
    cropped = transform_reference(alpha, "C2", shapes["C2"])
    np.testing.assert_allclose(
        region(padded, bounds), region(aligned["C1"][..., 0], bounds) / 255,
        atol=1 / 255, rtol=0,
    )
    assert np.count_nonzero(padded) == np.count_nonzero(region(padded, bounds))
    np.testing.assert_array_equal(cropped, aligned["C2"][..., 0].astype(np.float32) / 255)
    assert np.shares_memory(cropped, alpha)
    assert shapes["C1"]["matrix"][0][2] % 1 == 0.5
    assert 0 < area(geometry["common_bounds"]) <= cropped.size


def test_common_domain_does_not_credit_excluding_wrong_pixels():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    geometry, _ = prepare_geometry(image, found, ALIGNERS)
    shapes = geometry["conditions"]
    common = geometry["common_bounds"]
    alpha = np.ones(image.shape[:2], dtype=np.float32)
    mask = np.zeros_like(alpha)
    region(mask, common)[:] = 1
    original = score_mask(mask, alpha, alpha, "C0", shapes["C0"], common,
                          threshold=0.5, tolerance=2)
    cropped = transform_reference(alpha, "C2", shapes["C2"])
    after = score_mask(cropped, cropped, alpha, "C2", shapes["C2"], common,
                       threshold=0.5, tolerance=2)
    assert original["iou_full"] < after["iou_full"] == 1
    assert original["iou_common"] == after["iou_common"] == 1


@pytest.mark.parametrize("box", [None, (-1, 0, 8, 8)])
def test_detection_failure_and_crop_near_boundary_leave_original(box):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    status = "ok" if box else "no_face"
    detector = Mock(return_value=FaceDetectionResult((), box, 0, 0, status))
    geometry, aligned = prepare_geometry(image, detector, ALIGNERS)
    assert aligned["C0"] is image
    assert geometry["common_bounds"] is None
    assert geometry["conditions"]["C2"]["stage"] == ("alignment" if box else "detection")
    if box is None:
        assert geometry["conditions"]["C1"]["stage"] == "detection"


def test_e2_retained_alpha_is_reused_and_resume_skips_valid_groups(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    e2 = importlib.import_module("run_e2")
    e3 = importlib.import_module("run_e3")
    config = yaml.safe_load(e2.DEFAULT_CONFIG.read_text())
    manifest = tmp_path / "samples.csv"
    manifest.write_text("id,image,matte\none,one.png,alpha.png\n")
    (tmp_path / "one.png").write_bytes(b"source")
    (tmp_path / "alpha.png").write_bytes(b"reference")
    config["modes"]["technical_validation"]["manifest"] = str(manifest)
    e2_config = tmp_path / "e2.yaml"
    e2_config.write_text(yaml.safe_dump(config))
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    reference = np.ones(image.shape[:2], dtype=np.float32)
    segmenter = Mock(spec=["segment"])
    segmenter.segment.side_effect = lambda rgb: PersonSegmentationResult(
        np.zeros(rgb.shape[:2], dtype=np.uint8), "ok", 1.0
    )

    @dataclass(frozen=True)
    class Params:
        name: str = "test"

    build = Mock(return_value=segmenter)
    detect = Mock(side_effect=found)
    for module in (e2, e3):
        monkeypatch.setattr(module, "method_definition", lambda *_: e2.Method(Params(), build))
        monkeypatch.setattr(module, "raw_file", lambda _, __, name: tmp_path / name)
        monkeypatch.setattr(module, "read_rgb", lambda _: image)
        monkeypatch.setattr(module, "read_reference", lambda *_: reference)
    monkeypatch.setattr(e3, "load_detector", lambda *_: (
        type("Detector", (), {"detect": staticmethod(detect)})(), {"test": True}, 0,
    ))
    monkeypatch.setattr(refinement, "ClosedFormMattingSegmenter", lambda _: object())
    subset = {
        "mode": "technical_validation", "image_id": "one", "limit": None,
        "configuration": ["grabcut", "grabcut_closed_form_matting"], "log_file": False,
    }
    baseline, failures = e2.run(argparse.Namespace(
        **subset, config=e2_config, output_root=tmp_path / "baseline", retain_c0_alpha=True,
    ))
    assert failures == 0 and segmenter.segment.call_count == 1
    args = argparse.Namespace(
        **subset, config=e3.DEFAULT_CONFIG, e2_config=e2_config, output_root=tmp_path / "e3",
        detector="yunet", block_size=None, e2_run=baseline, resume=None, log_level="ERROR",
    )
    output, failures = e3.run(args)
    assert failures == 0 and segmenter.segment.call_count == 3
    detect.assert_called_once()
    with (output / "per_image_condition.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert sum(bool(row["c0_source"]) for row in rows) == 2
    assert len({row["shared_mask_id"] for row in rows}) == 3
    args.resume = output
    assert e3.run(args) == (output, 0)
    assert segmenter.segment.call_count == 3 and build.call_count == 2
    assert detect.call_count == 1

    args.resume, args.e2_run, args.detector = None, None, None
    default_run, failures = e3.run(args)
    assert failures == 0 and segmenter.segment.call_count == 5
    with (default_run / "per_image_condition.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["detector_used"] for row in rows} == {"yunet"}
    assert {row["status"] for row in rows if row["condition"] == "C0"} == {"unavailable"}
    args.e2_run = baseline

    (tmp_path / "alpha.png").write_bytes(b"changed reference")
    args.resume = None
    with pytest.raises(ValueError, match="reference bytes changed"):
        e3.run(args)
    assert segmenter.segment.call_count == 5
