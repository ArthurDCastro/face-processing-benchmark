"""Synthetic coverage for methodological decisions and protocol provenance."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from face_processing_benchmark.evaluation.e3_geometry import score_mask
from face_processing_benchmark.evaluation.segmentation_metrics import evaluate_alpha_segmentation
from face_processing_benchmark.evaluation.statistics import describe, paired, visual_choices

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module


def test_cluster_bootstrap_percentiles_and_counts():
    rows = [("a", 0, "ok"), ("a", 0, "ok"), ("b", 1, "ok"),
            ("c", np.nan, "ok"), ("d", 1, "error"), ("e", None, "unavailable")]
    result = describe(rows)
    assert describe(reversed(rows)) == result
    assert result["mean"] == pytest.approx(1 / 3)
    assert (result["valid"], result["photos"], result["undefined"], result["failures"],
            result["unavailable"]) == (3, 2, 1, 1, 1)
    assert result["mean_ci95"] == [0, 1]
    assert (result["q1"], result["median"], result["q3"]) == (0, 0, 0.5)


def test_pairing_preserves_photo_and_excludes_errors():
    def row(image, value, status="ok"):
        return {"image_id": image, "iou": value, "status": status}

    left = [row("a", .5), row("b", .2), row("c", .1), row("d", .3)]
    right = [row("b", None, "error"), row("a", .75), row("c", None)]
    observed = list(paired(left, right, "iou", ("image_id",)))
    assert observed == [("a", .25, "ok"), ("b", None, "error"),
                        ("c", None, "ok"), ("d", None, "unavailable")]
    assert describe(observed)["mean_ci95"] == [.25, .25]
    with pytest.raises(ValueError, match="Duplicate"):
        list(paired(left * 2, right, "iou", ("image_id",)))


def test_empty_masks_and_missing_common_domain():
    empty = np.zeros((4, 4), dtype=np.float32)
    foreground = np.ones_like(empty)
    kwargs = dict(threshold=.5, boundary_tolerance_px=2)
    both = evaluate_alpha_segmentation(empty, empty, **kwargs)
    assert both == {"iou": 1, "dice": 1, "boundary_f1": None, "sad": 0, "mse": 0, "mae": 0}
    one = evaluate_alpha_segmentation(foreground, empty, **kwargs)
    assert one == {"iou": 0, "dice": 0, "boundary_f1": 0, "sad": 16, "mse": 1, "mae": 1}
    full = score_mask(empty, empty, empty, "C0", {}, None, threshold=.5, tolerance=2)
    assert full["iou_full"] == 1
    assert "iou_common" not in full


def test_visual_extrema_median_and_deterministic_ties():
    rows = [dict(image_id=image, iou=score, status=status) for image, score, status in (
        ("z", .1, "ok"), ("b", .7, "ok"), ("a", .7, "ok"), ("failure", 1, "error"),
    )]
    assert {key: row["image_id"] for key, row in visual_choices(rows, "iou").items()} == {
        "best": "a", "worst": "z", "median": "a",
    }


def test_stratification_and_visual_pair_ids(script):
    analysis = script("analyze_experiment")
    rows = [dict(image_id="same", sample_id=sample, detector=detector, strategy="cropping",
                 scenario_id=scenario, status="ok", error_normalized=value)
            for detector, values in (("a", (1, 2)), ("b", (1.5, 1)))
            for sample, scenario, value in zip(("s1", "s2"), ("S1", "S2"), values)]
    result = analysis.analyze(rows, "e1", ("scenario_id",))
    assert len(result["summaries"]) == 4
    chosen = {item["category"]: item for item in result["examples"] if "left" in item}
    assert chosen["largest_positive"]["sample_id"] == "s1"
    assert chosen["largest_negative"]["sample_id"] == "s2"


def test_radius_choice_uses_common_photos_and_secondary_score(script):
    sweep = script("select_trimap_radius")
    rows = [dict(image_id=image, method=method, radius=radius,
                 status="error" if image == "excluded" and radius == 4 else "ok",
                 iou=.5 if image == "shared" else (1 if radius == 12 else 0),
                 boundary_f1=.9 if radius in (8, 12) else .2)
            for method in sweep.METHODS for image in ("shared", "excluded") for radius in sweep.RADII]
    result = sweep.summarize(rows)
    assert result["selected_radius"] == 8
    assert all(score["score"] == .5 for score in result["scores"])
    assert len(result["failures"]) == 2
    assert sweep.summarize(rows[:3])["selected_radius"] is None


def test_resume_identity_uses_commit_and_checkpoint_content(script, tmp_path):
    manifest = script("_run_manifest")
    validator = script("validate_benchmark")
    file = tmp_path / "checkpoint"
    file.write_bytes(b"first")
    record = manifest.file_identity(file)

    def protocol():
        return dict(git_commit="abc", yaml={}, models={"model": record},
                    metrics_source_sha256="metric", trimap_radius=4, environment={})

    assert validator.freeze_identity(protocol()) != validator.freeze_identity(dict(protocol(), git_commit="def"))
    file.write_bytes(b"second")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.file_identity(file, record["sha256"])


def test_sweep_reuses_initial_mask_and_keeps_each_refinement_time():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from face_processing_benchmark.core.types import PersonSegmentationResult
    from face_processing_benchmark.evaluation.e2 import Configuration, evaluate_image

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    initial = PersonSegmentationResult(np.ones((4, 4), dtype=np.uint8), "ok", 1.0)
    segmenter = Mock()
    segmenter.segment.return_value = initial
    refiner = Mock()
    alpha = np.ones((4, 4), dtype=np.float32)
    calls = []

    def refine(rgb, result, *, measure):
        assert rgb is image and result is initial
        with measure("trimap"):
            pass
        if len(calls) == 1:
            with measure("refinement"):
                pass
        return SimpleNamespace(status="ok", failure_stage=None, error_reason=None,
                               trimap=None, alpha=alpha, matting=None)

    refiner.refine.side_effect = refine
    configs = tuple(Configuration(str(radius), "grabcut", True, "alpha") for radius in (4, 8, 12))
    rows = list(evaluate_image(image, lambda: alpha, segmenter=segmenter, configurations=configs,
                               refiner=refiner, threshold=.5, boundary_tolerance_px=2,
                               before_refinement=lambda config: calls.append(config.identifier)))
    segmenter.segment.assert_called_once_with(image)
    assert calls == ["4", "8", "12"]
    assert [row["iou"] for row in rows] == [1, 1, 1]
    assert rows[0]["refinement_ms"] is not None
    assert rows[1]["refinement_ms"] is rows[2]["refinement_ms"] is None


def test_area_strata_keep_original_photo_pair(script):
    analyze = script("analyze_experiment").analyze
    rows = [
        dict(image_id=image, condition=condition, configuration_id="grabcut", status="ok",
             iou_common=iou, source_pixels_retained_ratio=ratio)
        for image, condition, iou, ratio in (
            ("a", "C0", .4, "1.0"), ("a", "C2", .7, "0.5"),
            ("b", "C0", .8, "1.0"), ("b", "C2", .5, "0.6"),
        )
    ]
    result = analyze(rows, "e3", ("source_pixels_retained_ratio",))
    assert [pair["metrics"]["iou_common"]["valid"] for pair in result["comparisons"]] == [1, 1]
    assert [pair["metrics"]["iou_common"]["mean"] for pair in result["comparisons"]] == pytest.approx([.3, -.3])
