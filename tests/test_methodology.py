"""Synthetic checks for the finalized scientific policies."""

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from face_processing_benchmark.evaluation.e2 import Configuration
from face_processing_benchmark.evaluation.segmentation_metrics import boundary_tolerance_px

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("width", "height", "expected"), [
    (640, 480, 2.0),
    (1920, 1080, np.hypot(1920, 1080) * 0.002),
    (6000, 8000, 10.0),
])
def test_boundary_tolerance_respects_clamp_and_fraction(width, height, expected):
    assert boundary_tolerance_px(width, height) == pytest.approx(expected)


def test_e3_uses_source_diagonal_for_both_conditions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    cli = importlib.import_module("run_e3")
    image = np.zeros((900, 1200, 3), dtype=np.uint8)
    cropped = image[:400, :400]
    geometry = {
        "source_size": [1200, 900], "common_bounds": None, "detection": {"status": "ok", "ms": 0},
        "conditions": {
            "C0": {"status": "ok", "output_size": [1200, 900]},
            "C1": {"status": "ok", "output_size": [1200, 900]},
            "C2": {"status": "ok", "output_size": [400, 400]},
        },
    }
    observed = []

    def evaluate(_, __, **kwargs):
        observed.append(kwargs["boundary_tolerance_px"])
        return [{"configuration_id": "grabcut", "status": "ok", "total_ms": 1}]

    monkeypatch.setattr(cli, "evaluate_image", evaluate)
    cfg = Configuration("grabcut", "grabcut", False, "binary_mask")
    identity = {"threshold": 0.5, "boundary_policy": {}, "detector": {"method_id": "yunet"}}
    tasks = {(condition, "grabcut"): None for condition in ("C0", "C1", "C2")}
    rows = list(cli.condition_records(
        "image", image, None, geometry, {"C0": image, "C1": image, "C2": cropped},
        {}, (cfg,), None, None, None, None, identity, SimpleNamespace(processing=lambda _: None),
        tasks, None, Path("test"),
    ))
    assert observed == [3.0, 3.0]
    assert [row["boundary_tolerance_px"] for row in rows] == [3.0] * 3


def test_final_s2_defaults_and_development_s3(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    cli = importlib.import_module("run_e2")
    common = yaml.safe_load((ROOT / "configs/common.yaml").read_text())
    args = argparse.Namespace(scenario="E2-S2", mode="final_evaluation", warmup=None,
                              repetitions=None, threads=None, device=None)
    assert cli.performance_settings(args, common, {"grabcut": []}) == {
        "warmups": 2, "repetitions": 5, "threads": 1, "device": "cpu",
    }
    args.scenario, args.mode = "E2-S3", "technical_validation"
    assert cli.performance_settings(args, common, {"grabcut": []})["repetitions"] == 1


def test_latest_comparisons_crosses_modes(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    cli = importlib.import_module("generate_comparisons")
    for name in ("test/run-20260101T000000Z-old", "ppm100/run-20260201T000000Z-new"):
        path = tmp_path / name
        path.mkdir(parents=True)
        (path / "manifest.json").write_text("{}")
    assert cli.latest_benchmark(tmp_path).name == "run-20260201T000000Z-new"
