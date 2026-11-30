"""Exercise E2 timing and resume using temporary metadata and synthetic inputs."""

import argparse
import csv
import importlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.methods.segmentation.classical import refinement

ROOT = Path(__file__).resolve().parents[1]


def test_performance_resume_keeps_paired_repetitions(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    e2 = importlib.import_module("run_e2")
    audit = importlib.import_module("validate_e2_results")
    experiment = yaml.safe_load(e2.DEFAULT_CONFIG.read_text())
    manifest = tmp_path / "samples.csv"
    manifest.write_text("id,image,matte\nimage,image.png,never-read.png\n")
    experiment["modes"]["technical_validation"]["manifest"] = str(manifest)
    config = tmp_path / "e2.yaml"
    config.write_text(yaml.safe_dump(experiment))

    @dataclass
    class Parameters:
        value: int = 1

    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    segment = Mock(side_effect=[
        PersonSegmentationResult(mask, "ok", 1),
        PersonSegmentationResult(mask, "ok", 1),
        KeyboardInterrupt(),
    ])
    segmenter = SimpleNamespace(segment=segment)
    builder = Mock(return_value=segmenter)
    definition = e2.Method(Parameters(), builder)
    monkeypatch.setattr(e2, "method_definition", lambda *_: definition)
    monkeypatch.setattr(
        refinement, "ClosedFormMattingSegmenter",
        lambda _: SimpleNamespace(refine=lambda _, trimap: SimpleNamespace(
            status="ok", mask=trimap, preprocess_ms=0.1, initialization_ms=None,
            inference_ms=0.2, postprocess_ms=0.1,
        )),
    )
    monkeypatch.setattr(e2, "raw_file", lambda _, __, filename: Path(filename))
    decode = Mock(return_value=np.zeros((32, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(e2, "read_rgb", decode)
    monkeypatch.setattr(e2, "read_reference", Mock(side_effect=AssertionError("Reference read")))
    monkeypatch.setattr(e2.cv2, "setNumThreads", Mock())
    args = argparse.Namespace(
        config=config, output_root=tmp_path / "results", mode="technical_validation",
        configuration=["grabcut", "grabcut_closed_form_matting"], scenario="E2-S2",
        image_id="image", limit=None, warmup=1, repetitions=2, threads=1, device="cpu",
        resume=None, log_file=False,
    )
    with pytest.raises(KeyboardInterrupt):
        e2.run(args)
    output, = args.output_root.iterdir()
    with (output / "timing_repeats.csv").open(newline="") as stream:
        assert {row["repetition"] for row in csv.DictReader(stream)} == {"1"}

    segment.side_effect = None
    segment.return_value = PersonSegmentationResult(mask, "ok", 1)
    args.resume = output
    assert e2.run(args) == (output, 0)
    assert audit.validate(output) == (1, 2, 4, 0)
    assert segment.call_count == 5  # Two warmups, two measured bases and one interrupted base.
    assert decode.call_count == builder.call_count == 2
    assert e2.run(args) == (output, 0)
    assert builder.call_count == 2
    with (output / "timing_repeats.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert len({row["shared_mask_id"] for row in rows}) == 2
    assert all(row["device"] == "cpu" and "iou" not in row for row in rows)
    with (output / "timing_repeats.csv").open("a") as stream:
        with (output / "timing_repeats.csv").open() as original:
            next(original)
            stream.write(next(original))
    with pytest.raises(ValueError, match="duplicate"):
        audit.validate(output)


def test_s3_scores_first_repetition_after_all_timing_runs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    e2 = importlib.import_module("run_e2")
    audit = importlib.import_module("validate_e2_results")
    experiment = yaml.safe_load(e2.DEFAULT_CONFIG.read_text())
    manifest = tmp_path / "samples.csv"
    manifest.write_text("id,image,matte\nimage,image.png,matte.png\n")
    for name in ("image.png", "matte.png"):
        (tmp_path / name).write_text(name)
    experiment["modes"]["technical_validation"]["manifest"] = str(manifest)
    config = tmp_path / "e2.yaml"
    config.write_text(yaml.safe_dump(experiment))
    events = []
    foreground = np.ones((8, 8), dtype=np.uint8)
    background = np.zeros_like(foreground)

    @dataclass(frozen=True)
    class Parameters:
        value: int = 1

    def segment(_):
        events.append("segment")
        mask = foreground if len(events) == 2 else background
        return PersonSegmentationResult(mask, "ok", 1)

    def reference(*_):
        assert events == ["segment"] * 3
        events.append("reference")
        return foreground.astype(np.float32)

    definition = e2.Method(Parameters(), Mock(return_value=SimpleNamespace(segment=segment)))
    monkeypatch.setattr(e2, "method_definition", lambda *_: definition)
    monkeypatch.setattr(e2, "raw_file", lambda _, __, path: tmp_path / path)
    decode = Mock(return_value=np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(e2, "read_rgb", decode)
    monkeypatch.setattr(e2, "read_reference", reference)
    monkeypatch.setattr(e2.cv2, "setNumThreads", Mock())
    output, failures = e2.run(argparse.Namespace(
        config=config, output_root=tmp_path / "results", mode="technical_validation",
        configuration=["grabcut"], scenario="E2-S3", image_id="image", limit=None,
        warmup=1, repetitions=2, threads=1, device="cpu", resume=None, log_file=False,
        retain_c0_alpha=True,
    ))
    assert failures == 0 and audit.validate(output) == (1, 1, 3, 0)
    assert events == ["segment", "segment", "segment", "reference"]
    decode.assert_called_once()
    with (output / "per_image.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert float(row["iou"]) == 1
    np.testing.assert_array_equal(np.load(output / row["alpha_path"]), foreground)
    with (output / "timing_repeats.csv").open(newline="") as stream:
        timing = list(csv.DictReader(stream))
    assert [row["repetition"] for row in timing] == ["1", "2"]
    assert "iou" not in timing[0]
