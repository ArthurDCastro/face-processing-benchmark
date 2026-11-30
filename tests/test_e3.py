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



@pytest.fixture
def mocked_preparation(monkeypatch):
    from contextlib import contextmanager
    from multiprocessing import Pipe
    from threading import Thread

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    executor = importlib.import_module("run_e3")

    @contextmanager
    def spawn_fake(target, *args):
        requests, sender = Pipe(duplex=False)
        receiver, replies = Pipe(duplex=False)
        worker = Thread(target=target, args=(requests, replies, *args))
        worker.start()
        try:
            yield sender, receiver
        finally:
            sender.send(None)
            worker.join()
            sender.close()
            receiver.close()

    monkeypatch.setattr(executor, "preparation_process", spawn_fake)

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


def test_e2_retained_alpha_is_reused_and_resume_skips_valid_groups(monkeypatch, tmp_path, mocked_preparation):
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
    audit = importlib.import_module("validate_benchmark")
    saved = audit.read_json(output / "config.json")
    report = audit.audit_e3(output, {"mode": "test"}, {
        "image_ids": ["one"], "configurations": list(saved["configurations"]), "dataset": "ppm100",
    }, saved)
    assert report["baseline_unavailable"] == 0
    assert report["eligible:grabcut:C1"] == 1
    assert report["eligible:grabcut:C2"] == 1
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


def test_profile_and_bounded_padding_reuse_preserve_metrics(monkeypatch, tmp_path, mocked_preparation):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    e2 = importlib.import_module("run_e2")
    e3 = importlib.import_module("run_e3")
    config = yaml.safe_load(e2.DEFAULT_CONFIG.read_text())
    manifest = tmp_path / "samples.csv"
    manifest.write_text("id,image,matte\none,one.png,alpha.png\n")
    for name in ("one.png", "alpha.png"):
        (tmp_path / name).touch()
    config["modes"]["technical_validation"]["manifest"] = str(manifest)
    e2_config = tmp_path / "e2.yaml"
    e2_config.write_text(yaml.safe_dump(config))
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    truth = (image[..., 0] > 127).astype(np.float32)
    supplied_inputs = []
    segmenter = Mock(spec=["segment"])

    def predict(rgb):
        supplied_inputs.append(rgb.copy())
        return PersonSegmentationResult((rgb[..., 0] > 127).astype(np.uint8), "ok", 1.0)

    segmenter.segment.side_effect = predict

    @dataclass(frozen=True)
    class Params:
        name: str = "test"

    detect = Mock(side_effect=found)
    monkeypatch.setattr(e3, "method_definition", lambda *_: e2.Method(Params(), lambda _: segmenter))
    monkeypatch.setattr(e3, "raw_file", lambda _, __, name: tmp_path / name)
    monkeypatch.setattr(e3, "read_rgb", lambda _: image)
    monkeypatch.setattr(e3, "read_reference", lambda *_: truth)
    monkeypatch.setattr(e3, "load_detector", lambda *_: (
        type("Detector", (), {"detect": staticmethod(detect)})(), {"test": True}, 0,
    ))
    align = PaddingAligner.align
    padding_calls = []

    def count_padding(self, rgb, box):
        padding_calls.append(box)
        return align(self, rgb, box)

    monkeypatch.setattr(PaddingAligner, "align", count_padding)
    args = argparse.Namespace(
        mode="technical_validation", image_id="one", limit=None, configuration=["grabcut", "mbs"],
        log_file=False, config=e3.DEFAULT_CONFIG, e2_config=e2_config, output_root=tmp_path / "results",
        detector="yunet", block_size=None, e2_run=None, resume=None, log_level="ERROR",
        profile=True, padding_cache_mib=0,
    )

    with pytest.raises(ValueError, match="C0 required"):
        e3.run(argparse.Namespace(**vars(args), require_c0=True))
    detect.assert_not_called()

    original, failures = e3.run(args)
    assert failures == 0 and len(padding_calls) == 2
    original_inputs = supplied_inputs[:]
    supplied_inputs.clear()
    padding_calls.clear()
    optimized, failures = e3.run(argparse.Namespace(**(vars(args) | {"padding_cache_mib": 1})))
    assert failures == 0 and len(padding_calls) == 1
    assert detect.call_count == 2
    for left, right in zip(original_inputs, supplied_inputs, strict=True):
        np.testing.assert_array_equal(left, right)

    def metrics(path):
        with (path / "per_image_condition.csv").open(newline="") as stream:
            return [{key: value for key, value in row.items() if key.endswith(("_full", "_common"))}
                    for row in csv.DictReader(stream)]

    assert metrics(original) == metrics(optimized)
    with (optimized / "profile.csv").open(newline="") as stream:
        profile = list(csv.DictReader(stream))
    assert len(profile) == 2
    import json
    assert json.loads(profile[1]["stages_ms"])["C1"]["padding_cache_hit"] is True
    assert float(profile[1]["journal_write_ms"]) >= 0
    assert (optimized / "profile_summary.json").is_file()

    crop = CroppingAligner.align
    cropping_calls = []

    def count_crop(self, rgb, box):
        cropping_calls.append(box)
        return crop(self, rgb, box)

    monkeypatch.setattr(CroppingAligner, "align", count_crop)
    padding_calls.clear()
    supplied_inputs.clear()
    prepared, failures = e3.run(argparse.Namespace(**(vars(args) | {"padding_cache_mib": None})))
    assert failures == 0
    assert len(padding_calls) == len(cropping_calls) == 1
    assert detect.call_count == 3
    for left, right in zip(original_inputs, supplied_inputs, strict=True):
        np.testing.assert_array_equal(left, right)
    assert metrics(original) == metrics(prepared)
    assert (prepared / "preparation_profile.csv").is_file()
    assert not list((prepared / "prepared_rgb").iterdir())

    (tmp_path / "two.png").touch()
    (tmp_path / "two-alpha.png").touch()
    manifest.write_text("id,image,matte\none,one.png,alpha.png\ntwo,two.png,two-alpha.png\n")
    args = argparse.Namespace(**(vars(args) | {"padding_cache_mib": None, "limit": 2,
                                              "image_id": None, "queue_size": 2}))
    run_method = e3.run_photo_method
    events = []

    def stop_after_first(index, sample, overall, count, method, *parameters, **options):
        events.append((sample[0], method))
        if len(events) == 2:
            raise KeyboardInterrupt()
        return run_method(index, sample, overall, count, method, *parameters, **options)

    monkeypatch.setattr(e3, "run_photo_method", stop_after_first)
    new_run = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        e3.run(argparse.Namespace(**vars(args), run_dir=new_run))
    assert len(list((new_run / "prepared_rgb").glob("*.json"))) == 2

    def record(index, sample, overall, count, method, *parameters, **options):
        events.append((sample[0], method))
        return run_method(index, sample, overall, count, method, *parameters, **options)

    events.clear()
    padding_calls.clear()
    monkeypatch.setattr(e3, "run_photo_method", record)
    output, failures = e3.run(argparse.Namespace(**(vars(args) | {"resume": new_run})))
    assert (output, failures) == (new_run, 0)
    assert events == [("one", "mbs"), ("two", "grabcut"), ("two", "mbs")]
    assert not padding_calls
    assert not list((new_run / "prepared_rgb").iterdir())



@pytest.mark.parametrize("box", [(3.25, 4.5, 8, 9), (20.5, 16.75, 10, 12), (12, 12, 8, 8)])
def test_padding_bands_restore_exact_pixels_and_respect_budget(monkeypatch, box):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    cache_cls = importlib.import_module("_e3_profile").PaddingCache
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)

    def detect(_):
        return FaceDetectionResult((box,), box, 0, 0, "ok")

    geometry, aligned = prepare_geometry(image, detect, ALIGNERS)
    shape = geometry["conditions"]["C1"]
    cache = cache_cls(image.nbytes)
    cache.retain("photo", aligned["C1"], shape)
    np.testing.assert_array_equal(cache.restore("photo", image, shape), aligned["C1"])
    assert cache.used_bytes < image.nbytes
    if cache.used_bytes:
        small = cache_cls(cache.used_bytes - 1)
        small.retain("photo", aligned["C1"], shape)
        assert small.restore("photo", image, shape) is None


def test_prefill_only_once_and_release_one_slot_per_photo(monkeypatch):
    from collections import deque

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    pipeline = importlib.import_module("_e3_pipeline")
    outstanding, events = deque(), []

    class Sender:
        def send(self, item):
            outstanding.append(item)
            events.append(("send", item))

    class Receiver:
        def recv(self):
            item = outstanding.popleft()
            events.append(("receive", item))
            return "photo", item

    iterator = pipeline.prepared_window(range(14), 10, Sender(), Receiver())
    assert next(iterator) == 0
    assert events == [("send", i) for i in range(10)] + [("receive", i) for i in range(10)]
    assert next(iterator) == 1 and events[-1] == ("send", 10)
    assert list(iterator) == list(range(2, 14))
    assert not outstanding


def test_preparation_worker_runs_in_a_different_process(monkeypatch, tmp_path):
    import os

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    executor = importlib.import_module("run_e3")
    settings = dict(detector="yunet", threads=1, methods_path=tmp_path / "missing.yaml",
                    dataset_root=tmp_path, dataset="ppm100", profile=False)
    with executor.preparation_process(
        executor.prepare_worker, settings, ALIGNERS, tmp_path / "prepared",
    ) as (sender, receiver):
        kind, (_, _, error, runtime) = executor.receive(receiver)
        assert kind == "detector" and error and runtime["pid"] != os.getpid()
        job = (1, ("id", "missing.jpg", ""))
        result, = executor.prepared_window([job], 10, sender, receiver)
        assert result[0] == job and result[1] is None and result[2]
