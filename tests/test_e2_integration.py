"""Verify numeric E2 integration without datasets or model downloads."""

import argparse
import csv
import importlib
import runpy
import json
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.evaluation.e2 import Configuration, evaluate_image
from face_processing_benchmark.evaluation.segmentation_metrics import evaluate_alpha_segmentation
from face_processing_benchmark.methods.segmentation.classical import refinement

ROOT = Path(__file__).resolve().parents[1]
MASK = np.array([[0, 1], [1, 0]], dtype=np.uint8)
ALPHA = np.array([[0, 0.75], [1, 0.25]], dtype=np.float32)
RGB = np.zeros((2, 2, 3), dtype=np.uint8)


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_e2")


def test_evaluation_uses_same_geometry_and_loads_reference_after_refinement():
    initial = PersonSegmentationResult(MASK, "ok", 1.0)
    segmenter = Mock()
    segmenter.segment.return_value = initial
    events = []

    def refine(image, result, *, measure):
        assert image is RGB
        assert result is initial
        with measure("trimap"):
            events.append("trimap")
        with measure("refinement"):
            events.append("refinement")
        return SimpleNamespace(
            status="ok", alpha=ALPHA, trimap=None, matting=None,
            failure_stage=None, error_reason=None,
        )

    def reference():
        assert events == ["trimap", "refinement"]
        events.append("reference")
        return ALPHA

    rows = list(evaluate_image(
        RGB, reference, segmenter=segmenter, refiner=SimpleNamespace(refine=refine),
        configurations=(
            Configuration("base", "grabcut", False, "binary_mask"),
            Configuration("refined", "grabcut", True, "alpha"),
        ),
        threshold=0.5, boundary_tolerance_px=2,
    ))

    segmenter.segment.assert_called_once()
    assert events.count("reference") == 1
    expected = evaluate_alpha_segmentation(MASK, ALPHA, threshold=0.5, boundary_tolerance_px=2)
    assert all(rows[0][metric] == value for metric, value in expected.items())
    assert rows[1]["sad"] == 0
    assert rows[1]["total_ms"] >= rows[0]["base_ms"]
    assert rows[1]["trimap_ms"] is not None and rows[1]["refinement_ms"] is not None


@pytest.mark.parametrize("failure", ["geometry", "dtype", "range", "reference", "model"])
def test_output_contract_and_failures(failure):
    mask = {
        "geometry": np.zeros((1, 1), dtype=np.float32),
        "dtype": MASK,
        "range": np.full(ALPHA.shape, np.nan, dtype=np.float32),
    }.get(failure, ALPHA)
    segmenter = Mock()
    segmenter.segment.return_value = PersonSegmentationResult(mask, "ok", 1.0)
    reference = Mock(return_value=ALPHA)
    if failure == "model":
        segmenter.segment.side_effect = RuntimeError("Inference failed")
    if failure == "reference":
        reference.side_effect = OSError("Reference missing")

    row, = evaluate_image(
        RGB, reference, segmenter=segmenter, refiner=None,
        configurations=(Configuration("modnet", "modnet", False, "alpha"),),
        threshold=0.5, boundary_tolerance_px=2,
    )

    assert row["status"] == "error"
    assert row["failure_stage"] == {
        "geometry": "output", "dtype": "output", "range": "evaluation",
        "reference": "reference", "model": "segmentation",
    }[failure]
    assert "iou" not in row
    if failure in ("geometry", "dtype", "model"):
        reference.assert_not_called()


def test_numeric_cli_integrates_six_configurations_and_loads_sequentially(
    cli, tmp_path, monkeypatch, capsys
):
    experiment = yaml.safe_load(cli.DEFAULT_CONFIG.read_text())
    manifest = tmp_path / "samples.csv"
    manifest.write_text("id,image,matte\nsample,image.png,matte.png\n")
    experiment["modes"]["technical_validation"]["manifest"] = str(manifest)
    config_path = tmp_path / "e2.yaml"
    config_path.write_text(yaml.safe_dump(experiment, sort_keys=False))
    calls = []
    active = []

    @dataclass(frozen=True)
    class FakeConfig:
        name: str

    class FakeSegmenter:
        def __init__(self, config):
            assert all(ref() is None for ref in active)
            active.append(weakref.ref(self))
            self.name = config.name

        def segment(self, image):
            assert image is RGB
            calls.append(self.name)
            mask = MASK if self.name in ("grabcut", "mbs") else ALPHA
            return PersonSegmentationResult(mask, "ok", 1.0)

    class FakeMatting:
        def __init__(self, config):
            calls.append("load_solver")

        def refine(self, image, trimap):
            raise AssertionError("The synthetic mask cannot supply all three trimap labels")

    monkeypatch.setattr(refinement, "ClosedFormMattingSegmenter", FakeMatting)
    monkeypatch.setattr(cli, "method_definition", lambda name, *_: cli.Method(
        FakeConfig(name), FakeSegmenter
    ))
    monkeypatch.setattr(cli, "raw_file", lambda root, dataset, value: Path(value))
    image_loader = Mock(return_value=RGB)
    reference_loader = Mock(return_value=ALPHA)
    monkeypatch.setattr(cli, "read_rgb", image_loader)
    monkeypatch.setattr(cli, "read_reference", reference_loader)
    monkeypatch.setattr(cli.cv2, "imwrite", Mock(side_effect=AssertionError("Visual output")))


    def mock_workers(target, jobs, store, log, register_refiner, **kwargs):
        first = next(iter(jobs.values()))
        refiner, error, elapsed, params = cli.load_refiner(
            first[0], {job[1]: job[2] for job in jobs.values()}, first[4], log,
        )
        register_refiner(error, elapsed, params)
        for job in jobs.values():
            cli.run_group(job, refiner, error, log, store)

    monkeypatch.setattr(cli, "run_method_workers", mock_workers)

    output, failures = cli.run(argparse.Namespace(
        config=config_path, output_root=tmp_path / "results", mode="technical_validation",
        image_id="sample", limit=None, configuration=[], log_level="DEBUG",
    ))

    with (output / "per_image.csv").open(newline="") as stream:
        rows = {row["configuration_id"]: row for row in csv.DictReader(stream)}
    with (output / "paired_deltas.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    summary = json.loads((output / "summary.json").read_text())
    assert set(rows) == set(experiment["configurations"])
    assert len(pairs) == failures == 2
    assert summary["closed_form_matting_load_ms"] >= 0
    assert calls == ["load_solver", "grabcut", "mbs", "modnet", "birefnet_portrait"]
    assert image_loader.call_count == reference_loader.call_count == 4
    for method in ("grabcut", "mbs"):
        refined = rows[f"{method}_closed_form_matting"]
        assert rows[method]["shared_mask_id"] == refined["shared_mask_id"]
        assert rows[method]["status"] == "ok"
        assert refined["failure_stage"] == "trimap"
    assert rows["modnet"]["mse"] == rows["birefnet_portrait"]["mse"] == "0.0"
    assert {path.name for path in output.iterdir()} == {
        "config.json", "summary.json", "run_manifest.json", "per_image.csv", "paired_deltas.csv",
        "execution.log", "progress.sqlite3",
    }

    terminal = capsys.readouterr().err
    log = (output / "execution.log").read_text()
    for messages in (terminal, log):
        assert "Starting experiment | 1 images | 6 configurations" in messages
        assert "[3/4] [1/1] image.png (sample) | MODNet | Original | OK" in messages
        assert "[1/1] image.png (sample) | GrabCut + Closed-Form Matting | Original | START" in messages
        assert "Original | ERROR" in messages
        assert "Completed | 6/6 configurations | 2 failures" in messages


def test_existing_validation_entrypoints_still_import(cli):
    for name in (
        "test_grabcut", "test_mbs", "compare_classical_matting", "test_modnet", "test_birefnet",
    ):
        assert callable(runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))["main"])


def test_paired_metrics_reuse_reference_distance_without_changing_values(monkeypatch):
    from face_processing_benchmark.evaluation import segmentation_metrics as metrics
    from face_processing_benchmark.evaluation.e2 import score_predictions

    reference = np.zeros((24, 24), dtype=np.float32)
    reference[6:19, 4:18] = 1
    binary = np.roll(reference, 1, axis=0).astype(np.uint8)
    refined = np.roll(reference, 2, axis=1) * np.float32(0.8)
    kwargs = {"threshold": 0.5, "boundary_tolerance_px": 2.0}
    expected = [metrics.evaluate_alpha_segmentation(mask, reference, **kwargs)
                for mask in (binary, refined)]
    distance = metrics._edge_distance
    calls = []

    def count(edge):
        calls.append(1)
        return distance(edge)

    monkeypatch.setattr(metrics, "_edge_distance", count)
    result = list(score_predictions([({}, binary), ({}, refined)], lambda: reference,
                                    reference.shape, 0.5, 2.0))
    assert result == expected
    assert len(calls) == 3


def synthetic_classical_worker(connection, method, ready):
    from _e2_parallel import RemoteStore
    import os
    import time

    store = RemoteStore(connection)
    store.set(method, os.getpid())
    deadline = time.monotonic() + 5
    while store.get(ready) is None:
        if time.monotonic() >= deadline:
            connection.send(("error", "The two workers did not overlap"))
            return
        time.sleep(0.02)
    store.save(method, "photo", 1, [{"status": "ok"}])
    connection.send(("done", (1, 0)))
    connection.close()


def test_parallel_classics_use_two_processes_and_parent_journal(cli, tmp_path):
    from types import SimpleNamespace
    import os

    from _e2_results import journal

    log = SimpleNamespace(logger=Mock(), completed=0, failures=0, active=None)
    with journal(tmp_path, {}, resume=False) as store:
        cli.run_method_workers(synthetic_classical_worker, {
            "grabcut": ("grabcut", "mbs"), "mbs": ("mbs", "grabcut"),
        }, store, log, Mock(), slots=2)
        assert len({os.getpid(), store.get("grabcut"), store.get("mbs")}) == 3
        assert store.done("grabcut") == store.done("mbs") == {("photo", 1)}
    assert log.completed == 2


def test_real_classical_workers_write_synthetic_quality_rows(cli, tmp_path):
    from types import SimpleNamespace

    import cv2
    from _e2_results import journal

    pytest.importorskip("dlib")
    registry_path = ROOT / "configs/methods.yaml"
    registry = cli.load_yaml(registry_path, "methods")
    raw = tmp_path / "ppm100/raw"
    raw.mkdir(parents=True)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[16:48, 16:48] = (255, 128, 64)
    assert cv2.imwrite(str(raw / "image.png"), image)
    assert cv2.imwrite(str(raw / "matte.png"), image[..., 0])
    samples = [(f"photo-{index}", "ppm100/raw/image.png", "ppm100/raw/matte.png")
               for index in range(3)]
    log = SimpleNamespace(logger=Mock(), completed=0, failures=0, active=None)
    args = argparse.Namespace(log_level="INFO", scenario="E2-S1", threads=2)
    configs = {name: (cli.Configuration(name, name, False, "binary_mask"),)
               for name in ("grabcut", "mbs")}
    jobs = {name: (args, name, group, registry, registry_path, 42, samples, "ppm100",
                   tmp_path, 0.5, {}, None, set(), None, index * len(samples), 2 * len(samples))
            for index, (name, group) in enumerate(configs.items())}
    with journal(tmp_path, {}, resume=False) as store:
        cli.run_method_workers(cli.method_worker, jobs, store, log, Mock(), slots=2)
        results = [row for batch in store.batches() for row in batch]
        assert len(results) == 6
        assert {row["configuration_id"] for row in results} == configs.keys()
        assert len({row["iou"] for row in results if row["configuration_id"] == "grabcut"}) == 1
        assert all(row["status"] == "ok" and "iou" in row for row in results)
        assert all(store.get(f"method:{name}")["signature"]["opencv_threads"] == 1 for name in configs)


def synthetic_staggered_worker(connection, name, wait_for):
    import time
    from _e2_parallel import RemoteStore

    store = RemoteStore(connection)
    store.set(f"{name}:started", True)
    deadline = time.monotonic() + 8
    while wait_for and not store.get(wait_for):
        if time.monotonic() >= deadline:
            connection.send(("error", f"Missing {wait_for}"))
            return
        time.sleep(0.02)
    store.set(f"{name}:finished", True)
    connection.send(("done", (0, 0)))
    connection.close()


@pytest.mark.parametrize("slots", [2, 3])
def test_birefnet_waits_for_all_other_workers(cli, tmp_path, slots):
    from types import SimpleNamespace
    from _e2_results import journal

    log = SimpleNamespace(logger=Mock(), completed=0, failures=0, active=None)
    with journal(tmp_path, {}, resume=False) as store:
        def check_worker_start(_message, name, _pid):
            if name == "birefnet_portrait":
                assert all(store.get(f"{other}:finished") for other in ("grabcut", "mbs", "modnet"))
            if name == "modnet" and slots == 3:
                assert not store.get("mbs:finished")

        log.logger.info.side_effect = check_worker_start
        cli.run_method_workers(synthetic_staggered_worker, {
            "grabcut": ("grabcut", "modnet:started"),
            "mbs": ("mbs", "modnet:started" if slots == 3 else "grabcut:started"),
            "modnet": ("modnet", "mbs:finished"),
            "birefnet_portrait": ("birefnet_portrait", None),
        }, store, log, Mock(), slots=slots)
        assert store.get("birefnet_portrait:finished")


def test_low_ram_drains_active_method_before_starting_another(cli, tmp_path):
    from types import SimpleNamespace
    from _e2_results import journal

    log = SimpleNamespace(logger=Mock(), completed=0, failures=0, active=None)
    with journal(tmp_path, {}, resume=False) as store:
        def check_worker_start(_message, name, _pid):
            if name == "mbs":
                assert store.get("grabcut:finished")

        log.logger.info.side_effect = check_worker_start
        cli.run_method_workers(synthetic_staggered_worker, {
            "grabcut": ("grabcut", None),
            "mbs": ("mbs", None),
        }, store, log, Mock(), slots=2, can_overlap=lambda: False)
        assert store.get("mbs:finished")


def test_only_grabcut_parallelizes_photos_and_warms_up_once(cli):
    from collections import Counter
    from threading import Barrier

    args = argparse.Namespace(scenario="E2-S3", threads=2)
    performance = {"threads": 2, "warmups": 2}
    assert [cli.configured_photo_workers(args, name, performance)
            for name in ("grabcut", "mbs", "modnet", "birefnet_portrait")] == [2, 1, 1, 1]
    assert cli.configured_photo_workers(argparse.Namespace(scenario="E2-S2"), "grabcut", performance) == 1
    barrier = Barrier(2)
    overhead = Counter()

    def evaluate(index, sample, execution, counters):
        if index > 1:
            assert execution["warmups"] == 0
            barrier.wait(timeout=5)
        else:
            assert execution["warmups"] == 2
        counters["photos"] += 1
        yield index, sample

    assert list(cli.concurrent_image_records(2, evaluate, iter(enumerate("abc", 1)),
                                             performance, overhead)) == list(enumerate("abc", 1))
    assert overhead["photos"] == 3
