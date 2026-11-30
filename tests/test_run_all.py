"""Test benchmark orchestration with simulated child processes."""

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_all")


def options(tmp_path, **changes):
    return argparse.Namespace(**{
        "mode": "test", "output_root": tmp_path, "resume": None, "experiments": None,
        "e2_scenarios": None, "log_level": "ERROR", "retain_c0_alpha": None,
        "detector": "yunet", "e2_run": None,
        "reuse_e2": None, "warmup": 2, "repetitions": None, "threads": 1, **changes,
    })


@pytest.mark.parametrize(("mode", "disables_export"), [
    ("test", False), ("ppm100", True), ("ppm500", True),
])
def test_e1_image_export_by_mode(cli, tmp_path, mode, disables_export):
    command = cli.stage_command(
        "e1", ROOT / "scripts/run_e1.py", options(tmp_path, mode=mode), {}, {}, tmp_path / "e1",
    )
    assert ("--no-export-images" in command) == disables_export


@pytest.mark.parametrize(("mode", "submode", "dataset", "count", "lfw_count"), [
    ("test", "technical_validation", "ppm100", 20, 20),
    ("ppm100", "full_development", "ppm100", 100, 1000),
    ("ppm500", "final_evaluation", "p3m500np", 500, 1000),
])
def test_mode_resolution_uses_lfw_and_expected_segmentation_manifest(
    cli, monkeypatch, tmp_path, mode, submode, dataset, count, lfw_count,
):
    manifest = tmp_path / "manifest.csv"
    lfw_manifest = tmp_path / "lfw.csv"
    manifest.write_text("test")
    lfw_manifest.write_text("LFW")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("test")
    selected = {f"l{i}": [{"image": f"lfw/{i}.jpg"}] for i in range(lfw_count)}
    common = {"paths": {"datasets_root": str(tmp_path)}}
    monkeypatch.setattr(cli, "selection", lambda *_: (
        {"method_ids": ["yunet"]}, {"common": config_file}, common, selected, lfw_manifest, None,
    ))
    e2 = {
        "config_files": {name: name for name in ("common", "datasets", "methods")},
        "modes": {submode: {"dataset_id": dataset, "manifest": str(manifest)}},
    }
    monkeypatch.setattr(cli, "E2_CONFIG", config_file)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    for name in e2["config_files"]:
        (tmp_path / name).write_text("")
    data = {
        "experiment": e2, "common": common, "methods": {"methods": {}},
        "datasets": {"datasets": {dataset: {"manifest": str(manifest)}}},
    }
    monkeypatch.setattr(cli, "load_yaml", lambda _path, kind: data[kind])
    monkeypatch.setattr(cli, "select_configurations", lambda *_: {"grabcut": [
        SimpleNamespace(identifier="grabcut"),
    ]})
    monkeypatch.setattr(cli, "read_samples", lambda _: [
        (str(i), f"{dataset}/image/{i}", f"{dataset}/matte/{i}") for i in range(count)
    ])
    monkeypatch.setattr(cli, "input_identity", lambda *_: "input snapshot")
    specs = cli.resolve_inputs(mode, ("e1", "e2", "e3"))
    assert specs["e1"]["dataset"] == "lfw" and len(specs["e1"]["image_ids"]) == lfw_count
    assert specs["segmentation"]["dataset"] == dataset
    assert len(specs["segmentation"]["image_ids"]) == count
    assert specs["segmentation"]["mode"] == submode


@pytest.fixture
def simulated(cli, monkeypatch):
    specs = {
        "e1": {"dataset": "lfw", "image_ids": ["l1"], "configurations": ["yunet"]},
        "segmentation": {
            "dataset": "ppm100", "mode": "technical_validation",
            "image_ids": ["p1"], "configurations": ["grabcut"],
        },
    }
    monkeypatch.setattr(cli, "resolve_inputs", lambda *_: specs)
    monkeypatch.setattr(cli, "environment", lambda _: {"machine": "test"})
    monkeypatch.setattr(cli, "capture", lambda _root, experiments, inputs, runtime, **_: {
        "experiments": list(experiments), "inputs": inputs, "environment": runtime,
    })
    def inspect(_stage, path, _spec):
        if not (path / "summary.json").is_file():
            raise ValueError("partial")
        return 1, 0

    monkeypatch.setattr(cli, "inspect_results", inspect)
    calls = []

    def launch(command, **_):
        path = Path(command[-1])
        path.mkdir(exist_ok=True)
        calls.append((Path(command[2]).name, path.name, command[3:]))
        (path / "progress.sqlite3").touch()
        (path / "summary.json").write_text("{}")
        (path / "config.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.ChildProcesses, "run", lambda _, command, *args: launch(command).returncode)
    return calls, launch


def test_order_arguments_manifest_and_resume(cli, simulated, tmp_path, monkeypatch):
    calls, launch = simulated

    def interrupt_e3(command, **kwargs):
        result = launch(command, **kwargs)
        if Path(command[-1]).name == "e3":
            (Path(command[-1]) / "summary.json").unlink()
            return SimpleNamespace(returncode=130)
        return result

    monkeypatch.setattr(cli.ChildProcesses, "run", lambda _, command, *args: interrupt_e3(command).returncode)
    assert cli.run(options(tmp_path)) == 130
    output, = (tmp_path / "test").iterdir()
    state = cli.read_json(output / "manifest.json")
    assert state["stages"]["e1"]["status"] == "completed"
    assert state["stages"]["e3"]["status"] == "interrupted"
    commands = {stage: command for _, stage, command in calls}
    assert set(commands) == {"e1", "e2-s3", "e3"}
    assert "--technical" in commands["e1"]
    assert ["--warmup", "2"] == commands["e2-s3"][commands["e2-s3"].index("--warmup"):][:2]
    monkeypatch.setattr(cli.ChildProcesses, "run", lambda _, command, *args: launch(command).returncode)
    assert cli.run(options(tmp_path, resume="latest", detector=None)) == 0
    assert [stage for _, stage, _ in calls].count("e3") == 2
    assert len(calls) == 4
    assert "--resume" in calls[-1][2] and "--detector" in calls[-1][2]
    assert cli.read_json(output / "summary.json")["status"] == "completed"


def test_partial_selection_and_external_reuse(cli, simulated, tmp_path, monkeypatch):
    calls, _ = simulated
    external = tmp_path / "external"
    external.mkdir()
    (external / "summary.json").write_text("{}")
    (external / "config.json").write_text("{}")
    verified = Mock()
    monkeypatch.setattr(cli, "check_external_e2", verified)
    assert cli.run(options(tmp_path, experiments=["e2"], e2_scenarios=["E2-S1"], reuse_e2=external)) == 0
    verified.assert_called_once()
    assert calls == []
    output, = (tmp_path / "test").iterdir()
    assert cli.read_json(output / "manifest.json")["stages"]["e2-s1"]["status"] == "reused"


def test_e3_uses_default_detector_without_e2_alpha(cli, simulated, tmp_path):
    calls, _ = simulated
    assert cli.run(options(tmp_path, experiments=["e3"], detector=None)) == 0
    _, stage, command = calls[0]
    assert stage == "e3"
    assert "--detector" not in command and "--e2-run" not in command


def test_detector_override_is_forwarded_only_to_e3(cli, simulated, tmp_path):
    calls, _ = simulated
    assert cli.run(options(tmp_path, experiments=["e1", "e3"], detector="scrfd")) == 0
    commands = {stage: command for _, stage, command in calls}
    assert "--detector" not in commands["e1"]
    command = commands["e3"]
    index = command.index("--detector")
    assert command[index + 1] == "scrfd"


def test_dashboard_tracks_stage_progress_colors_and_time(cli, monkeypatch):
    state = {
        "status": "running", "elapsed_seconds": 10,
        "stages": {
            "e1": {"status": "completed", "progress_index": 80, "progress_total": 80,
                   "elapsed_seconds": 114},
            "e2-s1": {"status": "running", "progress_total": 80},
            "e3": {"status": "pending", "progress_total": 80},
        },
    }
    log = SimpleNamespace(logger=Mock(), elapsed=311)
    dashboard = cli.BenchmarkDashboard(state, log)
    dashboard.active_stages["e2-s1"] = 100
    monkeypatch.setattr(cli, "perf_counter", lambda: 307)
    dashboard.relay("INFO [E2] [23/80] [03/20] portrait.jpg | START\n", state["stages"]["e2-s1"])
    assert "\x1b[1m[ALL] 00:05:21\x1b[0m" in dashboard()
    assert "\x1b[32m[E1] [80/80] 00:01:54\x1b[0m" in dashboard()
    assert "\x1b[33m[E2] [23/80] 00:03:27\x1b[0m" in dashboard()
    assert dashboard().endswith("[E3] 00:00:00")


def test_executor_signal_exit_is_propagated(cli, simulated, tmp_path, monkeypatch):
    calls, launch = simulated

    def killed(command, **kwargs):
        launch(command, **kwargs)
        return SimpleNamespace(returncode=-9)

    monkeypatch.setattr(cli.ChildProcesses, "run", lambda _, command, *args: killed(command).returncode)
    assert cli.run(options(tmp_path)) == 137
    output, = (tmp_path / "test").iterdir()
    state = cli.read_json(output / "summary.json")
    assert state["stages"]["e1"]["status"] == "failed"
    assert state["stages"]["e2-s3"]["status"] == "failed"
    assert state["stages"]["e3"]["status"] == "pending"
    assert len(calls) == 2


def test_e3_starts_after_e2_even_while_e1_is_running(cli, simulated, tmp_path, monkeypatch):
    from threading import Event

    _, launch = simulated
    e1_started = Event()
    e3_started = Event()
    finished_e2 = Event()

    def run_child(_, command, dashboard, entry):
        stage = Path(command[-1]).name
        if stage == "e1":
            e1_started.set()
            assert e3_started.wait(timeout=5), "E3 waited for E1"
        elif stage == "e2-s3":
            assert e1_started.wait(timeout=5), "E1 and E2 did not overlap"
        elif stage == "e3":
            assert finished_e2.is_set(), "E3 launched before E2 finished"
            e3_started.set()
        result = launch(command).returncode
        if stage == "e2-s3":
            finished_e2.set()
        return result

    monkeypatch.setattr(cli.ChildProcesses, "run", run_child)
    assert cli.run(options(tmp_path)) == 0


def test_e1_failure_does_not_block_e2_or_e3(cli, simulated, tmp_path, monkeypatch):
    calls, launch = simulated

    def run_child(_, command, dashboard, entry):
        result = launch(command)
        return 2 if Path(command[-1]).name == "e1" else result.returncode

    monkeypatch.setattr(cli.ChildProcesses, "run", run_child)
    assert cli.run(options(tmp_path)) == 2
    assert {stage for _, stage, _ in calls} == {"e1", "e2-s3", "e3"}
