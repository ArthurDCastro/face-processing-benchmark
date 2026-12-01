#!/usr/bin/env python3
"""Orchestrate the numeric E1, E2 and E3 benchmark executors."""

import argparse
import csv
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from time import perf_counter

if __name__ == "__main__":
    from _benchmark_threads import configure_native_cpu

    configure_native_cpu()

import yaml
from _benchmark_threads import THREAD_VARIABLES
from _e2_environment import environment, input_identity
from _run_manifest import capture
from _e2_results import fingerprint, sha256, write_json
from create_test_samples import read_samples, unique_candidates
from run_e1 import DEFAULT_CONFIG as E1_CONFIG
from run_e1 import selection
from run_e2 import DEFAULT_CONFIG as E2_CONFIG
from run_e2 import ROOT, load_yaml, modnet_source_identity, select_configurations
from run_e3 import DEFAULT_CONFIG as E3_CONFIG
from run_e3 import DETECTORS
from validate_e2_results import validate

from face_processing_benchmark.evaluation.run_logging import (
    LEVELS, PROGRESS_PREFIX, TerminalProgress, clock_time, counter, experiment_logging,
)

ORDER = ("e1", "e2", "e3")
SCENARIOS = ("E2-S1", "E2-S2", "E2-S3")
MODES = {
    "test": ("technical_validation", "ppm100", 20),
    "ppm100": ("full_development", "ppm100", 100),
    "ppm500": ("final_evaluation", "p3m500np", 500),
}
DONE = {"completed", "completed_with_failures", "reused"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_inputs(mode, experiments):
    selected = {}
    if "e1" in experiments:
        config, paths, common, images, manifest, technical = selection(E1_CONFIG, mode == "test")
        dataset_root = ROOT / common["paths"]["datasets_root"]
        rows = [(image_id, variants[0]["image"]) for image_id, variants in images.items()]
        selected["e1"] = {
            "dataset": "lfw", "image_ids": list(images), "manifest": str(manifest),
            "manifest_sha256": sha256(manifest), "technical_sha256": sha256(technical) if technical else None,
            "inputs_sha256": input_identity(rows, dataset_root, "lfw"),
            "configurations": config["method_ids"], "strategies": ["cropping"],
            "expected_rows": sum(map(len, images.values())) * len(config["method_ids"]),
            "configuration_sha256": {name: sha256(path) for name, path in paths.items()},
        }

    if set(experiments) & {"e2", "e3"}:
        protocol_mode, dataset, count = MODES[mode]
        e2 = load_yaml(E2_CONFIG, "experiment")
        paths = {name: ROOT / path for name, path in e2["config_files"].items()}
        common = load_yaml(paths["common"], "common")
        datasets = load_yaml(paths["datasets"], "datasets")["datasets"]
        registry = load_yaml(paths["methods"], "methods")["methods"]
        spec = e2["modes"][protocol_mode]
        if spec["dataset_id"] != dataset:
            raise ValueError(f"Unexpected dataset for {protocol_mode}")
        manifest = ROOT / spec.get("manifest", datasets[dataset]["manifest"])
        samples = read_samples(manifest)
        if (
            len(samples) != count or len(unique_candidates(samples)) != count
            or any(not image.strip() or not matte.strip() for _, image, matte in samples)
            or {Path(image) for _, image, _ in samples} & {Path(matte) for _, _, matte in samples}
        ):
            raise ValueError(f"{manifest}: expected {count} distinct image/reference pairs")
        groups = select_configurations(e2, [])
        configs = [cfg.identifier for configurations in groups.values() for cfg in configurations]
        dataset_root = ROOT / common["paths"]["datasets_root"]
        selected["segmentation"] = {
            "dataset": dataset, "mode": protocol_mode, "image_ids": [row[0] for row in samples],
            "manifest": str(manifest), "manifest_sha256": sha256(manifest),
            "inputs_sha256": input_identity(samples, dataset_root, dataset),
            "configurations": configs,
            "configuration_sha256": {
                **{name: sha256(path) for name, path in paths.items()},
                "e2": sha256(E2_CONFIG),
                **{name: sha256(ROOT / registry[name]["config_file"])
                   for name in groups.keys() & {"modnet", "birefnet_portrait"}},
            },
        }
    return selected


def stage_plan(experiments, scenarios):
    return [
        *([("e1", "run_e1.py")] if "e1" in experiments else []),
        *((scenario.lower(), "run_e2.py") for scenario in scenarios if "e2" in experiments),
        *([("e3", "run_e3.py")] if "e3" in experiments else []),
    ]


def baseline_ready(path, inputs):
    path = Path(path)
    cfg = read_json(path / "config.json")
    if not cfg.get("retain_c0_alpha"):
        return False
    files = cfg["output_files"]
    with (path / files.get("quality", files["results"])).open(newline="", encoding="utf-8") as stream:
        keys = {(row["image_id"], row["configuration_id"]) for row in csv.DictReader(stream)
                if row["status"] == "error" or row.get("alpha_sha256")}
    return all((image, cfg_id) in keys for image in inputs["image_ids"]
               for cfg_id in inputs["configurations"])


def check_external_e2(path, inputs, current_environment):
    _, _, _, failures = validate(path)
    config = read_json(path / "config.json")
    current_environment = {**current_environment, "thread_environment": dict.fromkeys(THREAD_VARIABLES, "1")}
    expected = {
        "scenario": "E2-S1", "mode": inputs["mode"], "dataset": inputs["dataset"],
        "image_ids": inputs["image_ids"], "manifest_sha256": inputs["manifest_sha256"],
        "environment": current_environment, "input_metadata_sha256": inputs["inputs_sha256"],
    }
    if failures or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("External E2-S1 results have failures or incompatible inputs/environment")
    if set(config["configurations"]) != set(inputs["configurations"]):
        raise ValueError("External E2-S1 configuration selection differs")
    experiment = load_yaml(E2_CONFIG, "experiment")
    expected_hashes = {
        key: fingerprint((ROOT / value).read_text())
        for key, value in experiment["config_files"].items()
    }
    expected_hashes["experiment"] = fingerprint(experiment)
    methods = load_yaml(ROOT / experiment["config_files"]["methods"], "methods")["methods"]
    summary = read_json(path / config["output_files"]["summary"])
    for method in set(inputs["configurations"]) & {"modnet", "birefnet_portrait"}:
        method_path = ROOT / methods[method]["config_file"]
        expected_hashes[method] = fingerprint(method_path.read_text())
        saved = summary["method_loads"][method]["signature"]["checkpoint_sha256"]
        if method == "modnet":
            params = load_yaml(method_path, "method")["parameters"]
            weights = ROOT / params["weights_path"]
            if config.get("modnet_source_sha256") != modnet_source_identity(method_path):
                raise ValueError("External E2-S1 MODNet source differs")
        else:
            from face_processing_benchmark.methods.segmentation.deep_learning.birefnet import (
                BiRefNetConfig,
                checkpoint_snapshot,
            )

            params = BiRefNetConfig.from_yaml(method_path, root=ROOT)
            weights = checkpoint_snapshot(params, download=False) / "model.safetensors"
        if not saved or sha256(weights) != saved:
            raise ValueError(f"External E2-S1 checkpoint differs for {method}")
    if config["config_files_sha256"] != expected_hashes:
        raise ValueError("External E2-S1 effective configuration changed")


def inspect_results(stage, path, inputs):
    summary = read_json(path / "summary.json")
    config = read_json(path / "config.json")
    if stage.startswith("e2-"):
        images, configurations, rows, failures = validate(path)
        expected = {
            "image_ids": inputs["image_ids"], "manifest_sha256": inputs["manifest_sha256"],
            "dataset": inputs["dataset"], "scenario": stage.upper(),
        }
        if (
            images != len(inputs["image_ids"]) or configurations != len(inputs["configurations"])
            or set(config["configurations"]) != set(inputs["configurations"])
            or any(config[key] != value for key, value in expected.items())
        ):
            raise ValueError("E2 output does not match orchestration")
        return rows, failures
    if stage == "e1":
        fields = ("sample_id", "detector", "strategy")
        filename, planned = "per_image.csv", inputs["expected_rows"]
        image_ids = config["images"]
    else:
        fields = ("image_id", "configuration_id", "condition")
        filename = "per_image_condition.csv"
        planned = len(inputs["image_ids"]) * len(inputs["configurations"]) * 2
        image_ids = config["image_ids"]
    if image_ids != inputs["image_ids"] or config["manifest_sha256"] != inputs["manifest_sha256"]:
        raise ValueError(f"{stage.upper()} output uses a different sample")
    with (path / filename).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    keys = {tuple(row[field] for field in fields) for row in rows}
    if (
        len(rows) != len(keys) or len(keys) != planned
        or summary["recorded_rows"] != planned or summary["expected_rows"] != planned
        or {row["image_id"] for row in rows} != set(image_ids)
        or any(None in row or None in row.values() for row in rows)
    ):
        raise ValueError(f"{stage.upper()} output is incomplete or has duplicate rows")
    if stage == "e3":
        if {row["condition"] for row in rows} != {"C0", "C2"} or set(config["configurations"]) != set(inputs["configurations"]):
            raise ValueError("E3 output has unexpected conditions/configurations")
    return len(rows), sum(row["status"] == "error" for row in rows)


def e3_options(args, inputs, state):
    options = ["--detector", args.detector] if args.detector else []
    if args.e2_run:
        return [*options, "--e2-run", str(args.e2_run.resolve())]
    source = (state["stages"].get("e2-s3", {}).get("result_dir")
              or state["stages"].get("e2-s1", {}).get("result_dir"))
    if source and baseline_ready(source, inputs):
        options.extend(("--e2-run", str(Path(source).resolve())))
    elif args.mode == "ppm500":
        raise ValueError("Final E3 requires a complete E2-S1 baseline ledger")
    return options


def stage_command(stage, script, args, inputs, state, output, saved_options=None):
    common = ["--log-level", args.log_level]
    if stage == "e1":
        options = ["--no-export-images"]
        if args.mode == "test":
            options.append("--technical")
    elif stage == "e3":
        options = ["--mode", inputs["mode"], "--all", *(
            saved_options if saved_options is not None else e3_options(args, inputs, state)
        )]
        if args.threads is not None:
            options.extend(("--threads", str(args.threads)))
    else:
        options = ["--mode", inputs["mode"], "--all", "--scenario", stage.upper()]
        if stage in ("e2-s1", "e2-s3") and args.retain_c0_alpha:
            options.append("--retain-c0-alpha")
        reserve = getattr(args, "min_available_ram_mib", None)
        if stage in ("e2-s1", "e2-s3") and reserve is not None:
            options.extend(("--min-available-ram-mib", str(reserve)))
        if stage == "e2-s1" and args.threads is not None:
            options.extend(("--threads", str(args.threads)))
        if stage in ("e2-s2", "e2-s3"):
            for key in ("warmup", "repetitions", "threads"):
                value = getattr(args, key)
                if value is not None:
                    options.extend((f"--{key}", str(value)))
    destination = "--resume" if (output / "progress.sqlite3").is_file() else "--run-dir"
    return [sys.executable, "-u", str(ROOT / "scripts" / script),
            *options, *common, destination, str(output)]


@contextmanager
def lock_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def publish(output, state):
    if state.get("protocol"):
        stages = {}
        for name, entry in state["stages"].items():
            path = Path(entry["result_dir"]) if entry.get("result_dir") else None
            if path and entry["status"] in DONE:
                stages[name] = {file: read_json(path / file) for file in ("config.json", "summary.json")}
        write_json(output / "run_manifest.json", {**state["protocol"], "mode": state["mode"],
                   "run_id": state["run_id"], "options": state["options"], "status": state["status"],
                   "effective_stages": stages})
    write_json(output / "manifest.json", state)
    write_json(output / "summary.json", {
        "mode": state["mode"], "status": state["status"],
        "stages": state["stages"], "elapsed_seconds": state.get("elapsed_seconds", 0),
    })


def find_run(root, requested):
    if requested != "latest":
        return Path(requested).resolve(strict=True)
    for path in sorted(root.glob("run-*"), reverse=True):
        manifest = path / "manifest.json"
        if manifest.is_file() and read_json(manifest)["status"] not in DONE:
            return path
    raise ValueError("No incomplete run for this mode")


def artifact_identity(path):
    return {
        file.name: sha256(file)
        for file in sorted(path.iterdir())
        if file.is_file() and file.suffix in (".csv", ".json") and file.name != "analysis.json"
    }


def stage_fingerprint(stage, inputs):
    setup = E1_CONFIG if stage == "e1" else E3_CONFIG if stage == "e3" else E2_CONFIG
    return fingerprint((inputs, sha256(setup)))


class BenchmarkDashboard:
    def __init__(self, state, log):
        self.state = state
        self.log = log
        self.active_stages = {}
        self.previous = state.get("elapsed_seconds", 0)

    def __call__(self):
        total = self.previous + self.log.elapsed
        if self.state["status"] in DONE:
            total = self.state.get("elapsed_seconds", total)
        segments = [f"\x1b[1m[ALL] {clock_time(total)}\x1b[0m"]
        for name in ORDER:
            stages = [(key, entry) for key, entry in self.state["stages"].items()
                      if key.split("-")[0] == name]
            if not stages:
                continue
            elapsed = sum(entry.get("elapsed_seconds", 0) for _, entry in stages)
            active = self.active_stages.copy()
            running = any(key in active for key, _ in stages)
            completed = all(entry["status"] in DONE for _, entry in stages)
            elapsed += sum(perf_counter() - active[key] for key, _ in stages if key in active)
            planned = sum(entry.get("progress_total", 0) for _, entry in stages)
            finished = sum(entry.get("progress_index", 0) for _, entry in stages)
            progress = f" {counter(finished, planned)}" if planned and (running or finished) else ""
            label = f"[{name.upper()}]{progress} {clock_time(elapsed)}"
            if completed or running:
                label = f"\x1b[{32 if completed else 33}m{label}\x1b[0m"
            segments.append(label)
        return "  ".join(segments)

    def relay(self, line, entry):
        level, _, message = line.rstrip("\r\n").partition(" ")
        if level not in LEVELS:
            level, message = "INFO", line.rstrip("\r\n")
        if match := PROGRESS_PREFIX.match(message):
            index, total = map(int, match[2][1:-1].split("/"))
            entry["progress_index"] = max(index, entry.get("progress_index", 0))
            entry["progress_total"] = total
        if message:
            self.log.logger.log(
                getattr(logging, level), "%s", message,
                extra={"child_output": True, "completed_stage": any(
                    marker in message for marker in (" | OK |", " | LOAD OK", " | MODEL COMPLETE", "] Completed |")
                )},
            )


class ChildProcesses:
    def __init__(self):
        self.lock = Lock()
        self.children = set()
        self.cancelled = False

    def run(self, command, dashboard, entry):
        options = {"cwd": ROOT, "start_new_session": True}
        if dashboard:
            options.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           errors="replace", env={**os.environ, "FPB_LOG_RELAY": "1"})
        with self.lock:
            if self.cancelled:
                return 130
            child = subprocess.Popen(command, **options)
            self.children.add(child)
        try:
            with child:
                if dashboard:
                    for line in child.stdout:
                        dashboard.relay(line, entry)
                return child.wait()
        finally:
            with self.lock:
                self.children.discard(child)

    def stop(self):
        with self.lock:
            self.cancelled = True
            children = tuple(self.children)

        def send(child, sig):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

        for child in children:
            send(child, signal.SIGINT)
        deadline = perf_counter() + 5
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - perf_counter()))
            except subprocess.TimeoutExpired:
                send(child, signal.SIGKILL)


def run(args):
    root = (args.output_root / args.mode).resolve()
    previous = args.resume is not None
    if previous:
        output = find_run(root, args.resume)
    else:
        root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path(mkdtemp(prefix=f"run-{timestamp}-", dir=root))
    with lock_directory(output), experiment_logging("ALL", args.log_level) as log:
        state = read_json(output / "manifest.json") if previous else None
        return execute(args, output, state, log)


def execute(args, output, state, log):
    frozen = ("retain_c0_alpha", "warmup", "repetitions", "threads", "reuse_e2", "e2_run", "detector")
    if state:
        if state["mode"] != args.mode:
            raise ValueError("Resume mode differs from the saved run")
        for key in ("experiments", "e2_scenarios", *frozen):
            value = getattr(args, key)
            old = state["options"][key]
            if key in ("experiments", "e2_scenarios") and value is not None:
                value = [name for name in (ORDER if key == "experiments" else SCENARIOS) if name in value]
            if isinstance(value, Path):
                value = str(value.resolve())
            if value is not None and value != old:
                raise ValueError(f"Cannot change --{key.replace('_', '-')} on resume")
            setattr(args, key, Path(old) if key in ("reuse_e2", "e2_run") and old else old)
    args.experiments = list(args.experiments or ORDER)
    args.e2_scenarios = list(args.e2_scenarios or (("E2-S1", "E2-S2") if args.reuse_e2 or args.mode == "ppm500" else ("E2-S3",)))
    args.experiments = [name for name in ORDER if name in args.experiments]
    args.e2_scenarios = [name for name in SCENARIOS if name in args.e2_scenarios]
    inputs = resolve_inputs(args.mode, args.experiments)
    if state is None and args.mode == "test" and args.retain_c0_alpha is None and (
        {"e2", "e3"}.issubset(args.experiments) and not args.reuse_e2 and not args.e2_run
    ):
        args.retain_c0_alpha = True
    runtime = environment(ROOT)
    protocol = capture(ROOT, args.experiments, inputs, runtime, detector=args.detector,
                       strict=args.mode == "ppm500")
    if args.mode == "ppm500":
        from validate_benchmark import require_freeze
        require_freeze(ROOT, protocol)
        protocol["trimap_status"] = "frozen"
        if args.experiments != list(ORDER) or args.e2_scenarios != ["E2-S1", "E2-S2"]:
            raise ValueError("Final integrated evaluation requires E1, E2-S1, E2-S2 and E3")
        if args.detector not in (None, "yunet") or args.e2_run or args.reuse_e2:
            raise ValueError("Final integrated evaluation requires YuNet and its own E2 baseline")
        if any(getattr(args, key) is not None for key in ("warmup", "repetitions", "threads")):
            raise ValueError("Final performance settings come from the frozen YAML")
        if state is None:
            args.retain_c0_alpha = True
    plan = stage_plan(args.experiments, args.e2_scenarios)
    if args.reuse_e2 is not None and not any(stage == "e2-s1" for stage, _ in plan):
        raise ValueError("--reuse-e2 requires E2-S1 in the execution plan")
    if state is None:
        state = {
            "schema_version": 1, "mode": args.mode, "run_id": output.name,
            "started_at": datetime.now(timezone.utc).isoformat(), "status": "pending",
            "inputs": inputs, "environment": runtime, "protocol": protocol,
            "options": {key: str(value.resolve()) if isinstance(value, Path) else value
                        for key in ("experiments", "e2_scenarios", *frozen)
                        for value in [getattr(args, key)]},
            "stages": {stage: {"status": "pending"} for stage, _ in plan},
        }
        publish(output, state)
    elif fingerprint(state.get("protocol")) != fingerprint(protocol):
        raise ValueError("Cannot resume: selection, input metadata, effective configuration or environment changed")

    terminal = next((h for h in log.logger.handlers if isinstance(h, TerminalProgress)), None)
    dashboard = BenchmarkDashboard(state, log) if terminal else None
    if terminal is not None:
        terminal.dashboard = dashboard
    for stage, _ in plan:
        spec = inputs["e1" if stage == "e1" else "segmentation"]
        models = {name.removesuffix("_closed_form_matting") for name in spec["configurations"]}
        entry = state["stages"][stage]
        entry.setdefault("progress_total", len(spec["image_ids"]) * len(models))
        if entry["status"] in DONE:
            entry["progress_index"] = entry["progress_total"]
    log.logger.info("Mode: %s | Run directory: %s", args.mode, output)
    for stage, _ in plan:
        spec = inputs["e1" if stage == "e1" else "segmentation"]
        log.logger.info("%s | %s | %d images | %s", stage.upper(), spec["dataset"],
                        len(spec["image_ids"]), ", ".join(spec["configurations"]))
    started = perf_counter()
    previous_seconds = state.get("elapsed_seconds", 0)
    children = ChildProcesses()
    pool = ThreadPoolExecutor(max_workers=2)
    chains = [iter([item for item in plan if item[0] == "e1"]),
              iter([item for item in plan if item[0] != "e1"])]
    active = {}
    errors = {}

    def run_timed(command, entry):
        code = children.run(command, dashboard, entry)
        return code, perf_counter(), datetime.now(timezone.utc).isoformat()

    def advance(chain):
        for stage, script in chain:
            command, code = prepare_stage(stage, script, args, inputs, state, output, runtime, log)
            if code:
                errors[stage] = code
                return
            if command is None:
                continue
            entry = state["stages"][stage]
            stage_started = perf_counter()
            if dashboard:
                dashboard.active_stages[stage] = stage_started
            log.logger.info("%s | Starting", stage.upper())
            future = pool.submit(run_timed, command, entry)
            active[future] = (chain, stage, stage_started)
            return

    try:
        for chain in chains:
            advance(chain)
        while active:
            completed, _ = wait(tuple(active), return_when=FIRST_COMPLETED)
            for future in sorted(completed, key=lambda item: active[item][1] == "e1"):
                chain, stage, stage_started = active.pop(future)
                entry = state["stages"][stage]
                if dashboard:
                    dashboard.active_stages.pop(stage, None)
                try:
                    code, finished_at, finished_at_utc = future.result()
                except OSError as exc:
                    entry.update(status="failed", error=str(exc), returncode=1)
                    entry["elapsed_seconds"] = entry.get("elapsed_seconds", 0) + perf_counter() - stage_started
                    log.logger.error("%s | Incomplete | %s", stage.upper(), exc)
                    code = 1
                else:
                    entry["elapsed_seconds"] = entry.get("elapsed_seconds", 0) + finished_at - stage_started
                    entry["attempt_finished_at"] = finished_at_utc
                    spec = inputs["e1" if stage == "e1" else "segmentation"]
                    code = finish_stage(stage, code, Path(entry["result_dir"]), spec, entry, output, state, log)
                if code:
                    errors[stage] = code
                    publish(output, state)
                else:
                    advance(chain)
        if errors:
            statuses = {state["stages"][stage]["status"] for stage in errors}
            state["status"] = ("interrupted" if "interrupted" in statuses else
                               "failed" if "failed" in statuses else "blocked")
            return 130 if state["status"] == "interrupted" else next(
                errors[stage] for stage, _ in plan if stage in errors
            )
        failures = sum(entry["failures"] for entry in state["stages"].values())
        state["status"] = "completed_with_failures" if failures else "completed"
        log.logger.info(
            "All selected experiments completed | %d failed rows", failures,
            extra={"completed_stage": True},
        )
        return int(failures > 0)
    except KeyboardInterrupt:
        children.stop()
        state["status"] = "interrupted"
        for entry in state["stages"].values():
            if entry["status"] == "running":
                entry.update(status="interrupted", returncode=130)
        raise
    except Exception:
        children.stop()
        state["status"] = "failed"
        for entry in state["stages"].values():
            if entry["status"] == "running":
                entry.update(status="interrupted", returncode=130)
        raise
    finally:
        pool.shutdown(cancel_futures=True)
        if dashboard:
            dashboard.active_stages.clear()
        state["elapsed_seconds"] = previous_seconds + perf_counter() - started
        log.logger.info("Total time: %.2f s | Status: %s", state["elapsed_seconds"], state["status"],
                        extra={"completed_stage": state["status"] in DONE})
        publish(output, state)


def prepare_stage(stage, script, args, inputs, state, output, runtime, log):
    spec = inputs["e1" if stage == "e1" else "segmentation"]
    entry = state["stages"][stage]
    digest = stage_fingerprint(stage, spec)
    if entry.get("configuration_sha256") not in (None, digest):
        raise ValueError(f"Cannot resume {stage}: stage configuration changed")
    if entry["status"] in DONE:
        if stage == "e3" and (args.detector or args.e2_run):
            if e3_options(args, spec, state) != entry["options"]:
                raise ValueError("Cannot change the detector or baseline of completed E3")
        if artifact_identity(Path(entry["result_dir"])) != entry["artifact_sha256"]:
            raise ValueError(f"Cannot reuse {stage}: result files changed")
        log.logger.info("%s | Reusing completed results", stage.upper(),
                        extra={"completed_stage": True})
        return None, 0
    if stage == "e2-s1" and args.reuse_e2:
        path = args.reuse_e2.resolve(strict=True)
        try:
            check_external_e2(path, spec, runtime)
            rows, failures = inspect_results(stage, path, spec)
        except (OSError, ValueError, KeyError, TypeError, ImportError, csv.Error) as exc:
            entry.update(status="failed", error=str(exc), returncode=1)
            log.logger.error("%s | Incomplete | %s", stage.upper(), exc)
            return None, 1
        entry.update(status="reused", result_dir=str(path), rows=rows, failures=failures,
                     returncode=0, artifact_sha256=artifact_identity(path),
                     configuration_sha256=digest, progress_index=entry["progress_total"])
        publish(output, state)
        return None, 0

    if stage == "e3":
        try:
            if "options" not in entry:
                entry["options"] = e3_options(args, spec, state)
            elif args.detector or args.e2_run:
                if e3_options(args, spec, state) != entry["options"]:
                    raise ValueError("Cannot change E3 detector or baseline once launched")
        except (OSError, ValueError, KeyError) as exc:
            entry.update(status="blocked", error=str(exc))
            log.logger.error("%s | BLOCKED | %s", stage.upper(), exc)
            return None, 1
    path = output / stage
    command = stage_command(stage, script, args, spec, state, path, entry.get("options"))
    entry.update(status="running", result_dir=str(path), configuration_sha256=digest,
                 command=command, attempt_started_at=datetime.now(timezone.utc).isoformat())
    entry.pop("attempt_finished_at", None)
    entry.pop("error", None)
    state["status"] = "running"
    publish(output, state)
    return command, 0


def finish_stage(stage, code, path, spec, entry, output, state, log):
    code = 128 - code if code < 0 else code
    entry.update(returncode=code)
    try:
        if code not in (0, 1):
            raise ValueError(f"Executor returned {code}")
        rows, failures = inspect_results(stage, path, spec)
        if bool(failures) != bool(code):
            raise ValueError("Executor exit status disagrees with recorded failures")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        reason = str(exc)
        execution_log = path / "execution.log"
        if code == 1 and isinstance(exc, FileNotFoundError) and execution_log.is_file():
            for line in reversed(execution_log.read_text(encoding="utf-8", errors="replace").splitlines()):
                if "Aborted |" in line:
                    reason = line.split("Aborted | ", 1)[-1]
                    break
        entry.update(status="interrupted" if code == 130 else "failed", error=reason)
        log.logger.error("%s | Incomplete | %s", stage.upper(), reason)
        return code or 1
    entry.update(status="completed_with_failures" if failures else "completed",
                 rows=rows, failures=failures, artifact_sha256=artifact_identity(path),
                 progress_index=entry["progress_total"])
    publish(output, state)
    log.logger.info("%s | Completed | %d rows | %d failures | %.1f s",
                    stage.upper(), rows, failures, entry["elapsed_seconds"],
                    extra={"completed_stage": True})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--experiments", choices=ORDER, nargs="+")
    parser.add_argument("--e2-scenarios", choices=SCENARIOS, nargs="+")
    parser.add_argument("--detector", choices=DETECTORS, help="Override the default detector for E3 only.")
    parser.add_argument("--retain-c0-alpha", action="store_true", default=None)
    parser.add_argument("--reuse-e2", type=Path, help="Reuse an audited E2-S1 result directory.")
    parser.add_argument("--e2-run", type=Path, help="Verified retained E2-S1 or E2-S3 alpha for E3.")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="RUN_DIR")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/benchmark")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--min-available-ram-mib", type=int,
                        help="Minimum system RAM available before E2 starts an overlapping method or GrabCut photo.")
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="INFO")
    try:
        return run(parser.parse_args())
    except KeyboardInterrupt:
        return 130
    except (OSError, ImportError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
