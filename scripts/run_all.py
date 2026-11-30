#!/usr/bin/env python3
"""Orchestrate the numeric E1, E2 and E3 benchmark executors."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import yaml
from _e2_environment import environment, input_identity
from _e2_results import fingerprint, sha256, write_json
from create_test_samples import read_samples, unique_candidates
from run_e1 import DEFAULT_CONFIG as E1_CONFIG
from run_e1 import selection
from run_e2 import DEFAULT_CONFIG as E2_CONFIG
from run_e2 import ROOT, load_yaml, modnet_source_identity, select_configurations
from run_e3 import DEFAULT_CONFIG as E3_CONFIG
from run_e3 import DETECTORS
from validate_e2_results import validate

from face_processing_benchmark.evaluation.run_logging import LEVELS, experiment_logging

ORDER = ("e1", "e2", "e3")
SCENARIOS = ("E2-S1", "E2-S2")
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
            "configurations": config["method_ids"], "strategies": ["padding", "cropping"],
            "expected_rows": sum(map(len, images.values())) * len(config["method_ids"]) * 2,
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
    with (path / cfg["output_files"]["results"]).open(newline="", encoding="utf-8") as stream:
        keys = {(row["image_id"], row["configuration_id"]) for row in csv.DictReader(stream)
                if row["status"] in ("ok", "skipped_uniform") and row.get("alpha_sha256")}
    return all((image, cfg_id) in keys for image in inputs["image_ids"]
               for cfg_id in inputs["configurations"])


def check_external_e2(path, inputs, current_environment):
    _, _, _, failures = validate(path)
    config = read_json(path / "config.json")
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
        planned = len(inputs["image_ids"]) * len(inputs["configurations"]) * 3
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
        if {row["condition"] for row in rows} != {"C0", "C1", "C2"} or set(config["configurations"]) != set(inputs["configurations"]):
            raise ValueError("E3 output has unexpected conditions/configurations")
    return len(rows), sum(row["status"] == "error" for row in rows)


def e3_options(args, inputs, state):
    yaml_detector = load_yaml(E3_CONFIG, "experiment")["preprocessing"]["detector"]
    if args.detector:
        detector = ["--detector", args.detector]
    elif yaml_detector.get("method_id") in DETECTORS:
        detector = []
    else:
        raise ValueError("E3 needs an explicit fixed detector (--detector or E3 YAML); E1 selection is not automated")
    if args.recompute_c0:
        return [*detector, "--recompute-c0"]
    source = args.e2_run or state["stages"].get("e2-s1", {}).get("result_dir")
    if source is None or not baseline_ready(source, inputs):
        raise ValueError("E3 needs verified E2 alpha (--e2-run) or explicit --recompute-c0")
    return [*detector, "--e2-run", str(Path(source).resolve())]


def stage_command(stage, script, args, inputs, state, output, saved_options=None):
    common = ["--log-level", args.log_level]
    if stage == "e1":
        options = ["--technical"] if args.mode == "test" else []
    elif stage == "e3":
        options = ["--mode", inputs["mode"], "--all", *(
            saved_options if saved_options is not None else e3_options(args, inputs, state)
        )]
    else:
        options = ["--mode", inputs["mode"], "--all", "--scenario", stage.upper()]
        if stage == "e2-s1" and args.retain_c0_alpha:
            options.append("--retain-c0-alpha")
        if stage == "e2-s2":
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
        if file.is_file() and file.suffix in (".csv", ".json")
    }


def stage_fingerprint(stage, inputs):
    setup = E1_CONFIG if stage == "e1" else E3_CONFIG if stage == "e3" else E2_CONFIG
    return fingerprint((inputs, sha256(setup)))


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
    frozen = ("retain_c0_alpha", "warmup", "repetitions", "threads", "reuse_e2")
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
            setattr(args, key, Path(old) if key == "reuse_e2" and old else old)
    args.experiments = list(args.experiments or ORDER)
    args.e2_scenarios = list(args.e2_scenarios or SCENARIOS)
    args.experiments = [name for name in ORDER if name in args.experiments]
    args.e2_scenarios = [name for name in SCENARIOS if name in args.e2_scenarios]
    inputs = resolve_inputs(args.mode, args.experiments)
    runtime = environment(ROOT)
    plan = stage_plan(args.experiments, args.e2_scenarios)
    if args.reuse_e2 is not None and not any(stage == "e2-s1" for stage, _ in plan):
        raise ValueError("--reuse-e2 requires E2-S1 in the execution plan")
    if state is None:
        state = {
            "schema_version": 1, "mode": args.mode, "run_id": output.name,
            "started_at": datetime.now(timezone.utc).isoformat(), "status": "pending",
            "inputs": inputs, "environment": runtime,
            "options": {key: str(value.resolve()) if isinstance(value, Path) else value
                        for key in ("experiments", "e2_scenarios", *frozen)
                        for value in [getattr(args, key)]},
            "stages": {stage: {"status": "pending"} for stage, _ in plan},
        }
        publish(output, state)
    elif fingerprint((state["inputs"], state["environment"])) != fingerprint((inputs, runtime)):
        raise ValueError("Cannot resume: selection, input metadata, effective configuration or environment changed")

    log.logger.info("Mode: %s | Run directory: %s", args.mode, output)
    for stage, _ in plan:
        spec = inputs["e1" if stage == "e1" else "segmentation"]
        log.logger.info("%s | %s | %d images | %s", stage.upper(), spec["dataset"],
                        len(spec["image_ids"]), ", ".join(spec["configurations"]))
    started = perf_counter()
    previous_seconds = state.get("elapsed_seconds", 0)
    try:
        for stage, script in plan:
            spec = inputs["e1" if stage == "e1" else "segmentation"]
            entry = state["stages"][stage]
            digest = stage_fingerprint(stage, spec)
            if entry.get("configuration_sha256") not in (None, digest):
                raise ValueError(f"Cannot resume {stage}: stage configuration changed")
            if entry["status"] in DONE:
                if stage == "e3" and (args.detector or args.recompute_c0 or args.e2_run):
                    if e3_options(args, spec, state) != entry["options"]:
                        raise ValueError("Cannot change the detector or baseline of completed E3")
                if artifact_identity(Path(entry["result_dir"])) != entry["artifact_sha256"]:
                    raise ValueError(f"Cannot reuse {stage}: result files changed")
                log.logger.info("%s | Reusing completed results", stage.upper())
                continue
            log.active = stage.upper()
            stage_started = perf_counter()
            if stage == "e2-s1" and args.reuse_e2:
                path = args.reuse_e2.resolve(strict=True)
                try:
                    check_external_e2(path, spec, runtime)
                    rows, failures = inspect_results(stage, path, spec)
                except (OSError, ValueError, KeyError, TypeError, ImportError, csv.Error) as exc:
                    entry.update(status="failed", error=str(exc), returncode=1)
                    raise
                entry.update(status="reused", result_dir=str(path), rows=rows, failures=failures,
                             returncode=0, artifact_sha256=artifact_identity(path),
                             configuration_sha256=digest)
                publish(output, state)
                continue

            if stage == "e3":
                try:
                    if "options" not in entry:
                        entry["options"] = e3_options(args, spec, state)
                    elif args.detector or args.recompute_c0 or args.e2_run:
                        if e3_options(args, spec, state) != entry["options"]:
                            raise ValueError("Cannot change E3 detector or baseline once launched")
                except (OSError, ValueError, KeyError) as exc:
                    entry.update(status="blocked", error=str(exc))
                    state["status"] = "blocked"
                    log.logger.error("%s | BLOCKED | %s", stage.upper(), exc)
                    return 1
            path = output / stage
            command = stage_command(stage, script, args, spec, state, path, entry.get("options"))
            entry.update(status="running", result_dir=str(path), configuration_sha256=digest,
                         command=command)
            entry.pop("error", None)
            state["status"] = "running"
            publish(output, state)
            log.logger.info("%s | Starting", stage.upper())
            code = subprocess.run(command, cwd=ROOT, check=False).returncode
            code = 128 - code if code < 0 else code
            entry.update(returncode=code, elapsed_seconds=perf_counter() - stage_started)
            try:
                if code not in (0, 1):
                    raise ValueError(f"Executor returned {code}")
                rows, failures = inspect_results(stage, path, spec)
                if bool(failures) != bool(code):
                    raise ValueError("Executor exit status disagrees with recorded failures")
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                entry.update(status="interrupted" if code == 130 else "failed", error=str(exc))
                state["status"] = entry["status"]
                log.logger.error("%s | Incomplete | %s", stage.upper(), exc)
                return code or 1
            entry.update(status="completed_with_failures" if failures else "completed",
                         rows=rows, failures=failures, artifact_sha256=artifact_identity(path))
            publish(output, state)
            log.logger.info("%s | Completed | %d rows | %d failures | %.1f s",
                            stage.upper(), rows, failures, entry["elapsed_seconds"])
            log.active = None
        failures = sum(entry["failures"] for entry in state["stages"].values())
        state["status"] = "completed_with_failures" if failures else "completed"
        log.logger.info("All selected experiments completed | %d failed rows", failures)
        return int(failures > 0)
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        for entry in state["stages"].values():
            if entry["status"] == "running":
                entry.update(status="interrupted", returncode=130)
        raise
    except Exception:
        state["status"] = "failed"
        raise
    finally:
        state["elapsed_seconds"] = previous_seconds + perf_counter() - started
        publish(output, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--experiments", choices=ORDER, nargs="+")
    parser.add_argument("--e2-scenarios", choices=SCENARIOS, nargs="+")
    parser.add_argument("--detector", choices=DETECTORS)
    parser.add_argument("--retain-c0-alpha", action="store_true", default=None)
    parser.add_argument("--reuse-e2", type=Path, help="Reuse an audited E2-S1 result directory.")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--e2-run", type=Path, help="Verified retained E2-S1 alpha for E3.")
    baseline.add_argument("--recompute-c0", action="store_true")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="RUN_DIR")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/benchmark")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="INFO")
    try:
        return run(parser.parse_args())
    except KeyboardInterrupt:
        return 130
    except (OSError, ImportError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
