#!/usr/bin/env python3
"""Run the numeric E2-S1 protocol on selected manifest images."""

import argparse
import csv
import hashlib
import logging
import signal
import sqlite3
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from statistics import fmean, median, stdev

if __name__ == "__main__":
    from _benchmark_threads import configure_native_cpu

    configure_native_cpu()

import cv2
import numpy as np
import yaml
from _e2_parallel import Relay, RemoteStore, run_method_workers
from _run_manifest import METRIC_VERSION, record_stage
from _e2_environment import environment, input_identity
from _e2_results import fingerprint, journal, new_run_dir, sha256, write_csv, write_json
from create_test_samples import raw_file, read_samples, unique_candidates

from face_processing_benchmark.evaluation.e2 import (
    METRICS,
    PROCESSING_ERRORS,
    SUCCESS,
    Configuration,
    evaluate_image,
    score_predictions,
    processing_memory,
)

from face_processing_benchmark.evaluation.segmentation_metrics import boundary_tolerance_px

from face_processing_benchmark.evaluation.run_logging import (
    LEVELS,
    RunLog,
    Task,
    experiment_logging,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/experiments/e2_background_removal.yaml"
SEMANTICS = {
    "grabcut": "binary_mask",
    "mbs": "binary_mask",
    "modnet": "alpha",
    "birefnet_portrait": "foreground_probability_used_as_alpha",
}
FIELDS = (
    "image_id", "dataset", "condition", "method", "configuration_id", "output_semantics",
    "shared_mask_id", "device", "checkpoint_id", "checkpoint_sha256", "config_hash",
    "image_width", "image_height", "internal_width", "internal_height",
    "base_ms", "preprocess_ms", "initialization_ms", "inference_ms", "postprocess_ms",
    "trimap_ms", "refinement_ms", "total_ms",
    "process_peak_rss_mib", "peak_vram_mib", "boundary_tolerance_px",
    "trimap_foreground_fraction", "trimap_background_fraction", "trimap_unknown_fraction",
    *METRICS, "status", "failure_stage", "error_reason",
)
METHOD_NAMES = {
    "grabcut": "GrabCut", "mbs": "MBS", "modnet": "MODNet",
    "birefnet_portrait": "BiRefNet Portrait",
}
DELTA_FIELDS = (*METRICS, "total_ms")


@dataclass(frozen=True)
class Method:
    config: object
    build: Callable
    checkpoint_id: str | None = None


def load_yaml(path: Path, kind: str) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 2 or data.get("kind") != kind:
        raise ValueError(f"{path}: expected a version 2 {kind} configuration")
    return data


def select_configurations(experiment: dict, requested: list[str]) -> dict[str, tuple]:
    specs = experiment["configurations"]
    missing = set(requested) - specs.keys()
    if missing:
        raise ValueError(f"Unknown configurations: {', '.join(sorted(missing))}")
    grouped = defaultdict(list)
    for identifier, spec in specs.items():
        if requested and identifier not in requested:
            continue
        method = spec["method_id"]
        if method not in SEMANTICS or method not in experiment["method_ids"]:
            raise ValueError(f"{identifier}: unsupported method {method}")
        refiner = spec.get("refiner_id")
        if refiner is not None:
            if refiner != "closed_form_matting" or method not in ("grabcut", "mbs"):
                raise ValueError(f"{identifier}: unsupported refiner for {method}")
            if not experiment["classical_refinement"]["enabled"]:
                if requested:
                    raise ValueError(f"{identifier}: classical refinement is disabled")
                continue
        grouped[method].append(Configuration(
            identifier, method, refiner is not None, "alpha" if refiner else SEMANTICS[method],
        ))
    if not grouped:
        raise ValueError("No E2 configurations selected")
    return {method: tuple(configs) for method, configs in grouped.items()}


def method_definition(method: str, registry: dict, methods_path: Path, seed: int) -> Method:
    spec = registry["methods"][method]
    if method == "grabcut":
        from face_processing_benchmark.methods.segmentation.classical.grabcut import (
            GrabCutConfig,
            GrabCutSegmenter,
        )

        return Method(GrabCutConfig.from_yaml(methods_path, rng_seed=seed), GrabCutSegmenter)
    if method == "mbs":
        from face_processing_benchmark.methods.segmentation.classical.mbs import (
            MBSConfig,
            MBSSegmenter,
        )

        return Method(MBSConfig.from_yaml(methods_path), MBSSegmenter)
    config_path = ROOT / spec["config_file"]
    if method == "modnet":
        from face_processing_benchmark.methods.segmentation.deep_learning.modnet import (
            MODNetConfig,
            MODNetSegmenter,
        )

        config = MODNetConfig.from_yaml(config_path, root=ROOT)
        return Method(config, MODNetSegmenter, spec["checkpoint"]["version"])

    from face_processing_benchmark.methods.segmentation.deep_learning.birefnet import (
        BiRefNetConfig,
        BiRefNetSegmenter,
    )

    config = BiRefNetConfig.from_yaml(config_path, root=ROOT)
    return Method(config, BiRefNetSegmenter, f"{config.checkpoint_id}@{config.revision}")


def read_rgb(path: Path) -> np.ndarray:
    rgb_flag = getattr(cv2, "IMREAD_COLOR_RGB", None)
    flags = cv2.IMREAD_COLOR if rgb_flag is None else rgb_flag
    image = cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if rgb_flag is None else image


def read_reference(path: Path, shape: tuple[int, int]) -> np.ndarray:
    matte = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if matte is not None and matte.ndim == 3 and matte.shape[2] in (3, 4):
        if matte.shape[2] == 4 and np.ptp(matte[..., 3]):
            matte = matte[..., 3]
        elif np.array_equal(matte[..., 0], matte[..., 1]) and np.array_equal(
            matte[..., 0], matte[..., 2]
        ):
            matte = matte[..., 0]
    if matte is None or matte.shape != shape or matte.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Expected an aligned grayscale or alpha reference: {path}")
    alpha = matte.astype(np.float32)
    alpha /= np.iinfo(matte.dtype).max
    return alpha


def error_record(config: Configuration, stage: str, error: str) -> dict:
    return {
        "configuration_id": config.identifier, "output_semantics": config.semantics,
        "status": "error", "failure_stage": stage, "error_reason": error,
    }


def image_records(
    samples, dataset, dataset_root, configurations, segmenter, load_error, refiner,
    refiner_error, threshold, tolerance, log, performance, done, retain_dir=None, *, overall_offset=0, overall_total=None, combined=False, overhead=None,
    first_index=1, sample_count=None,
):
    @contextmanager
    def measure(stage):
        started = perf_counter()
        try:
            yield
        finally:
            if overhead is not None:
                overhead[stage] += (perf_counter() - started) * 1000

    total = sample_count if sample_count is not None else len(samples)
    repetitions = performance["repetitions"] if performance else 1
    warmups = performance["warmups"] if performance else 0
    initial = next((cfg for cfg in configurations if not cfg.refined), configurations[0])
    for index, (image_id, relative_image, relative_matte) in enumerate(samples, first_index):
        pending = [rep for rep in range(1, repetitions + 1) if (image_id, rep) not in done]
        if not pending:
            continue
        tasks = {
            cfg.identifier: Task(
                index, total, image_id, Path(relative_image).name, METHOD_NAMES[cfg.method], "C0",
                "Closed-Form Matting" if cfg.refined else None,
                overall=(overall_offset + index, overall_total or total),
            )
            for cfg in configurations
        }
        identity = {"image_id": image_id, "dataset": dataset, "condition": "C0"}
        failure = ("model_load", load_error) if load_error is not None else None
        if failure is None:
            log.processing(tasks[initial.identifier])
            try:
                with measure("image_read_ms"):
                    source = raw_file(dataset_root, dataset, relative_image)
                    image = read_rgb(source)
                identity.update(image_width=image.shape[1], image_height=image.shape[0])
                if tolerance is not None:
                    identity["boundary_tolerance_px"] = boundary_tolerance_px(
                        image.shape[1], image.shape[0], **tolerance,
                    )
            except PROCESSING_ERRORS as exc:
                failure = ("image_read", str(exc))
        if failure is not None:
            for rep in pending:
                yield rep, [dict(identity, **error_record(cfg, *failure))
                            for cfg in configurations], tasks
            continue

        matte = None

        def load_reference():
            nonlocal matte
            matte = raw_file(dataset_root, dataset, relative_matte)
            if matte == source:
                raise ValueError("Image and reference must be different files")
            return read_reference(matte, image.shape[:2])

        digests = None

        def retain(record, mask):
            nonlocal digests
            if digests is None:
                digests = {"source_sha256": sha256(source), "reference_sha256": sha256(matte)}
            directory = retain_dir / "c0_alpha"
            directory.mkdir(exist_ok=True)
            key = fingerprint((image_id, record["configuration_id"]))
            path = directory / f"{key}.npy"
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.save(stream, mask, allow_pickle=False)
            temp.replace(path)
            return {
                **digests, "alpha_sha256": sha256(path),
                "alpha_path": path.relative_to(retain_dir).as_posix(),
            }

        captured = {}

        def capture(record, mask):
            captured[record["configuration_id"]] = mask

        def evaluate(*, collect=False):
            return list(evaluate_image(
                image, load_reference if performance is None else None,
                segmenter=segmenter, configurations=configurations, refiner=refiner,
                refiner_error=refiner_error, threshold=threshold,
                boundary_tolerance_px=identity.get("boundary_tolerance_px"),
                before_refinement=(lambda cfg: log.processing(tasks[cfg.identifier]))
                if performance is None and not initial.refined else None,
                on_prediction=capture if collect else retain if retain_dir is not None and not combined else None,
                measure_evaluation=measure,
            ))

        if warmups:
            log.logger.info("%s | WARMUP | %d runs", tasks[initial.identifier], warmups)
            with measure("warmup_ms"):
                for _ in range(warmups):
                    for row in evaluate():
                        if row["status"] == "error":
                            log.logger.warning(
                                "%s | WARMUP ERROR | %s: %s", tasks[row["configuration_id"]],
                                row.get("failure_stage"), row.get("error_reason"),
                            )
            warmups = 0
        measured = []
        for rep in pending:
            log.active = tasks[initial.identifier]
            rows = [dict(identity, **row) for row in evaluate(collect=combined and rep == 1)]
            if combined:
                measured.append((rep, rows))
            else:
                yield rep, rows, tasks
        if combined:
            first = measured[0][1]
            predictions = [(row.copy(), captured.get(row["configuration_id"])) for row in first]
            quality_rows = score_predictions(
                predictions, load_reference, image.shape[:2], threshold, identity.get("boundary_tolerance_px"),
                on_prediction=retain if retain_dir is not None else None,
                measure_evaluation=measure,
            )
            for row, quality in zip(first, quality_rows, strict=True):
                row["quality"] = {
                    key: value for key, value in quality.items()
                    if key not in row or row[key] != value
                }
            for rep, rows in measured:
                yield rep, rows, tasks
        del image



def available_ram_mib():
    with Path("/proc/meminfo").open() as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise ValueError("MemAvailable is missing from /proc/meminfo")


def configured_photo_workers(args, name, performance):
    if getattr(args, "scenario", "E2-S1") == "E2-S2" or name != "grabcut":
        return 1
    return (performance["threads"] if performance else getattr(args, "threads", None)) or 1


def concurrent_image_records(workers, evaluate, pending, performance, overhead, *, can_overlap=None):
    """Keep at most one future per lane and write results from the caller."""
    if performance and performance["warmups"]:
        first = next(pending, None)
        if first is None:
            return
        index, sample = first
        yield from evaluate(index, sample, performance, overhead)
        performance = {**performance, "warmups": 0}

    def run(index, sample):
        counters = Counter()
        return list(evaluate(index, sample, performance, counters)), counters

    def collect(future):
        records, counters = future.result()
        overhead.update(counters)
        yield from records

    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = deque()
        for index, sample in pending:
            while active and (
                len(active) == workers or can_overlap is not None and not can_overlap()
            ):
                yield from collect(active.popleft())
            active.append(pool.submit(run, index, sample))
        for future in active:
            yield from collect(future)


def paired_deltas(rows: list[dict], *, performance: bool = False):
    initial = next((row for row in rows if row["output_semantics"] == "binary_mask"), None)
    metrics = ("total_ms",) if performance else DELTA_FIELDS
    if initial is None:
        return
    for refined in rows:
        if refined is initial:
            continue
        valid = initial["status"] in SUCCESS and refined["status"] in SUCCESS
        yield {
            "image_id": initial["image_id"], "method": initial["method"],
            "configuration_id": refined["configuration_id"],
            "base_status": initial["status"], "refined_status": refined["status"],
            **{
                f"delta_{metric}": float(refined[metric] - initial[metric])
                if valid and initial.get(metric) is not None and refined.get(metric) is not None
                else None
                for metric in metrics
            },
        }


def finite_number(value) -> bool:
    return type(value) in (int, float) and np.isfinite(value)


def run(args: argparse.Namespace) -> tuple[Path, int]:
    experiment = load_yaml(args.config, "experiment")
    if experiment["experiment_id"] != "e2_background_removal" or experiment["input_geometry"] != "original":
        raise ValueError("Expected the E2 experiment configuration with original geometry")
    paths = {name: ROOT / path for name, path in experiment["config_files"].items()}
    common = load_yaml(paths["common"], "common")
    datasets = load_yaml(paths["datasets"], "datasets")
    registry = load_yaml(paths["methods"], "methods")
    grouped = select_configurations(experiment, args.configuration)
    mode = experiment["modes"][args.mode]
    dataset = mode["dataset_id"]
    manifest = ROOT / mode.get("manifest", datasets["datasets"][dataset]["manifest"])
    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    samples = read_samples(manifest)
    if (
        not samples or len(unique_candidates(samples)) != len(samples)
        or any(not image.strip() or not matte.strip() for _, image, matte in samples)
        or {Path(image) for _, image, _ in samples} & {Path(matte) for _, _, matte in samples}
    ):
        raise ValueError(f"{manifest}: expected unique image/matte pairs")
    if args.mode == "final_evaluation":
        expected = datasets["datasets"][dataset]["expected_manifest_rows"]["exact"]
        if len(samples) != expected:
            raise ValueError(f"{manifest}: expected {expected} final samples")
    scenario = getattr(args, "scenario", "E2-S1")
    performance = performance_settings(args, common, grouped) if scenario in ("E2-S2", "E2-S3") else None
    if scenario == "E2-S1" and getattr(args, "threads", None) is not None and args.threads < 1:
        raise ValueError("--threads must be positive")
    if scenario == "E2-S2" and getattr(args, "retain_c0_alpha", False):
        raise ValueError("Alpha retention is available only for E2-S1 and E2-S3")
    if args.image_id is not None:
        samples = [sample for sample in samples if sample[0] == args.image_id]
        if not samples:
            raise ValueError(f"Unknown image ID in {manifest}: {args.image_id}")
    elif args.limit is not None:
        if not 1 <= args.limit <= len(samples):
            raise ValueError(f"--limit must be between 1 and {len(samples)}")
        samples = samples[:args.limit]
    threshold = common["policies"]["segmentation"]["binary_threshold"]
    if not finite_number(threshold) or not 0 < threshold <= 1:
        raise ValueError("binary_threshold must be in (0, 1]")
    tolerance = None if scenario == "E2-S2" else common["policies"]["segmentation"]["metrics"]["boundary_f1"]["tolerance"]
    if tolerance is not None:
        boundary_tolerance_px(1, 1, **tolerance)
    radius = getattr(args, "trimap_radius", None)
    if radius is not None:
        if args.mode == "final_evaluation" or radius not in experiment["classical_refinement"]["development_unknown_band_radii_px"]:
            raise ValueError("Trimap overrides require a configured development radius")

    output_root = args.output_root or (
        ROOT / common["outputs"]["run_directory_template"].format(
            experiment_id=experiment["experiment_id"], run_id=""
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)
    resume = getattr(args, "resume", None)
    run_dir = getattr(args, "run_dir", None)
    if resume:
        output = resume.resolve(strict=True)
    elif run_dir:
        output = new_run_dir(run_dir)
    else:
        output = Path(mkdtemp(prefix="run-", dir=output_root))
    log_file = output / "execution.log" if getattr(args, "log_file", True) else None
    with experiment_logging("E2", getattr(args, "log_level", "INFO"), log_file) as log:
        log.start(len(samples), sum(map(len, grouped.values())),
                  repetitions=performance["repetitions"] if performance else 1)
        log.logger.info("Run directory: %s", output)
        log.logger.debug("Mode: %s | Dataset: %s", args.mode, dataset)
        return execute(args, experiment, common, registry, paths, grouped, dataset, dataset_root,
                       manifest, samples, threshold, tolerance, output, log, performance, bool(resume))


def performance_settings(args, common, grouped) -> dict:
    settings = common["performance"]
    warmups = args.warmup if args.warmup is not None else settings["warmup_runs"]
    if warmups is None and args.mode != "final_evaluation":
        warmups = 1
    repetitions = args.repetitions if args.repetitions is not None else settings["repetitions"]
    if args.scenario == "E2-S3":
        if args.repetitions not in (None, 1):
            raise ValueError("E2-S3 uses one measured run per image; use E2-S2 for repetitions")
        repetitions = 1
    threads = args.threads if args.threads is not None else common["execution"]["threads"]
    if threads is None and args.mode != "final_evaluation":
        threads = 1
    if type(warmups) is not int or warmups < 1:
        raise ValueError("Set a positive E2-S2 warmup count")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Set a positive E2-S2 repetition count")
    if type(threads) is not int or threads < 1:
        raise ValueError("Set a positive E2-S2 thread count")
    if args.mode == "final_evaluation" and (
        warmups != settings["warmup_runs"] or threads != common["execution"]["threads"]
        or (args.scenario == "E2-S2" and repetitions != settings["repetitions"])
    ):
        raise ValueError("Final performance requires the configured warmup, repetitions and threads")
    device = args.device or common["execution"]["device"]
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected an explicit E2-S2 device: cpu or cuda")
    if device == "cuda" and set(grouped) & {"grabcut", "mbs"}:
        raise ValueError("Run CUDA timing with neural configurations only; classic methods use CPU")
    return {"warmups": warmups, "repetitions": repetitions, "threads": threads, "device": device}


def load_refiner(args, grouped, methods_path, log):
    refiner, refiner_error, refiner_load_ms, refinement_parameters = None, None, None, None
    if any(cfg.refined for configs in grouped.values() for cfg in configs):
        log.loading("Closed-Form Matting")
        started = perf_counter()
        try:
            from face_processing_benchmark.methods.segmentation.classical.closed_form_matting import (
                ClosedFormMattingConfig,
            )
            from face_processing_benchmark.methods.segmentation.classical.refinement import (
                ClassicalMattingRefiner,
                RefinementConfig,
            )

            solver = ClosedFormMattingConfig.from_yaml(methods_path)
            trimap = RefinementConfig.from_yaml(args.config)
            if getattr(args, "trimap_radius", None) is not None:
                trimap = replace(trimap, trimap=replace(trimap.trimap, unknown_band_radius_px=args.trimap_radius))
            refinement_parameters = {"trimap": asdict(trimap.trimap), "solver": asdict(solver)}
            refiner = ClassicalMattingRefiner(trimap, solver)
            _ = refiner.segmenter  # Load once outside per-image measurements.
        except PROCESSING_ERRORS as exc:
            refiner_error = str(exc)
        refiner_load_ms = (perf_counter() - started) * 1000
        log.loaded("Closed-Form Matting", refiner_load_ms, error=refiner_error)

    return refiner, refiner_error, refiner_load_ms, refinement_parameters


def execute(
    args, experiment, common, registry, paths, grouped, dataset, dataset_root,
    manifest, samples, threshold, tolerance, output, log, performance, resume,
) -> tuple[Path, int]:
    hashes = {key: fingerprint(path.read_text()) for key, path in paths.items()}
    identity = {
        "schema_version": 1,
        "scenario": getattr(args, "scenario", "E2-S1"),
        "mode": args.mode, "dataset": dataset,
        "threshold": threshold, "boundary_policy": tolerance, "metric_version": METRIC_VERSION,
        "manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "image_ids": [image_id for image_id, _, _ in samples],
        "input_metadata_sha256": input_identity(samples, dataset_root, dataset),
        "configurations": {cfg.identifier: asdict(cfg) for configs in grouped.values() for cfg in configs},
        "config_files_sha256": {**hashes, "experiment": fingerprint(experiment)},
        "environment": environment(ROOT), "performance": performance,
        "retain_c0_alpha": getattr(args, "retain_c0_alpha", False),
        "trimap_radius_override": getattr(args, "trimap_radius", None),
        "output_files": {
            "results": common["outputs"]["timing_repetitions"] if performance
            else experiment["outputs"]["per_sample"]["file"],
            "pairs": experiment["outputs"]["paired_deltas"],
            "summary": experiment["outputs"]["summary"],
        },
    }
    method_slots = min(getattr(args, "threads", None) or common["execution"]["threads"], 3)
    isolated_methods = identity["scenario"] != "E2-S2" and len(grouped) > 1
    identity["method_workers"] = method_slots if isolated_methods else 1
    identity["photo_workers"] = {
        name: configured_photo_workers(args, name, performance) for name in grouped
    }
    if identity["scenario"] == "E2-S3":
        identity["output_files"].update(
            quality=experiment["outputs"]["per_sample"]["file"],
            quality_pairs="paired_quality_deltas.csv",
        )
    for name in grouped.keys() & {"modnet", "birefnet_portrait"}:
        path = ROOT / registry["methods"][name]["config_file"]
        identity["config_files_sha256"][name] = fingerprint(path.read_text())
        if name == "modnet":
            identity["modnet_source_sha256"] = modnet_source_identity(path)

    if grouped.keys() & {"modnet", "birefnet_portrait"}:
        log.logger.info("GPU environment | NVIDIA=%s | CUDA_VISIBLE_DEVICES=%s",
                        identity["environment"].get("nvidia"), identity["environment"].get("cuda_visible_devices"))
    with journal(output, identity, resume=resume) as store:
        if not resume:
            write_json(output / common["outputs"]["effective_config"], identity)
        pending = {
            method: store.done(method) for method in grouped
        }
        log.completed = sum(len(pending[name]) * len(configs) for name, configs in grouped.items())
        log.failures = sum(row["status"] == "error" for batch in store.batches() for row in batch)
        if resume:
            log.logger.info("Resuming | %d configurations already recorded", log.completed)
        repeats = performance["repetitions"] if performance else 1
        remaining = {
            name: configs for name, configs in grouped.items()
            if len(pending[name]) < len(samples) * repeats
        }
        threads = performance["threads"] if identity["scenario"] == "E2-S2" else 1
        cv2.setNumThreads(threads)

        def register_refiner(error, elapsed, params):
            previous = store.get("refiner")
            signature = {"error": error, "parameters": params}
            if previous and any(previous[key] != value for key, value in signature.items()):
                raise ValueError("Cannot continue: Closed-Form Matting availability changed")
            load_times = previous["load_times_ms"] if previous else []
            store.set("refiner", {**signature, "load_ms": elapsed, "load_times_ms": [*load_times, elapsed]})

        def method_args(index, name):
            return (args, name, remaining[name], registry, paths["methods"], common["seed"],
                    samples, dataset, dataset_root, threshold, tolerance, performance, pending[name],
                    output if identity["retain_c0_alpha"] else None,
                    index * len(samples), len(grouped) * len(samples))

        try:
            if isolated_methods and remaining:
                log.logger.info("Method slots | %d | BiRefNet starts after all other methods finish", method_slots)
                reserve = getattr(args, "min_available_ram_mib", None)
                method_order = ("grabcut", "mbs", "modnet", "birefnet_portrait")
                indices = {name: index for index, name in enumerate(grouped)}
                run_method_workers(
                    method_worker,
                    {name: method_args(indices[name], name) for name in method_order if name in remaining},
                    store, log, register_refiner, slots=method_slots,
                    can_overlap=(lambda: available_ram_mib() >= reserve) if reserve else None,
                    progress_base=sum(len({image for image, _ in pending[name]})
                                      for name in grouped),
                )
            sequential = {} if isolated_methods else remaining
            refiner = refiner_error = None
            if any(cfg.refined for configs in sequential.values() for cfg in configs):
                refiner, refiner_error, elapsed, params = load_refiner(
                    args, sequential, paths["methods"], log,
                )
                register_refiner(refiner_error, elapsed, params)
            for index, name in sorted(enumerate(grouped), key=lambda item: item[1] == "birefnet_portrait"):
                if name in sequential:
                    run_group(method_args(index, name), refiner, refiner_error, log, store)
        finally:
            failures = export_results(output, common, identity, store)
            methods = (ROOT / registry["methods"][name]["config_file"]
                       for name in sorted(grouped.keys() & {"modnet", "birefnet_portrait"}))
            record_stage(output, ROOT, (*paths.values(), args.config, *methods), identity,
                         config_file=common["outputs"]["effective_config"],
                         summary_file=identity["output_files"]["summary"])
        timing = (row for batch in store.batches() for row in batch)
        quality = (
            {**row, **row.get("quality", {})}
            for batch in store.batches() for row in batch
            if identity["scenario"] != "E2-S2" and row.get("repetition", 1) == 1
        )
        log.result_table(timing, quality, ("configuration_id",), "total_ms",
                         (("iou", "Mean IoU"), ("dice", "Mean Dice"), ("boundary_f1", "Mean BF1")))
    log.finish()
    return output, failures



def run_group(job, refiner, refiner_error, log, store):
    (args, name, configs, registry, methods_path, seed, samples, dataset, dataset_root,
     threshold, tolerance, performance, done, retain_dir, offset, total) = job
    run_method(args, name, configs, registry, methods_path, seed, samples, dataset,
               dataset_root, threshold, tolerance, refiner, refiner_error, log,
               performance, done, store, retain_dir, overall_offset=offset, overall_total=total)


def method_worker(connection, *job):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    args, name, configs, _, methods_path, *_ = job
    logger = logging.Logger(f"e2.{name}")
    logger.setLevel(getattr(logging, args.log_level))
    transport_lock = Lock()
    logger.addHandler(Relay(connection, transport_lock))
    log = RunLog(logger)
    cv2.setNumThreads(1)
    try:
        refiner, error, elapsed, params = load_refiner(args, {name: configs}, methods_path, log)
        if any(cfg.refined for cfg in configs):
            connection.send(("refiner", (error, elapsed, params)))
            connection.recv()
        run_group(job, refiner, error, log, RemoteStore(connection, transport_lock))
        connection.send(("done", (log.completed, log.failures)))
    except Exception as exc:
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def modnet_source_identity(config_path):
    config = load_yaml(config_path, "method")
    source = ROOT / config["parameters"]["source_path"] / "src/models"
    return fingerprint({
        file.relative_to(source).as_posix(): sha256(file)
        for file in sorted(source.rglob("*.py"))
    })


def runtime_signature(parameters, checkpoint_id, segmenter):
    device = str(getattr(segmenter, "device", "cpu")) if segmenter is not None else None
    gpu = None
    if device and device.startswith("cuda"):
        torch = segmenter.torch
        gpu = {
            "name": torch.cuda.get_device_name(segmenter.device),
            "capability": torch.cuda.get_device_capability(segmenter.device),
            "torch_build_cuda": torch.version.cuda,
            "logical_index": torch.cuda.current_device() if segmenter.device.index is None else segmenter.device.index,
            "architectures": torch.cuda.get_arch_list(),
            "cudnn_version": torch.backends.cudnn.version(),
        }
    return {
        "parameters": parameters, "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": getattr(segmenter, "checkpoint_sha256", None),
        "device": device, "gpu": gpu,
        "cuda_fallback_reason": getattr(segmenter, "cuda_fallback_reason", None),
        "pytorch_version": getattr(getattr(segmenter, "torch", None), "__version__", None),
        "torch_build_cuda": getattr(getattr(getattr(segmenter, "torch", None), "version", None), "cuda", None),
        "opencv_threads": cv2.getNumThreads(),
        "pytorch_threads": segmenter.torch.get_num_threads() if hasattr(segmenter, "torch") else None,
    }


def run_method(
    args, name, configurations, registry, methods_path, seed, samples, dataset, dataset_root,
    threshold, tolerance, refiner, refiner_error, log, performance, done, store, retain_dir, *, overall_offset, overall_total,
):
    load_error = checkpoint_id = fallback = segmenter = None
    parameters = None
    log.loading(METHOD_NAMES[name])
    started = perf_counter()
    try:
        method = method_definition(name, registry, methods_path, seed)
        config = method.config
        if name in ("modnet", "birefnet_portrait"):
            import torch

            torch.set_num_threads(performance["threads"] if performance and args.scenario == "E2-S2" else 1)
            if performance:
                config = replace(config, device=performance["device"])
        parameters = asdict(config)
        checkpoint_id = method.checkpoint_id
        segmenter = method.build(config)
        signature = runtime_signature(parameters, checkpoint_id, segmenter)
        fallback = getattr(segmenter, "cuda_fallback_reason", None)
        if performance is not None and signature["device"].split(":")[0] != performance["device"]:
            raise RuntimeError("The loaded model does not match the requested timing device")
    except PROCESSING_ERRORS as exc:
        load_error = str(exc)
        segmenter = None
        signature = runtime_signature(parameters, checkpoint_id, None)
    load_ms = (perf_counter() - started) * 1000
    device, checkpoint = signature["device"], signature["checkpoint_sha256"]
    log.loaded(METHOD_NAMES[name], load_ms, error=load_error, device=device, fallback=fallback)
    if signature["pytorch_version"]:
        log.logger.info("%s | PyTorch %s | CUDA build=%s | GPU=%s", METHOD_NAMES[name],
                        signature["pytorch_version"], signature["torch_build_cuda"], signature["gpu"])
    previous = store.get(f"method:{name}")
    if done and fingerprint(previous["signature"]) != fingerprint(signature):
        raise ValueError(f"Cannot resume {name}: runtime, parameters or checkpoint changed")
    loads = previous["loads"] if previous else []
    loads.append({
        "load_ms": load_ms, "adapter_load_ms": getattr(segmenter, "load_ms", None),
        "error": load_error, "cuda_fallback_reason": fallback,
        "loading_memory": processing_memory(segmenter, after_loading=True),
    })
    if device and device.startswith("cuda"):
        segmenter.torch.cuda.reset_peak_memory_stats(segmenter.device)
    store.set(f"method:{name}", {"signature": signature, "loads": loads})
    trimap = (store.get("refiner") or {}).get("parameters")
    hashes = {
        cfg.identifier: fingerprint({
            "configuration": asdict(cfg), "method": signature, "threshold": threshold,
            "boundary_policy": tolerance, "refinement": trimap if cfg.refined else None,
        })
        for cfg in configurations
    }
    quiet = performance is not None
    combined = getattr(args, "scenario", "E2-S1") == "E2-S3"
    batch = []
    totals = {}
    model_started = perf_counter()
    processed = set()
    overhead = Counter()
    def records(selected, execution, counters, *, first_index=1):
        return image_records(
            selected, dataset, dataset_root, configurations, segmenter, load_error, refiner,
            refiner_error, threshold, tolerance, log, execution, done, retain_dir=retain_dir,
            overall_offset=overall_offset, overall_total=overall_total, combined=combined,
            overhead=counters, first_index=first_index, sample_count=len(samples),
        )

    workers = configured_photo_workers(args, name, performance)
    if workers > 1:
        log.logger.info("%s | Photo workers=%d | 1 native CPU thread each", METHOD_NAMES[name], workers)
        repetitions = performance["repetitions"] if performance else 1
        pending = ((index, sample) for index, sample in enumerate(samples, 1)
                   if any((sample[0], rep) not in done for rep in range(1, repetitions + 1)))
        reserve = getattr(args, "min_available_ram_mib", None)
        rows_by_photo = concurrent_image_records(
            workers, lambda index, sample, execution, counters: records(
                [sample], execution, counters, first_index=index,
            ), pending, performance, overhead,
            can_overlap=(lambda: available_ram_mib() >= reserve) if reserve else None,
        )
    else:
        rows_by_photo = records(samples, performance, overhead)
    for rep, rows, tasks in rows_by_photo:
        for row in rows:
            config_id = row["configuration_id"]
            if row["status"] == "error" and not row.get("error_reason"):
                row["error_reason"] = "No failure detail reported by the adapter"
            row.update(
                method=name, checkpoint_id=checkpoint_id, checkpoint_sha256=checkpoint,
                config_hash=hashes[config_id], device=device,
                shared_mask_id=(
                    f"{dataset}:C0:{row['image_id']}:{name}" + (f":{rep}" if quiet else "")
                    if name in ("grabcut", "mbs") and row.get("base_ms") is not None else None
                ),
            )
            if quiet:
                row["repetition"] = rep
        write_started = perf_counter()
        if combined:
            batch.append((rep, rows))
            if rep == performance["repetitions"]:
                store.save_many(name, rows[0]["image_id"], batch)
                batch.clear()
        else:
            store.save(name, rows[0]["image_id"], rep, rows)
        overhead["journal_ms"] += (perf_counter() - write_started) * 1000
        processed.add(rows[0]["image_id"])
        for row in rows:
            quality = row.get("quality", {})
            if quality.get("status") == "error":
                log.logger.error("%s | QUALITY ERROR | %s: %s",
                                 tasks[row["configuration_id"]], quality.get("failure_stage"),
                                 quality.get("error_reason"))
            if quiet and row.get("total_ms") is not None:
                totals.setdefault(row["configuration_id"], []).append(row["total_ms"])
            log.result(
                tasks[row["configuration_id"]], row["status"], row.get("total_ms"),
                stage=row.get("failure_stage"), reason=row.get("error_reason"),
                quiet=quiet, repetition=rep if quiet else None,
            )
        if quiet and rep == performance["repetitions"]:
            for config_id, timings in totals.items():
                log.logger.info(
                    "%s | %d new repetitions | %.0f ms mean",
                    tasks[config_id], len(timings), sum(timings) / len(timings),
                    extra={"completed_stage": True},
                )
            totals.clear()
        log.active = None
    loads[-1]["block_memory"] = processing_memory(segmenter)
    loads[-1]["operational_ms"] = dict(overhead)
    if overhead:
        log.logger.info("%s | Operational time (ms) | %s", METHOD_NAMES[name],
                        " | ".join(f"{stage}={elapsed:.0f}" for stage, elapsed in overhead.items()))
    store.set(f"method:{name}", {"signature": signature, "loads": loads})
    log.model_finished(METHOD_NAMES[name], perf_counter() - model_started, len(processed))


def export_results(output, common, identity, store) -> int:
    configs = identity["configurations"]
    performance = identity["performance"] is not None
    files = identity["output_files"]
    methods = {cfg["method"] for cfg in configs.values()}
    methods = {name: store.get(f"method:{name}") for name in sorted(methods)}

    def export_view(results_file, pairs_file, *, timing, first_only=False):
        counts = {config_id: Counter() for config_id in configs}

        def batches():
            for batch in store.batches():
                if first_only and batch[0]["repetition"] != 1:
                    continue
                rows = []
                for row in batch:
                    clean = {k: v for k, v in row.items() if k != "quality"}
                    if first_only:
                        clean.update(row.get("quality", {}))
                    rows.append(clean)
                yield rows

        fields = FIELDS
        if identity["retain_c0_alpha"] and not timing:
            fields += ("source_sha256", "reference_sha256", "alpha_path", "alpha_sha256")
        pairs = ("image_id", "method", "configuration_id", "base_status", "refined_status")
        if timing:
            fields = tuple(field for field in fields if field not in METRICS)
            fields += ("repetition", "sampled_peak_rss_mib")
            pairs += ("repetition", "delta_total_ms")
        else:
            pairs += tuple(f"delta_{metric}" for metric in DELTA_FIELDS)

        def rows():
            for batch in batches():
                for row in batch:
                    counts[row["configuration_id"]][row["status"]] += 1
                    if row["status"] == "error":
                        counts[row["configuration_id"]][f"failed:{row['failure_stage']}"] += 1
                    yield {field: row.get(field) for field in fields}

        def deltas():
            for batch in batches():
                for delta in paired_deltas(batch, performance=timing):
                    if timing:
                        delta["repetition"] = batch[0]["repetition"]
                    yield delta

        write_csv(output / results_file, fields, rows())
        write_csv(output / pairs_file, pairs, deltas())
        return counts

    counts = export_view(files["results"], files["pairs"], timing=performance)
    quality_counts = None
    if identity["scenario"] == "E2-S3":
        quality_counts = export_view(files["quality"], files["quality_pairs"], timing=False, first_only=True)
    times = {config_id: [] for config_id in configs}
    for batch in store.batches():
        for row in batch:
            if row["status"] in SUCCESS and row.get("total_ms") is not None:
                times[row["configuration_id"]].append(row["total_ms"])
    timing_statistics = {key: {
        "count": len(values), "median_ms": median(values) if values else None,
        "mean_ms": fmean(values) if values else None,
        "sample_stddev_ms": stdev(values) if len(values) > 1 else None,
    } for key, values in times.items()}
    refiner = store.get("refiner") or {}
    write_json(output / common["outputs"]["effective_config"], {
        **identity, "methods": {
            name: info["signature"]["parameters"] if info else None for name, info in methods.items()
        },
        "classical_refinement": refiner.get("parameters"),
    })
    write_json(output / files["summary"], {
        "configurations": counts, "quality_configurations": quality_counts, "method_loads": methods,
        "closed_form_matting_load_ms": refiner.get("load_ms"),
        "closed_form_matting_load_times_ms": refiner.get("load_times_ms", []),
        "closed_form_matting_load_error": refiner.get("error"),
        "opencv_version": cv2.__version__,
        "timing_statistics": timing_statistics,
        "memory_scope": "Process lifetime high-water RSS and PyTorch peak allocated per model block.",
        "process_memory": processing_memory(None),
        "thread_limitations": "OpenCV and PyTorch configured explicitly; native libraries depend on startup environment and backend support.",
    })
    return sum(c["error"] for view in (counts, quality_counts or {}) for c in view.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Use an explicit new result directory.")
    parser.add_argument("--mode", choices=("technical_validation", "full_development", "final_evaluation"),
                        default="technical_validation")
    parser.add_argument("--configuration", action="append", default=[])
    parser.add_argument("--scenario", choices=("E2-S1", "E2-S2", "E2-S3"), default="E2-S1")
    parser.add_argument("--trimap-radius", type=int, help="Override the additional trimap radius in development.")
    parser.add_argument("--retain-c0-alpha", action="store_true", help="Opt in to verified E3 baseline reuse.")
    parser.add_argument("--resume", type=Path, help="Resume a run with the same options and inputs.")
    parser.add_argument("--warmup", type=int, help="E2-S2 untimed runs per method and session.")
    parser.add_argument("--repetitions", type=int, help="E2-S2 repetitions per image.")
    parser.add_argument("--threads", type=int, help="Concurrent methods (up to 3) and GrabCut photos in S1/S3; native timing threads in S2.")
    parser.add_argument("--min-available-ram-mib", type=int,
                        help="Minimum system RAM available before starting an overlapping method or GrabCut photo in E2-S1/S3.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="E2-S2 timing device.")
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="INFO")
    parser.add_argument(
        "--log-file", action=argparse.BooleanOptionalAction, default=True,
        help="Save execution.log in the run directory (enabled by default).",
    )
    subset = parser.add_mutually_exclusive_group(required=True)
    subset.add_argument("--image-id")
    subset.add_argument("--limit", type=int)
    subset.add_argument("--all", action="store_true")
    try:
        output, failures = run(parser.parse_args())
    except KeyboardInterrupt:
        return 130
    except (*PROCESSING_ERRORS, KeyError, TypeError, csv.Error, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"E2 failed: {exc}\n")
    print(f"E2 results: {output} ({failures} failed rows)")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
