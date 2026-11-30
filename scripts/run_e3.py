#!/usr/bin/env python3
"""Run the numeric E3 protocol with a single fixed detector."""

import argparse
import csv
import json
import sqlite3
import sys
import os
import signal
from collections import Counter
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

if __name__ == "__main__":
    from _benchmark_threads import configure_native_cpu

    configure_native_cpu()

import cv2
import numpy as np
import yaml
from _benchmark_threads import THREAD_VARIABLES, configure_torch_cpu
from _e3_pipeline import preparation_process, prepared_window, receive
from _e3_prepared import PreparedImages
from _e3_profile import PaddingCache, Timings, native_libraries, resources
from _run_manifest import METRIC_VERSION, record_stage
from _e2_environment import environment, input_identity
from _e2_results import fingerprint, journal, new_run_dir, sha256, write_csv, write_json
from _e3_baseline import Baseline
from create_test_samples import raw_file, read_samples, unique_candidates
from run_e2 import (
    DEFAULT_CONFIG as E2_CONFIG,
    FIELDS as E2_FIELDS,
    METHOD_NAMES,
    ROOT,
    error_record,
    finite_number,
    load_refiner,
    load_yaml,
    method_definition,
    modnet_source_identity,
    read_reference,
    read_rgb,
    runtime_signature,
    select_configurations,
)

from face_processing_benchmark.evaluation.e2 import METRICS, PROCESSING_ERRORS, SUCCESS, evaluate_image, processing_memory
from face_processing_benchmark.evaluation.e3_geometry import (
    CONDITIONS,
    area,
    prepare_geometry,
    score_mask,
    transform_reference,
)
from face_processing_benchmark.evaluation.segmentation_metrics import boundary_tolerance_px
from face_processing_benchmark.evaluation.run_logging import LEVELS, Task, experiment_logging
from face_processing_benchmark.methods.alignment.cropping import CroppingAligner, CroppingConfig
from face_processing_benchmark.methods.alignment.padding import PaddingAligner, PaddingConfig

DEFAULT_CONFIG = ROOT / "configs/experiments/e3_preprocessing_effect.yaml"
DEFAULT_DETECTOR = "yunet"
DETECTORS = ("viola_jones", "hog_svm", "yunet", "scrfd")
FIELDS = tuple(field for field in E2_FIELDS if field not in METRICS) + (
    "detector_used", "detection_status", "detection_ms", "alignment_ms", "preprocessing_ms",
    "segmentation_ms", "pipeline_ms", "transform_id", "output_width", "output_height",
    "processed_pixels", "valid_region_pixels", "common_region_pixels", "common_region_status", "common_region_reason", "common_bounds",
    "source_pixels_retained_ratio", "source_pixels_lost_ratio", "artificial_pixels_ratio", "c0_source", "alpha_path", "alpha_sha256",
    *(f"{metric}_{scope}" for scope in ("full", "common") for metric in METRICS),
)
TRANSFORM_FIELDS = (
    "image_id", "condition", "transform_id", "detection_status", "face_box", "matrix",
    "source_bounds", "valid_bounds", "common_bounds", "source_width", "source_height",
    "output_width", "output_height", "detection_ms", "alignment_ms", "status", "error",
)


def detector_definition(name, path):
    if name == "viola_jones":
        from face_processing_benchmark.methods.detection.classical.haar_cascade import (
            ViolaJonesConfig, ViolaJonesDetector,
        )

        return ViolaJonesConfig.from_yaml(path, ROOT), ViolaJonesDetector
    if name == "hog_svm":
        from face_processing_benchmark.methods.detection.classical.hog_svm import (
            HogSvmConfig, HogSvmDetector,
        )

        return HogSvmConfig.from_yaml(path), HogSvmDetector
    if name == "yunet":
        from face_processing_benchmark.methods.detection.deep_learning.yunet import (
            YuNetConfig, YuNetDetector,
        )

        return YuNetConfig.from_yaml(path, ROOT), YuNetDetector
    from face_processing_benchmark.methods.detection.deep_learning.scrfd import ScrfdConfig, ScrfdDetector

    return ScrfdConfig.from_yaml(path, ROOT), ScrfdDetector


def load_detector(name, path, log, *, threads=None):
    log.loading(f"Detector {name}")
    started = perf_counter()
    config, build = detector_definition(name, path)
    artifact = getattr(config, "model_path", getattr(config, "cascade_path", None))
    signature = {"parameters": asdict(config), "checkpoint_sha256": sha256(artifact) if artifact else None}
    detector = build(config, threads=threads) if name == "scrfd" and threads is not None else build(config)
    elapsed = (perf_counter() - started) * 1000
    log.loaded(f"Detector {name}", elapsed, error=None)
    return detector, signature, elapsed


def identify_transforms(image_id, geometry):
    for condition, shape in geometry["conditions"].items():
        if shape["status"] == "ok":
            shape["transform_id"] = fingerprint((image_id, condition, shape["matrix"], shape["output_size"]))


def cached_image(image_id, image, store, detector, aligners, log, task, timings=None):
    key = f"geometry:{image_id}"
    geometry = store.get(key)
    if geometry is not None:
        if image.shape[:2][::-1] != tuple(geometry["source_size"]):
            raise ValueError("Source dimensions changed after geometry preparation")
        return geometry, {"C0": image}
    log.processing(task)
    geometry, aligned = prepare_geometry(image, detector(), aligners, timings=timings)
    identify_transforms(image_id, geometry)
    store.set(key, geometry)
    return geometry, aligned


def condition_records(
    image_id, image, reference_path, geometry, aligned, aligners, configs,
    segmenter, model_error, refiner, refiner_error, identity, log, tasks, baseline,
    image_path, padding_cache=None, padding_key=None, profile=None, prepared=None, photo=None,
):
    threshold = identity["threshold"]
    tolerance = boundary_tolerance_px(*geometry["source_size"], **identity["boundary_policy"])
    common = geometry["common_bounds"]
    detection = geometry["detection"]
    source_width, source_height = geometry["source_size"]

    @cache
    def baseline_digests():
        if photo is not None and "digests" in photo:
            return photo["digests"]
        digests = sha256(image_path), sha256(reference_path())
        if photo is not None:
            photo["digests"] = digests
        return digests

    @cache
    def reference():
        if photo is not None and "reference" in photo:
            return photo["reference"]
        path = reference_path()
        if path == image_path:
            raise ValueError("Image and reference must be different files")
        alpha = (read_reference(path, image.shape[:2]) if profile is None else
                 profile["image"].call("reference_read_ms", read_reference, path, image.shape[:2]))
        if photo is not None:
            photo["reference"] = alpha
        return alpha

    for condition in CONDITIONS:
        shape = geometry["conditions"][condition]
        timings = None if profile is None else profile[condition]
        condition_started = perf_counter() if timings is not None else None
        if condition != "C0":
            log.processing(tasks[condition, configs[0].identifier])
        result_rows = None
        output = aligned.pop(condition, None)
        if condition == "C1" and output is None and padding_cache is not None:
            restore_args = (padding_key, image, shape)
            output = (padding_cache.restore(*restore_args) if timings is None else
                      timings.call("padding_cache_lookup_ms", padding_cache.restore, *restore_args))
            if timings is not None:
                timings.values["padding_cache_hit"] = output is not None
        if condition == "C0" and baseline is None:
            result_rows = [{
                "configuration_id": cfg.identifier, "output_semantics": cfg.semantics,
                "status": "unavailable", "failure_stage": "e2_baseline",
                "error_reason": "No verified E2-S1 alpha was supplied; C0 inference belongs to E2",
            } for cfg in configs]
        elif shape["status"] != "ok":
            result_rows = [error_record(cfg, shape["stage"], shape["error"]) for cfg in configs]
        elif model_error is not None and condition != "C0":
            result_rows = [error_record(cfg, "model_load", model_error) for cfg in configs]
        elif output is None and prepared is not None:
            args = (image_id, condition, geometry)
            output = (prepared.read(*args) if timings is None else
                      timings.call("prepared_read_ms", prepared.read, *args))
        elif output is None:
            try:
                align = aligners[condition].align
                box = tuple(detection["box"])
                result = (align(image, box) if timings is None else
                          timings.call("render_replay_ms", align, image, box))
                if result.matrix.tolist() != shape["matrix"] or list(result.image.shape[:2][::-1]) != shape["output_size"]:
                    raise ValueError("Replayed geometry differs from journal")
                output = result.image
                del result
            except PROCESSING_ERRORS as exc:
                result_rows = [error_record(cfg, "alignment_replay", str(exc)) for cfg in configs]

        if condition == "C1" and padding_cache is not None:
            padding_cache.retain(padding_key, output, shape)

        def transformed_reference():
            original = reference()
            if timings is not None:
                return timings.call("reference_transform_ms", transform_reference, original, condition, shape)
            return transform_reference(original, condition, shape)

        def evaluate(mask, transformed, full=None):
            return score_mask(
                mask, transformed, reference() if common else None, condition, shape, common,
                threshold=threshold, tolerance=tolerance, full=full, timings=timings,
            )

        if result_rows is None and condition == "C0" and baseline is not None:
            result_rows = []
            for cfg in configs:
                saved = baseline.rows.get((image_id, cfg.identifier))
                if saved is not None and saved["status"] == "error":
                    result_rows.append(dict(error_record(cfg, "e2_baseline", saved["error_reason"]),
                                            c0_source=str(baseline.output)))
                    continue
                prediction_args = (image_id, cfg, *baseline_digests(), image.shape[:2])
                saved, alpha, full = (baseline.prediction(*prediction_args) if timings is None else
                                      timings.call("baseline_read_verify_ms", baseline.prediction, *prediction_args))
                row = {key: saved[key] for key in E2_FIELDS if key not in METRICS}
                # Geometry and run identity come from the current execution; timings come from E2.
                row.update({key: float(row[key]) if row.get(key) else None for key in (
                    "total_ms", "base_ms", "preprocess_ms", "initialization_ms", "inference_ms",
                    "postprocess_ms", "trimap_ms", "refinement_ms", "process_peak_rss_mib", "peak_vram_mib",
                )})
                row.update(evaluate(alpha, None, full), c0_source=str(baseline.output),
                           alpha_path=saved["alpha_path"], alpha_sha256=saved["alpha_sha256"])
                result_rows.append(row)
                del alpha
        elif result_rows is None:
            result_rows = list(evaluate_image(
                output, transformed_reference,
                segmenter=segmenter, configurations=configs, refiner=refiner,
                refiner_error=refiner_error, threshold=threshold, boundary_tolerance_px=tolerance,
                score=evaluate,
                before_refinement=lambda cfg: log.processing(tasks[condition, cfg.identifier]),
            ))
        output_width, output_height = shape.get("output_size", (None, None))
        valid = area(shape.get("valid_bounds"))
        processed = output_width * output_height if output_width is not None else None
        for row in result_rows:
            align_ms = shape.get("alignment_ms")
            prep_ms = 0.0 if condition == "C0" else detection["ms"] + (align_ms or 0)
            segmentation = row.get("total_ms")
            row.update(
                condition=condition, boundary_tolerance_px=tolerance, detector_used=identity["detector"]["method_id"],
                detection_status=detection["status"], detection_ms=detection["ms"],
                alignment_ms=align_ms, preprocessing_ms=prep_ms,
                segmentation_ms=segmentation, pipeline_ms=prep_ms + segmentation if segmentation is not None else None,
                transform_id=shape.get("transform_id"), image_width=source_width,
                image_height=source_height, output_width=output_width, output_height=output_height,
                processed_pixels=processed, valid_region_pixels=valid,
                common_region_pixels=area(common), common_bounds=json.dumps(common),
                common_region_status="ok" if area(common) else "invalid",
                common_region_reason=None if area(common) else "empty_common_region",
                source_pixels_retained_ratio=(
                    area(shape.get("source_bounds")) / (source_width * source_height)
                    if processed else None
                ),
                source_pixels_lost_ratio=(1 - area(shape.get("source_bounds")) / (source_width * source_height)
                                          if processed else None),
                artificial_pixels_ratio=1 - valid / processed if processed else None,
            )
        if timings is not None:
            timings.values["condition_wall_ms"] = (perf_counter() - condition_started) * 1000
        yield from result_rows
        del output


def export(output, store, identity):
    rows = [row for batch in store.batches() for row in batch]
    counts = Counter((r["condition"], r["configuration_id"], r["status"]) for r in rows)
    profiling = identity.get("profile", False)
    if profiling:
        export_started = perf_counter()
        write_csv(output / "per_image_condition.csv", FIELDS,
                  ({key: value for key, value in row.items() if key != "_profile"} for row in rows))
    else:
        write_csv(output / "per_image_condition.csv", FIELDS, rows)
    indexed = {(r["image_id"], r["configuration_id"], r["condition"]): r for r in rows}
    comparisons = []
    for (image, cfg, condition), row in indexed.items():
        if condition == "C0":
            continue
        base = indexed[image, cfg, "C0"]
        comparable = (
            row["status"] in SUCCESS and base["status"] in SUCCESS
            and bool(row.get("common_region_pixels"))
        )
        comparisons.append({
            "image_id": image, "configuration_id": cfg, "condition": condition,
            "baseline_status": base["status"], "condition_status": row["status"],
            "paired_eligible": comparable,
            **{f"delta_{key}": float(row[key] - base[key])
               if comparable and row.get(key) is not None and base.get(key) is not None else None
               for key in (f"{metric}_common" for metric in METRICS)},
        })
    write_csv(output / "paired_differences.csv", (
        "image_id", "configuration_id", "condition", "baseline_status", "condition_status",
        "paired_eligible", *(f"delta_{metric}_common" for metric in METRICS),
    ), comparisons)

    def transforms():
        for image in identity["image_ids"]:
            g = store.get(f"geometry:{image}")
            if not g:
                recorded = [r for r in rows if r["image_id"] == image]
                if recorded and all(r["failure_stage"] == "image_read" for r in recorded):
                    for condition in CONDITIONS:
                        yield dict(image_id=image, condition=condition, status="error",
                                   error=recorded[0]["error_reason"])
                continue
            for condition, shape in g["conditions"].items():
                yield {
                    "image_id": image, "condition": condition, "transform_id": shape.get("transform_id"),
                    "detection_status": g["detection"]["status"],
                    "face_box": json.dumps(g["detection"]["box"]),
                    "matrix": json.dumps(shape.get("matrix")),
                    "source_bounds": json.dumps(shape.get("source_bounds")),
                    "valid_bounds": json.dumps(shape.get("valid_bounds")),
                    "common_bounds": json.dumps(g["common_bounds"]),
                    "source_width": g["source_size"][0], "source_height": g["source_size"][1],
                    "output_width": shape.get("output_size", [None, None])[0],
                    "output_height": shape.get("output_size", [None, None])[1],
                    "detection_ms": g["detection"]["ms"], "alignment_ms": shape.get("alignment_ms"),
                    "status": shape["status"], "error": shape.get("error"),
                }

    write_csv(output / "transformations.csv", TRANSFORM_FIELDS, transforms())
    write_json(output / "summary.json", {
        "expected_rows": len(identity["image_ids"]) * len(identity["configurations"]) * 3,
        "recorded_rows": len(rows),
        "counts": [{"condition": c, "configuration_id": cfg, "status": status, "count": count}
                   for (c, cfg, status), count in sorted(counts.items())],
        "paired_eligible": sum(row["paired_eligible"] for row in comparisons),
        "methods": {method: store.get(f"method:{method}") for method in identity["methods"]},
        "refiner_loads": store.get("refiner_loads") or [],
        "classical_refinement": (store.get("refiner") or {}).get("parameters"),
        "detector": store.get("detector"),
        "detector_load_ms": store.get("detector_load_ms"),
        "memory_scope": "Process lifetime high-water RSS and PyTorch peak allocated per model block.",
        "process_memory": processing_memory(None),
    })
    if profiling:
        export_profile(output, rows, store, (perf_counter() - export_started) * 1000)
    return sum(row["status"] == "error" for row in rows)


def export_profile(output, rows, store, export_ms):
    fields = ("image_id", "method", "stages_ms", "journal_write_ms", "resources_before",
              "resources_after", "padding_cache_bytes")
    entries = []
    for row in rows:
        profile = row.get("_profile")
        if profile is None:
            continue
        method, image = row["method"], row["image_id"]
        entries.append(dict(image_id=image, method=method,
                            journal_write_ms=store.get(f"profile_io:{method}:{image}"),
                            **{key: json.dumps(value) if isinstance(value, dict) else value
                               for key, value in profile.items()}))
    started = perf_counter()
    write_csv(output / "profile.csv", fields, entries)
    ids = sorted({entry["image_id"] for entry in entries})
    write_csv(output / "preparation_profile.csv", ("image_id", "stages_ms", "resources"), (
        {"image_id": image, "stages_ms": json.dumps(geometry["preparation_profile"]),
         "resources": json.dumps(geometry.get("preparation_resources"))}
        for image in ids if (geometry := store.get(f"geometry:{image}")) and "preparation_profile" in geometry
    ))
    write_json(output / "profile_summary.json", {
        "scientific_export_ms": export_ms,
        "profile_write_ms": (perf_counter() - started) * 1000,
        "runtime_before": store.get("profile_start"),
        "runtime_after": resources(), "native_libraries": native_libraries(),
        "timing_join": "Join profile.csv to per_image_condition.csv by image_id and method",
    })

def report_table(store, log):
    rows = [row for batch in store.batches() for row in batch if row["condition"] != "C0"]
    log.result_table(rows, rows, ("configuration_id", "condition"), "pipeline_ms",
                     (("iou_common", "Mean IoU common"), ("boundary_f1_common", "Mean BF1 common"),
                      ("iou_full", "Mean IoU full")))


def run(args):
    experiment = load_yaml(args.config, "experiment")
    e2 = load_yaml(args.e2_config, "experiment")
    if (experiment["experiment_id"], e2["experiment_id"]) != (
        "e3_preprocessing_effect", "e2_background_removal",
    ):
        raise ValueError("Expected the E3 and E2 experiment configurations")
    paths = {key: ROOT / value for key, value in experiment["config_files"].items()}
    if experiment["config_files"] != e2["config_files"]:
        raise ValueError("E3 and E2 must use the same common, dataset and method registries")
    common = load_yaml(paths["common"], "common")
    datasets = load_yaml(paths["datasets"], "datasets")["datasets"]
    registry = load_yaml(paths["methods"], "methods")
    groups = select_configurations(e2, args.configuration)
    mode = e2["modes"][args.mode]
    dataset = mode["dataset_id"]
    manifest = ROOT / mode.get("manifest", datasets[dataset]["manifest"])
    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    samples = read_samples(manifest)
    if (
        not samples or len(unique_candidates(samples)) != len(samples)
        or any(not image.strip() or not matte.strip() for _, image, matte in samples)
        or {Path(image) for _, image, _ in samples} & {Path(matte) for _, _, matte in samples}
    ):
        raise ValueError(f"{manifest}: expected unique image/reference pairs")
    if args.mode == "final_evaluation" and len(samples) != datasets[dataset]["expected_manifest_rows"]["exact"]:
        raise ValueError("Final manifest has an unexpected sample count")
    if args.image_id is not None:
        samples = [sample for sample in samples if sample[0] == args.image_id]
        if not samples:
            raise ValueError(f"Unknown image ID: {args.image_id}")
    elif args.limit is not None:
        if not 1 <= args.limit <= len(samples):
            raise ValueError("Requested limit is outside the manifest")
        samples = samples[:args.limit]

    preprocessing = experiment["preprocessing"]
    detector_settings = preprocessing["detector"]
    detector_id = args.detector or detector_settings.get("method_id") or DEFAULT_DETECTOR
    if args.mode == "final_evaluation" and (
        detector_id != "yunet" or detector_settings.get("selection_status") != "fixed"
    ):
        raise ValueError("Final E3 requires the fixed YuNet detector")
    if detector_id not in DETECTORS:
        raise ValueError("Select one fixed detector with --detector or the E3 YAML")
    selection = ("provisional" if (args.detector and args.detector != detector_settings.get("method_id")) or not detector_settings.get("method_id")
                 else detector_settings.get("selection_status", "provisional"))
    evidence = detector_settings.get("selection_evidence") if selection == "selected_by_e1" else None
    if selection not in ("fixed", "provisional", "selected_by_e1") or (selection == "selected_by_e1" and not evidence):
        raise ValueError("Record the E1 evidence before marking a detector as selected by E1")
    if (
        experiment["conditions"]["C1"]["canvas_policy"] != "fixed_source_size"
        or experiment["conditions"]["C1"]["padding_rule"] != "existing_enlarged_blurred_rgb"
        or experiment["conditions"]["C2"]["crop_rule"]
        != "largest_centered_source_aspect_ratio_containing_face"
        or experiment["reference_geometry"]["alpha_interpolation"] != "bilinear_padding_exact_crop"
        or experiment["reference_geometry"]["artificial_pixel_reference_policy"]
        != "zero_for_full_output_excluded_from_common"
        or experiment["evaluation"]["common_region_mapping"]
        != "source_intersection_with_full_bilinear_support"
        or experiment["evaluation"]["paired_failure_policy"]
        != "retain_all_rows_require_valid_pair_and_nonempty_common_region"
    ):
        raise ValueError("Unsupported configured E3 geometry or evaluation policy")
    target = tuple(preprocessing["target_center_fraction_xy"])
    aligners = {
        "C1": PaddingAligner(PaddingConfig(target, **preprocessing["padding_parameters"])),
        "C2": CroppingAligner(CroppingConfig(target)),
    }
    threshold = common["policies"]["segmentation"]["binary_threshold"]
    tolerance = common["policies"]["segmentation"]["metrics"]["boundary_f1"]["tolerance"]
    if not finite_number(threshold) or not 0 < threshold <= 1:
        raise ValueError("Expected a binary threshold in (0, 1]")
    boundary_tolerance_px(1, 1, **tolerance)
    queue_size = getattr(args, "queue_size", 10)
    if not 1 <= queue_size <= 10:
        raise ValueError("--queue-size must be between 1 and 10")
    block_size = len(samples) if args.block_size is None else args.block_size
    if block_size < 1:
        raise ValueError("Block size must be positive")
    profile_enabled = getattr(args, "profile", False)
    cache_mib = getattr(args, "padding_cache_mib", None)
    if cache_mib is not None and cache_mib < 0:
        raise ValueError("--padding-cache-mib must be nonnegative")
    configs = {cfg.identifier: asdict(cfg) for group in groups.values() for cfg in group}
    identity = {
        "schema_version": 1, "experiment_id": "e3_preprocessing_effect", "mode": args.mode,
        "dataset": dataset, "manifest": str(manifest), "manifest_sha256": sha256(manifest),
        "image_ids": [s[0] for s in samples], "input_metadata_sha256": input_identity(samples, dataset_root, dataset),
        "threshold": threshold, "boundary_policy": tolerance, "metric_version": METRIC_VERSION,
        "environment": environment(ROOT),
        "methods": list(groups), "configurations": configs, "block_size": block_size,
        "profile": profile_enabled, "padding_cache_mib": cache_mib, "queue_size": queue_size,
        "detector": {
            "method_id": detector_id, "selection_status": selection, "e1_evidence": evidence,
            "selection_basis": detector_settings.get("selection_basis") if selection == "fixed" else None,
        },
        "alignment": {key: asdict(aligner.config) for key, aligner in aligners.items()},
        "reference_geometry": experiment["reference_geometry"],
        "configuration_sha256": {
            "e2": sha256(args.e2_config), "e3": sha256(args.config),
            **{key: sha256(path) for key, path in paths.items()},
            **{name: sha256(ROOT / registry["methods"][name]["config_file"])
               for name in groups.keys() & {"modnet", "birefnet_portrait"}},
        },
    }
    if "modnet" in groups:
        path = ROOT / registry["methods"]["modnet"]["config_file"]
        identity["modnet_source_sha256"] = modnet_source_identity(path)
    if args.resume:
        output = args.resume.resolve(strict=True)
    elif getattr(args, "run_dir", None):
        output = new_run_dir(args.run_dir)
    else:
        root = args.output_root or ROOT / "results/e3_preprocessing_effect"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="run-", dir=root))
    cv2.setNumThreads(common["execution"]["threads"])
    with experiment_logging("E3", args.log_level, output / "execution.log" if args.log_file else None) as log:
        log.logger.info("Run directory: %s | Detector: %s (%s)", output, detector_id, selection)
        baseline = Baseline(args.e2_run, identity) if args.e2_run else None
        if baseline is not None:
            failed = baseline.preflight(identity["image_ids"], configs)
            log.logger.info("Verified E2 C0 ledger | %s | %d recorded failures", baseline.output, failed)
            if failed:
                log.logger.warning("Paired comparisons are unavailable for %d E2 failures", failed)
        elif getattr(args, "require_c0", False) or args.mode == "final_evaluation":
            raise ValueError("C0 required: run E2-S1 or E2-S3 with --retain-c0-alpha and pass --e2-run RUN_DIR")
        identity["baseline"] = baseline.identity if baseline else "e2_baseline_unavailable"
        if baseline is not None and baseline.config["scenario"] == "E2-S3":
            cv2.setNumThreads(baseline.config["performance"]["threads"])
        if baseline is None:
            log.logger.warning("C1/C2 only: C0 and paired deltas unavailable. Pass --e2-run with E2 retained alpha.")
        runtime_resources = resources()
        log.logger.info("CPU threads | OpenCV=%d | native limits=%s | OS threads=%s | PID=%d",
                        cv2.getNumThreads(), {key: os.environ.get(key) for key in THREAD_VARIABLES},
                        runtime_resources.get("os_threads"), runtime_resources["pid"])
        if cv2.getNumThreads() != 1:
            log.logger.warning("E3 OpenCV is using %d threads from the run configuration", cv2.getNumThreads())
        with journal(output, identity, resume=bool(args.resume)) as store:
            if profile_enabled and store.get("profile_start") is None:
                store.set("profile_start", resources())
            log.start(len(samples), len(configs) * 3)
            if selection == "provisional":
                log.logger.warning("The fixed E3 detector is provisional")
            done = {method: store.done(method) for method in groups}
            log.completed = sum(len(done[m]) * len(groups[m]) * 3 for m in groups)
            log.failures = sum(row["status"] == "error" for batch in store.batches() for row in batch)
            write_json(output / "config.json", identity)

            @cache
            def detector():
                try:
                    options = {"threads": 1} if detector_id == "scrfd" else {}
                    loaded, signature, elapsed = load_detector(detector_id, paths["methods"], log, **options)
                    if options:
                        log.logger.info("ONNX Runtime CPU threads | intra-op=1 | inter-op=1 | sequential")
                    detect = loaded.detect
                except PROCESSING_ERRORS as exc:
                    error = str(exc)
                    log.loaded(f"Detector {detector_id}", 0, error=error)
                    signature, elapsed = {"error": error}, None

                    def detect(_image):
                        raise RuntimeError(error)

                previous = store.get("detector")
                if previous and fingerprint(previous) != fingerprint(signature):
                    raise ValueError("Cannot resume: detector parameters, checkpoint or availability changed")
                store.set("detector", signature)
                store.set("detector_load_ms", elapsed)
                return detect

            try:
                process_blocks(
                    args, log, store, identity, samples, dataset_root, paths["methods"],
                    registry, common["seed"], groups, done, aligners, detector, baseline,
                    PreparedImages(output / "prepared_rgb") if cache_mib is None else None,
                )
            finally:
                failures = export(output, store, identity)
                methods = (ROOT / registry["methods"][name]["config_file"]
                           for name in sorted(groups.keys() & {"modnet", "birefnet_portrait"}))
                record_stage(output, ROOT, (*paths.values(), args.config, args.e2_config, *methods), identity)
            report_table(store, log)
            log.finish()
    return output, failures


def load_engine(name, configs, registry, methods_path, seed, baseline, refiner_parameters,
                refiner_error, log, store, identity):
    log.loading(METHOD_NAMES[name])
    memory_before = resources() if identity["profile"] else None
    started = perf_counter()
    segmenter = model_error = parameters = checkpoint_id = None
    try:
        definition = method_definition(name, registry, methods_path, seed)
        config = definition.config
        if name in ("modnet", "birefnet_portrait"):
            import torch

            timing = baseline.config["performance"] if baseline is not None else None
            configure_torch_cpu(torch, timing["threads"] if timing else 1, log.logger)
            if timing:
                config = replace(config, device=timing["device"])
        parameters, checkpoint_id = asdict(config), definition.checkpoint_id
        segmenter = definition.build(config)
        signature = runtime_signature(parameters, checkpoint_id, segmenter)
    except PROCESSING_ERRORS as exc:
        model_error = str(exc)
        segmenter = None
        signature = runtime_signature(parameters, checkpoint_id, None)
    elapsed = (perf_counter() - started) * 1000
    log.loaded(
        METHOD_NAMES[name], elapsed, error=model_error, device=signature["device"],
        fallback=getattr(segmenter, "cuda_fallback_reason", None),
    )
    if baseline is not None and model_error is None:
        baseline.check_method(name, signature, configs, refiner_parameters,
                              check_refiner=refiner_error is None)
    previous = store.get(f"method:{name}")
    if previous and fingerprint(previous["signature"]) != fingerprint(signature):
        raise ValueError(f"Cannot continue: runtime, parameters or checkpoint changed for {name}")
    if identity["profile"]:
        log.logger.info("%s | runtime resources %s | native libraries %s",
                        METHOD_NAMES[name], resources(), native_libraries())
    else:
        log.logger.info("%s | OS threads=%s", METHOD_NAMES[name], resources().get("os_threads"))
    loads = [*((previous or {}).get("loads") or []), {
        "load_ms": elapsed, "error": model_error, "loading_memory": processing_memory(segmenter, after_loading=True),
    }]
    if memory_before is not None:
        loads[-1].update(resources_before=memory_before, resources_after=resources())
    if signature["device"] and signature["device"].startswith("cuda"):
        segmenter.torch.cuda.reset_peak_memory_stats(segmenter.device)
    store.set(f"method:{name}", {"signature": signature, "loads": loads})
    return segmenter, model_error, signature, loads


def run_photo_method(index, sample, overall, sample_count, name, configs, segmenter, model_error,
                     signature, dataset_root, identity, store, detector, aligners, refiner,
                     refiner_error, log, baseline, padding_cache=None, prepared=None,
                     prepare_error=None, photo=None):
    image_id, relative_image, relative_reference = sample
    dataset = identity["dataset"]
    tasks = {
        (condition, cfg.identifier): Task(
            index, sample_count, image_id, Path(relative_image).name,
            METHOD_NAMES[name], condition, "Closed-Form Matting" if cfg.refined else None,
            overall=overall,
        ) for condition in CONDITIONS for cfg in configs
    }
    first_task = tasks["C0", configs[0].identifier]
    log.active = first_task
    timings = {stage: Timings() for stage in ("image", *CONDITIONS)} if identity["profile"] else None
    before = resources() if timings is not None else None
    batch_started = perf_counter() if timings is not None else None
    try:
        if prepare_error is not None:
            raise ValueError(prepare_error)
        if photo is not None and "image" in photo:
            source, image = photo["image"]
        else:
            source = raw_file(dataset_root, dataset, relative_image)
            image = read_rgb(source) if timings is None else timings["image"].call("read_ms", read_rgb, source)
            if photo is not None:
                photo["image"] = source, image
    except PROCESSING_ERRORS as exc:
        rows = [dict(error_record(cfg, "image_read", str(exc)), condition=condition)
                for condition in CONDITIONS for cfg in configs]
    else:
        geometry, aligned = cached_image(
            image_id, image, store, detector, aligners, log,
            Task(index, sample_count, image_id, Path(relative_image).name,
                 f"Detector {identity['detector']['method_id']}", "C1/C2", overall=overall),
            None if timings is None else timings["image"],
        )
        padding_key = None
        if padding_cache is not None:
            info = source.stat()
            padding_key = (image_id, source, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

        @cache
        def reference_path():
            return raw_file(dataset_root, dataset, relative_reference)

        rows = list(condition_records(
            image_id, image, reference_path, geometry, aligned, aligners, configs,
            segmenter, model_error, refiner, refiner_error, identity, log, tasks, baseline,
            source, padding_cache, padding_key, timings, prepared, photo,
        ))
        del image, aligned
    for row in rows:
        effective_signature = (
            baseline.summary["method_loads"][name]["signature"]
            if row.get("alpha_sha256") else signature
        )
        row.setdefault("common_region_status", "invalid")
        row.setdefault("common_region_reason", "empty_common_region")
        row.update(
            image_id=image_id, dataset=dataset, method=name, device=effective_signature["device"],
            detector_used=identity["detector"]["method_id"],
            checkpoint_id=effective_signature["checkpoint_id"],
            checkpoint_sha256=effective_signature["checkpoint_sha256"],
            config_hash=fingerprint((
                identity["configuration_sha256"], row["configuration_id"], effective_signature,
                row["condition"], row.get("transform_id"),
            )),
        )
        if name in ("grabcut", "mbs") and row.get("base_ms") is not None:
            row["shared_mask_id"] = f"{dataset}:{image_id}:{row['condition']}:{name}"
    if timings is not None:
        timings["image"].values["batch_wall_before_write_ms"] = (perf_counter() - batch_started) * 1000
        rows[0]["_profile"] = {
            "stages_ms": {key: timer.values for key, timer in timings.items()},
            "resources_before": before, "resources_after": resources(),
            "padding_cache_bytes": padding_cache.used_bytes if padding_cache else 0,
        }
        write_started = perf_counter()
    store.save(name, image_id, 1, rows)
    if timings is not None:
        store.set(f"profile_io:{name}:{image_id}", (perf_counter() - write_started) * 1000)
    for row in rows:
        log.result(
            tasks[row["condition"], row["configuration_id"]],
            row["status"], row.get("pipeline_ms"),
            stage=row.get("failure_stage"), reason=row.get("error_reason"),
        )
    log.active = None


def prepare_worker(requests, replies, settings, aligners, directory):
    """Own the detector and RGB preparation. Send metadata only to the consumer."""
    from multiprocessing import parent_process
    from types import SimpleNamespace

    if parent_process() is not None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        cv2.setNumThreads(settings["threads"])
        prepared = PreparedImages(directory)
        detector_id = settings["detector"]
        started = perf_counter()
        try:
            quiet = SimpleNamespace(loading=lambda *_: None, loaded=lambda *_, **__: None)
            options = {"threads": 1} if detector_id == "scrfd" else {}
            model, signature, _ = load_detector(detector_id, settings["methods_path"], quiet, **options)
            detect = model.detect
            detector_error = None
        except PROCESSING_ERRORS as exc:
            detector_error = str(exc)
            signature = {"error": detector_error}

            def detect(_):
                raise RuntimeError(detector_error)

        replies.send(("detector", (signature, (perf_counter() - started) * 1000, detector_error, resources())))
        while (job := requests.recv()) is not None:
            if "jobs" in settings:
                job = job, settings["jobs"][job]
            _, sample = job
            image_id, relative_image, _ = sample
            metadata = prepared.metadata(image_id)
            if metadata.is_file():
                geometry = json.loads(metadata.read_text(encoding="utf-8"))
            else:
                timer = Timings() if settings["profile"] else None
                try:
                    source = raw_file(settings["dataset_root"], settings["dataset"], relative_image)
                    image = read_rgb(source) if timer is None else timer.call("read_ms", read_rgb, source)
                except PROCESSING_ERRORS as exc:
                    replies.send(("photo", (job, None, str(exc))))
                    continue
                geometry, aligned = prepare_geometry(image, detect, aligners, timings=timer)
                identify_transforms(image_id, geometry)
                geometry["prepared_rgb"] = (
                    prepared.write(image_id, aligned) if timer is None else
                    timer.call("prepared_write_ms", prepared.write, image_id, aligned)
                )
                if timer is not None:
                    geometry["preparation_profile"] = timer.values
                    geometry["preparation_resources"] = resources()
                write_json(metadata, geometry)
                del image, aligned
            replies.send(("photo", (job, geometry, None)))
    except Exception as exc:
        replies.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        requests.close()
        replies.close()


def process_queue(log, store, identity, samples, dataset_root, methods_path, registry, seed,
                  groups, done, aligners, baseline, prepared, refiner, refiner_error,
                  refiner_parameters):
    pending = []
    for index, sample in enumerate(samples, 1):
        if all((sample[0], 1) in done[name] for name in groups):
            prepared.discard((sample[0],))
        else:
            pending.append((index, sample))
    if not pending:
        return
    capacity = identity["queue_size"]
    settings = dict(detector=identity["detector"]["method_id"], threads=cv2.getNumThreads(),
                    methods_path=methods_path, dataset_root=dataset_root, dataset=identity["dataset"],
                    profile=identity["profile"], jobs=dict(pending))
    log.logger.info("Preparing the initial window | %d/%d photos", min(capacity, len(pending)), capacity)
    engines = {}
    times, counts = Counter(), Counter()
    with preparation_process(prepare_worker, settings, aligners, prepared.directory) as (sender, receiver):
        kind, (signature, elapsed, error, runtime) = receive(receiver)
        if kind != "detector":
            raise ValueError("Expected E3 detector identification")
        previous = store.get("detector")
        if previous and fingerprint(previous) != fingerprint(signature):
            raise ValueError("Cannot resume: detector parameters, checkpoint or availability changed")
        store.set("detector", signature)
        store.set("detector_load_ms", elapsed)
        log.loaded(f"Detector {settings['detector']}", elapsed, error=error)
        log.logger.info("Preparation process | PID=%s | OpenCV threads=%d | OS threads=%s",
                        runtime["pid"], settings["threads"], runtime.get("os_threads"))
        def log_prefill(index, total, ready):
            _, sample = ready[0]
            log.logger.info("Preparing [%d/%d] | %s | %s", index, total, sample[0],
                            "READ ERROR" if ready[2] is not None else "READY")

        window = prepared_window(settings["jobs"], capacity, sender, receiver, on_prefill=log_prefill)
        for (index, sample), geometry, prepare_error in window:
            image_id = sample[0]
            if geometry is not None:
                store.set(f"geometry:{image_id}", geometry)
            if not engines:
                log.logger.info("Initial preparation window ready | Loading segmentation models")
                for name, configs in groups.items():
                    if len(done[name]) < len(samples):
                        engines[name] = load_engine(
                            name, configs, registry, methods_path, seed, baseline, refiner_parameters,
                            refiner_error, log, store, identity,
                        )
            photo = {}
            for offset, (name, configs) in enumerate(groups.items(), 1):
                if (image_id, 1) in done[name]:
                    continue
                segmenter, model_error, method_signature, loads = engines[name]
                if method_signature["device"] and method_signature["device"].startswith("cuda"):
                    segmenter.torch.cuda.reset_peak_memory_stats(segmenter.device)
                started = perf_counter()
                run_photo_method(
                    index, sample, ((index - 1) * len(groups) + offset, len(samples) * len(groups)),
                    len(samples), name, configs, segmenter, model_error, method_signature,
                    dataset_root, identity, store, None, aligners, refiner, refiner_error, log,
                    baseline, prepared=prepared, prepare_error=prepare_error, photo=photo,
                )
                memory = processing_memory(segmenter)
                previous_peak = loads[-1].get("block_memory", {})
                loads[-1]["block_memory"] = {key: max(value, previous_peak.get(key, 0))
                                            for key, value in memory.items()}
                times[name] += perf_counter() - started
                counts[name] += 1
            del photo
            prepared.discard((image_id,))
    for name, (_, _, signature, loads) in engines.items():
        store.set(f"method:{name}", {"signature": signature, "loads": loads})
        log.model_finished(METHOD_NAMES[name], times[name], counts[name])


def process_blocks(
    args, log, store, identity, samples, dataset_root, methods_path, registry, seed,
    groups, done, aligners, detector, baseline, prepared=None,
):
    from types import SimpleNamespace

    refiner = refiner_error = refiner_parameters = None
    if any(
        cfg.refined and len(done[name]) < len(samples)
        for name, configs in groups.items() for cfg in configs
    ):
        refiner, refiner_error, elapsed, refiner_parameters = load_refiner(
            SimpleNamespace(config=args.e2_config), groups, methods_path, log,
        )
        signature = {"parameters": refiner_parameters, "error": refiner_error}
        previous = store.get("refiner")
        if previous and fingerprint(previous) != fingerprint(signature):
            raise ValueError("Cannot resume: refinement parameters or availability changed")
        store.set("refiner", signature)
        store.set("refiner_loads", [*(store.get("refiner_loads") or []), elapsed])
        numba = sys.modules.get("numba")
        if numba is not None:
            numba.set_num_threads(1)
            log.logger.info("Numba CPU threads | active limit=%d", numba.get_num_threads())

    if prepared is not None:
        process_queue(log, store, identity, samples, dataset_root, methods_path, registry, seed,
                      groups, done, aligners, baseline, prepared, refiner, refiner_error,
                      refiner_parameters)
        return

    size = identity["block_size"]
    model_times = Counter()
    model_images = Counter()
    last_pending = {
        name: max((i for i, sample in enumerate(samples, 1) if (sample[0], 1) not in done[name]), default=0)
        for name in groups
    }
    for start in range(0, len(samples), size):
        block = list(enumerate(samples[start:start + size], start + 1))
        padding_cache = PaddingCache(identity["padding_cache_mib"] * 1024**2) if identity["padding_cache_mib"] else None
        for model_index, (name, configs) in enumerate(groups.items()):
            selected = [(index, sample) for index, sample in block if (sample[0], 1) not in done[name]]
            if not selected:
                continue
            segmenter, model_error, signature, loads = load_engine(
                name, configs, registry, methods_path, seed, baseline, refiner_parameters,
                refiner_error, log, store, identity,
            )
            model_started = perf_counter()
            for index, (image_id, relative_image, relative_reference) in selected:
                overall = (
                    start * len(groups) + model_index * len(block) + index - start,
                    len(samples) * len(groups),
                )
                run_photo_method(
                    index, (image_id, relative_image, relative_reference), overall, len(samples),
                    name, configs, segmenter, model_error, signature, dataset_root, identity,
                    store, detector, aligners, refiner, refiner_error, log, baseline, padding_cache,
                )
            model_times[name] += perf_counter() - model_started
            model_images[name] += len(selected)
            if selected[-1][0] == last_pending[name]:
                log.model_finished(METHOD_NAMES[name], model_times[name], model_images[name])
            loads[-1]["block_memory"] = processing_memory(segmenter)
            del segmenter
            if identity["profile"]:
                loads[-1]["resources_after_model_release"] = resources()
            store.set(f"method:{name}", {"signature": signature, "loads": loads})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--e2-config", type=Path, default=E2_CONFIG)
    parser.add_argument("--mode", choices=("technical_validation", "full_development", "final_evaluation"),
                        default="technical_validation")
    parser.add_argument("--detector", choices=DETECTORS, help="Override the default YuNet detector (provisional).")
    parser.add_argument("--configuration", action="append", default=[])
    parser.add_argument("--block-size", type=int, help="Block size in the legacy per-model benchmark.")
    parser.add_argument("--queue-size", type=int, default=10, help="Prepared photo window (1–10).")
    parser.add_argument("--profile", action="store_true", help="Record detailed timings and resource samples.")
    parser.add_argument("--padding-cache-mib", type=int, help="Benchmark the previous render-per-model path with this RAM cache size; 0 disables its cache.")
    parser.add_argument("--require-c0", action="store_true", help="Reject execution without a verified E2 baseline.")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Use an explicit new result directory.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="INFO")
    parser.add_argument("--log-file", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--e2-run", type=Path, help="Use verified retained E2-S1 or E2-S3 alpha for C0.")
    subset = parser.add_mutually_exclusive_group(required=True)
    subset.add_argument("--image-id")
    subset.add_argument("--limit", type=int)
    subset.add_argument("--all", action="store_true")
    try:
        output, failures = run(parser.parse_args())
    except KeyboardInterrupt:
        return 130
    except (*PROCESSING_ERRORS, KeyError, TypeError, csv.Error, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"E3 failed: {exc}\n")
    print(f"E3 results: {output} ({failures} failed rows)")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
