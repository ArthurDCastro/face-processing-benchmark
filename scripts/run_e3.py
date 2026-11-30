#!/usr/bin/env python3
"""Run the numeric E3 protocol with a single fixed detector."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np
import yaml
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

from face_processing_benchmark.evaluation.e2 import METRICS, PROCESSING_ERRORS, SUCCESS, evaluate_image
from face_processing_benchmark.evaluation.e3_geometry import (
    CONDITIONS,
    area,
    prepare_geometry,
    score_mask,
    transform_reference,
)
from face_processing_benchmark.evaluation.run_logging import LEVELS, Task, experiment_logging
from face_processing_benchmark.methods.alignment.cropping import CroppingAligner, CroppingConfig
from face_processing_benchmark.methods.alignment.padding import PaddingAligner, PaddingConfig

DEFAULT_CONFIG = ROOT / "configs/experiments/e3_preprocessing_effect.yaml"
DEFAULT_DETECTOR = "yunet"
DETECTORS = ("viola_jones", "hog_svm", "yunet", "scrfd")
FIELDS = tuple(field for field in E2_FIELDS if field not in METRICS) + (
    "detector_used", "detection_status", "detection_ms", "alignment_ms", "preprocessing_ms",
    "segmentation_ms", "pipeline_ms", "transform_id", "output_width", "output_height",
    "processed_pixels", "valid_region_pixels", "common_region_pixels", "common_bounds",
    "source_pixels_retained_ratio", "artificial_pixels_ratio", "c0_source",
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


def load_detector(name, path, log):
    log.loading(f"Detector {name}")
    started = perf_counter()
    config, build = detector_definition(name, path)
    artifact = getattr(config, "model_path", getattr(config, "cascade_path", None))
    signature = {"parameters": asdict(config), "checkpoint_sha256": sha256(artifact) if artifact else None}
    detector = build(config)
    elapsed = (perf_counter() - started) * 1000
    log.loaded(f"Detector {name}", elapsed, error=None)
    return detector, signature, elapsed


def cached_image(image_id, image, store, detector, aligners, log, task):
    key = f"geometry:{image_id}"
    geometry = store.get(key)
    if geometry is not None:
        if image.shape[:2][::-1] != tuple(geometry["source_size"]):
            raise ValueError("Source dimensions changed after geometry preparation")
        return geometry, {"C0": image}
    log.processing(task)
    geometry, aligned = prepare_geometry(image, detector(), aligners)
    for condition, shape in geometry["conditions"].items():
        if shape["status"] == "ok":
            shape["transform_id"] = fingerprint((image_id, condition, shape["matrix"], shape["output_size"]))
    store.set(key, geometry)
    return geometry, aligned


def condition_records(
    image_id, image, reference_path, geometry, aligned, aligners, configs,
    segmenter, model_error, refiner, refiner_error, identity, log, tasks, baseline,
    image_path,
):
    threshold, tolerance = identity["threshold"], identity["boundary_tolerance_px"]
    common = geometry["common_bounds"]
    detection = geometry["detection"]
    source_width, source_height = geometry["source_size"]

    @cache
    def reference():
        path = reference_path()
        if path == image_path:
            raise ValueError("Image and reference must be different files")
        return read_reference(path, image.shape[:2])

    for condition in CONDITIONS:
        shape = geometry["conditions"][condition]
        if condition != "C0":
            log.processing(tasks[condition, configs[0].identifier])
        result_rows = None
        output = aligned.pop(condition, None)
        if condition == "C0" and baseline is None:
            result_rows = [{
                "configuration_id": cfg.identifier, "output_semantics": cfg.semantics,
                "status": "unavailable", "failure_stage": "e2_baseline",
                "error_reason": "No verified E2-S1 alpha was supplied; C0 inference belongs to E2",
            } for cfg in configs]
        elif shape["status"] != "ok":
            result_rows = [error_record(cfg, shape["stage"], shape["error"]) for cfg in configs]
        elif model_error is not None:
            result_rows = [error_record(cfg, "model_load", model_error) for cfg in configs]
        elif output is None:
            try:
                result = aligners[condition].align(image, tuple(detection["box"]))
                if result.matrix.tolist() != shape["matrix"] or list(result.image.shape[:2][::-1]) != shape["output_size"]:
                    raise ValueError("Replayed geometry differs from journal")
                output = result.image
            except PROCESSING_ERRORS as exc:
                result_rows = [error_record(cfg, "alignment_replay", str(exc)) for cfg in configs]

        def evaluate(mask, transformed, full=None):
            return score_mask(
                mask, transformed, reference(), condition, shape, common,
                threshold=threshold, tolerance=tolerance, full=full,
            )

        if result_rows is None and condition == "C0" and baseline is not None:
            source_digest, reference_digest = sha256(image_path), sha256(reference_path())
            result_rows = []
            for cfg in configs:
                saved, alpha, full = baseline.prediction(
                    image_id, cfg, source_digest, reference_digest, image.shape[:2]
                )
                row = {key: saved[key] for key in E2_FIELDS if key not in METRICS}
                # Geometry and run identity come from the current execution; timings come from E2.
                row.update({key: float(row[key]) if row.get(key) else None for key in (
                    "total_ms", "base_ms", "preprocess_ms", "initialization_ms", "inference_ms",
                    "postprocess_ms", "trimap_ms", "refinement_ms", "process_peak_rss_mib", "peak_vram_mib",
                )})
                row.update(evaluate(alpha, reference(), full), c0_source=str(baseline.output))
                result_rows.append(row)
        elif result_rows is None:
            result_rows = list(evaluate_image(
                output, lambda: transform_reference(reference(), condition, shape),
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
                condition=condition, detector_used=identity["detector"]["method_id"],
                detection_status=detection["status"], detection_ms=detection["ms"],
                alignment_ms=align_ms, preprocessing_ms=prep_ms,
                segmentation_ms=segmentation, pipeline_ms=prep_ms + segmentation if segmentation is not None else None,
                transform_id=shape.get("transform_id"), image_width=source_width,
                image_height=source_height, output_width=output_width, output_height=output_height,
                processed_pixels=processed, valid_region_pixels=valid,
                common_region_pixels=area(common), common_bounds=json.dumps(common),
                source_pixels_retained_ratio=(
                    area(shape.get("source_bounds")) / (source_width * source_height)
                    if processed else None
                ),
                artificial_pixels_ratio=1 - valid / processed if processed else None,
            )
        yield from result_rows
        del output


def export(output, store, identity):
    rows = [row for batch in store.batches() for row in batch]
    counts = Counter((r["condition"], r["configuration_id"], r["status"]) for r in rows)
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
        "detector": store.get("detector"),
        "detector_load_ms": store.get("detector_load_ms"),
        "memory_scope": "Process lifetime peak RSS; PyTorch allocated peak per segmentation.",
    })
    return sum(row["status"] == "error" for row in rows)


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
    if detector_id not in DETECTORS:
        raise ValueError("Select one fixed detector with --detector or the E3 YAML")
    selection = ("provisional" if args.detector or not detector_settings.get("method_id")
                 else detector_settings.get("selection_status", "provisional"))
    evidence = detector_settings.get("selection_evidence") if selection == "selected_by_e1" else None
    if selection not in ("provisional", "selected_by_e1") or (selection == "selected_by_e1" and not evidence):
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
    tolerance = (e2["evaluation"]["final_boundary_tolerance_px"] if args.mode == "final_evaluation"
                 else e2["classical_refinement"]["development_boundary_tolerance_px"])
    if not finite_number(threshold) or not 0 < threshold <= 1:
        raise ValueError("Expected a binary threshold in (0, 1]")
    if not finite_number(tolerance) or tolerance < 0:
        raise ValueError("Set the E2 Boundary F1 tolerance for the selected mode before E3")
    block_size = len(samples) if args.block_size is None else args.block_size
    if block_size < 1:
        raise ValueError("Block size must be positive")
    configs = {cfg.identifier: asdict(cfg) for group in groups.values() for cfg in group}
    identity = {
        "schema_version": 1, "experiment_id": "e3_preprocessing_effect", "mode": args.mode,
        "dataset": dataset, "manifest": str(manifest), "manifest_sha256": sha256(manifest),
        "image_ids": [s[0] for s in samples], "input_metadata_sha256": input_identity(samples, dataset_root, dataset),
        "threshold": threshold, "boundary_tolerance_px": tolerance, "environment": environment(ROOT),
        "methods": list(groups), "configurations": configs, "block_size": block_size,
        "detector": {"method_id": detector_id, "selection_status": selection, "e1_evidence": evidence},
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
    with experiment_logging("E3", args.log_level, output / "execution.log" if args.log_file else None) as log:
        log.logger.info("Run directory: %s | Detector: %s (%s)", output, detector_id, selection)
        baseline = Baseline(args.e2_run, identity) if args.e2_run else None
        identity["baseline"] = baseline.identity if baseline else "e2_baseline_unavailable"
        if baseline is not None and baseline.config["scenario"] == "E2-S3":
            cv2.setNumThreads(baseline.config["performance"]["threads"])
        if baseline is None:
            log.logger.warning("C0 results and paired deltas unavailable without verified E2-S1 alpha")
        with journal(output, identity, resume=bool(args.resume)) as store:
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
                    loaded, signature, elapsed = load_detector(detector_id, paths["methods"], log)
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
                )
            finally:
                failures = export(output, store, identity)
            report_table(store, log)
            log.finish()
    return output, failures


def process_blocks(
    args, log, store, identity, samples, dataset_root, methods_path, registry, seed,
    groups, done, aligners, detector, baseline,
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

    size = identity["block_size"]
    dataset = identity["dataset"]
    model_times = Counter()
    model_images = Counter()
    last_pending = {
        name: max((i for i, sample in enumerate(samples, 1) if (sample[0], 1) not in done[name]), default=0)
        for name in groups
    }
    for start in range(0, len(samples), size):
        block = list(enumerate(samples[start:start + size], start + 1))
        for model_index, (name, configs) in enumerate(groups.items()):
            selected = [(index, sample) for index, sample in block if (sample[0], 1) not in done[name]]
            if not selected:
                continue
            log.loading(METHOD_NAMES[name])
            started = perf_counter()
            segmenter = model_error = parameters = checkpoint_id = None
            try:
                definition = method_definition(name, registry, methods_path, seed)
                config = definition.config
                if baseline is not None and baseline.config["scenario"] == "E2-S3" and name in ("modnet", "birefnet_portrait"):
                    import torch

                    performance = baseline.config["performance"]
                    torch.set_num_threads(performance["threads"])
                    config = replace(config, device=performance["device"])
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
            if baseline is not None:
                baseline.check_method(name, signature, configs, refiner_parameters)
            previous = store.get(f"method:{name}")
            if previous and fingerprint(previous["signature"]) != fingerprint(signature):
                raise ValueError(f"Cannot continue: runtime, parameters or checkpoint changed for {name}")
            store.set(f"method:{name}", {
                "signature": signature,
                "loads": [
                    *((previous or {}).get("loads") or []),
                    {"load_ms": elapsed, "error": model_error},
                ],
            })
            model_started = perf_counter()
            for index, (image_id, relative_image, relative_reference) in selected:
                overall = (
                    start * len(groups) + model_index * len(block) + index - start,
                    len(samples) * len(groups),
                )
                tasks = {
                    (condition, cfg.identifier): Task(
                        index, len(samples), image_id, Path(relative_image).name,
                        METHOD_NAMES[name], condition, "Closed-Form Matting" if cfg.refined else None,
                        overall=overall,
                    ) for condition in CONDITIONS for cfg in configs
                }
                first_task = tasks["C0", configs[0].identifier]
                log.active = first_task
                try:
                    source = raw_file(dataset_root, dataset, relative_image)
                    image = read_rgb(source)
                except PROCESSING_ERRORS as exc:
                    rows = [dict(error_record(cfg, "image_read", str(exc)), condition=condition)
                            for condition in CONDITIONS for cfg in configs]
                else:
                    geometry, aligned = cached_image(
                        image_id, image, store, detector, aligners, log,
                        Task(index, len(samples), image_id, Path(relative_image).name,
                             f"Detector {identity['detector']['method_id']}", "C1/C2", overall=overall),
                    )

                    @cache
                    def reference_path():
                        return raw_file(dataset_root, dataset, relative_reference)

                    rows = list(condition_records(
                        image_id, image, reference_path, geometry, aligned, aligners, configs,
                        segmenter, model_error, refiner, refiner_error, identity, log, tasks, baseline,
                        source,
                    ))
                    del image, aligned
                for row in rows:
                    row.update(
                        image_id=image_id, dataset=dataset, method=name, device=signature["device"],
                        detector_used=identity["detector"]["method_id"],
                        checkpoint_id=checkpoint_id, checkpoint_sha256=signature["checkpoint_sha256"],
                        config_hash=fingerprint((
                            identity["configuration_sha256"], row["configuration_id"], signature,
                            row["condition"], row.get("transform_id"),
                        )),
                    )
                    if name in ("grabcut", "mbs") and row.get("base_ms") is not None:
                        row["shared_mask_id"] = f"{dataset}:{image_id}:{row['condition']}:{name}"
                store.save(name, image_id, 1, rows)
                for row in rows:
                    log.result(
                        tasks[row["condition"], row["configuration_id"]],
                        row["status"], row.get("pipeline_ms"),
                        stage=row.get("failure_stage"), reason=row.get("error_reason"),
                    )
                log.active = None
            model_times[name] += perf_counter() - model_started
            model_images[name] += len(selected)
            if selected[-1][0] == last_pending[name]:
                log.model_finished(METHOD_NAMES[name], model_times[name], model_images[name])
            del segmenter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--e2-config", type=Path, default=E2_CONFIG)
    parser.add_argument("--mode", choices=("technical_validation", "full_development", "final_evaluation"),
                        default="technical_validation")
    parser.add_argument("--detector", choices=DETECTORS, help="Override the default YuNet detector (provisional).")
    parser.add_argument("--configuration", action="append", default=[])
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Use an explicit new result directory.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="INFO")
    parser.add_argument("--log-file", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--e2-run", type=Path, help="Use verified retained E2-S1 alpha for C0.")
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
