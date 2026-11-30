#!/usr/bin/env python3
"""Evaluate facial centering directly from the prepared LFW manifest."""

import argparse
import csv
import json
import hashlib
import sqlite3
from collections import defaultdict
import logging
from itertools import groupby
from math import hypot, isfinite
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter

import yaml
if __name__ == "__main__":
    from _benchmark_threads import configure_native_cpu

    configure_native_cpu()

import cv2
from _run_manifest import record_stage
from _e2_environment import environment
from _e2_results import fingerprint, journal, new_run_dir, sha256, write_csv, write_json
from create_test_samples import raw_file, read_samples
from prepare_e1_samples import preparation_fingerprint
from run_e2 import ROOT, load_yaml, read_rgb
from run_e3 import load_detector

from face_processing_benchmark.evaluation.e2 import PROCESSING_ERRORS, processing_memory
from face_processing_benchmark.evaluation.run_logging import LEVELS, Task, experiment_logging
from face_processing_benchmark.methods.alignment.cropping import CroppingAligner, CroppingConfig
from face_processing_benchmark.methods.alignment.padding import PaddingAligner, PaddingConfig
from face_processing_benchmark.methods.alignment.synthetic import render_variant, transform_point

DEFAULT_CONFIG = ROOT / "configs/experiments/e1_centering.yaml"
STRATEGIES = ("padding", "cropping")
FIELDS = (
    "image_id", "sample_id", "input_id", "scenario_id", "variant_id", "detector",
    "strategy", "seed", "rotation_deg", "scale", "offset_x", "offset_y", "detected",
    "face_count", "crop_valid", "error_px", "error_normalized", "success_15px",
    "success_normalized", "output_width", "output_height", "retained_area_ratio",
    "relative_face_scale", "artificial_pixels_ratio", "inference_ms", "alignment_ms",
    "total_ms", "process_peak_rss_mib", "output_image", "status", "failure_stage", "error_reason",
)


def selection(path, technical):
    experiment = load_yaml(path, "experiment")
    if (experiment["experiment_id"], experiment["dataset_id"]) != ("e1_centering", "lfw"):
        raise ValueError("Expected the E1 LFW protocol")
    paths = {key: ROOT / value for key, value in experiment["config_files"].items()}
    common = load_yaml(paths["common"], "common")
    lfw = load_yaml(paths["datasets"], "datasets")["datasets"]["lfw"]
    manifest = ROOT / experiment["sampling"]["manifest"]
    metadata = json.loads(manifest.with_suffix(".json").read_text())
    old_config = path.read_bytes().replace(
        b"normalized_success_threshold: 0.0212",
        b"normalized_success_threshold: null # TODO: Set the normalized threshold before evaluation.",
        1,
    )
    prepared = metadata.get("preparation_config_sha256")
    matches = (prepared == preparation_fingerprint(path) if prepared else
               metadata["experiment_config_sha256"] in (sha256(path), hashlib.sha256(old_config).hexdigest()))
    if metadata["manifest_sha256"] != sha256(manifest) or not matches:
        raise ValueError("E1 manifest or preparation configuration changed; regenerate the manifest")
    if metadata["seed"] != common["seed"]:
        raise ValueError("E1 manifest seed differs from the common configuration")
    source_manifest = ROOT / lfw["manifest"]
    if metadata["source_manifest_sha256"] != sha256(source_manifest):
        raise ValueError("E1 source manifest changed; regenerate the prepared manifest")
    by_image = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, strict=True):
            by_image[row["image_id"]].append(row)
    if len(by_image) != lfw["initial_sample_count"]:
        raise ValueError("E1 manifest does not contain the configured full sample")
    technical_path = (ROOT / common["paths"]["datasets_root"]) / "lfw/processed/test_samples.csv"
    ids = list(by_image)
    if technical:
        technical_rows = read_samples(technical_path)
        ids = [image_id for image_id, _, _ in technical_rows]
        if len(ids) != 20 or len(set(ids)) != 20 or any(
            image_id not in by_image or by_image[image_id][0]["image"] != image
            for image_id, image, _ in technical_rows
        ):
            raise ValueError("E1 prepared manifest does not cover the existing 20 technical sources")
    selected = {key: by_image[key] for key in ids}
    variants = [row["sample_id"] for rows in selected.values() for row in rows]
    if len(variants) != len(set(variants)):
        raise ValueError("Duplicate E1 sample identifier")
    return experiment, paths, common, selected, manifest, technical_path if technical else None


def score_alignment(result, reference, target, historical, threshold, strategy, source_shape):
    width, height = result.image.shape[:2][::-1]
    x, y = transform_point(result.matrix, reference)
    error = hypot(x - target[0] * width, y - target[1] * height)
    normalized = error / hypot(width, height)
    valid = 1 - result.padding_area_fraction
    _, _, face_width, face_height = result.transformed_face_box
    return {
        "error_px": error, "error_normalized": normalized,
        "success_15px": error <= historical if (width, height) == (500, 500) else None,
        "success_normalized": normalized <= threshold if threshold is not None else None,
        "output_width": width, "output_height": height,
        "retained_area_ratio": valid * width * height / (source_shape[0] * source_shape[1]),
        "artificial_pixels_ratio": 1 - valid,
        "relative_face_scale": face_width * face_height / (width * height),
        "crop_valid": True if strategy == "cropping" else None,
    }


def evaluate(transformed, detect, aligners, reference, target, historical, threshold, *, save=None):
    base = {"detected": False, "face_count": 0}
    start = perf_counter()
    try:
        result = detect(transformed)
        base.update(face_count=len(result.boxes), inference_ms=result.inference_ms)
        if result.status != "ok" or result.largest_face is None:
            raise ValueError(result.error_reason or "No face detected")
        base["detected"] = True
    except PROCESSING_ERRORS as exc:
        base.update(status="error", failure_stage="detection_failure", error_reason=str(exc))
    detection_ms = (perf_counter() - start) * 1000
    for strategy, aligner in aligners.items():
        row = {
            **base, "strategy": strategy, "total_ms": detection_ms,
            "success_normalized": False if threshold is not None else None,
            "crop_valid": False if strategy == "cropping" else None,
            "success_15px": False if strategy == "padding" and transformed.shape[:2] == (500, 500) else None,
        }
        if base["detected"]:
            start = perf_counter()
            try:
                aligned = aligner.align(transformed, result.largest_face)
                elapsed = (perf_counter() - start) * 1000
            except PROCESSING_ERRORS as exc:
                elapsed = (perf_counter() - start) * 1000
                row.update(status="error", failure_stage="padding_failure" if strategy == "padding" else "crop_failure",
                           error_reason=str(exc))
            else:
                row.update(score_alignment(
                    aligned, reference, target, historical, threshold, strategy, transformed.shape,
                ), status="ok")
                if save is not None:
                    try:
                        row["output_image"] = save(strategy, aligned.image)
                    except PROCESSING_ERRORS as exc:
                        row.update(status="error", failure_stage="image_export", error_reason=str(exc))
            row.update(alignment_ms=elapsed, total_ms=detection_ms + elapsed)
        yield row


def save_aligned(output, detector, input_id, strategy, rgb):
    key = fingerprint((detector, input_id, strategy))
    relative = Path("images") / detector / strategy / f"{key}.png"
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    try:
        if not cv2.imwrite(str(temporary), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not export aligned image: {relative}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return relative.as_posix()


def export(output, store, identity):
    rows = [row for batch in store.batches() for row in batch]
    write_csv(output / "per_image.csv", FIELDS, rows)
    summaries = []
    for detector in identity["detectors"]:
        for strategy in STRATEGIES:
            group = [r for r in rows if r["detector"] == detector and r["strategy"] == strategy]
            errors = [r["error_normalized"] for r in group if r["status"] == "ok"]
            successes = sum(r.get("success_normalized") is True for r in group)
            summaries.append({
                "detector": detector, "strategy": strategy, "rows": len(group),
                "detected": sum(r.get("detected", False) for r in group), "valid_outputs": len(errors),
                "median_normalized_error": median(errors) if errors else None,
                "normalized_success_rate": successes / len(group) if group and identity["threshold"] is not None else None,
            })
    fields = ("detector", "strategy", "rows", "detected", "valid_outputs",
              "median_normalized_error", "normalized_success_rate")
    write_csv(output / "summary.csv", fields, summaries)
    failures = sum(r["status"] == "error" for r in rows)
    write_json(output / "summary.json", {
        "expected_rows": identity["expected_rows"], "recorded_rows": len(rows), "failed_rows": failures,
        "process_memory": processing_memory(None), "opencv_threads": cv2.getNumThreads(),
        "detector_signatures": {name: store.get(f"detector:{name}") for name in identity["detectors"]},
    })
    return failures


def report_table(store, log):
    rows = [row for batch in store.batches() for row in batch]
    log.result_table(rows, rows, ("detector", "strategy"), "total_ms",
                     (("error_px", "Mean error (px)"), ("error_normalized", "Mean normalized error")))


def run(args):
    experiment, paths, common, selected, manifest, technical = selection(args.config, args.technical)
    canvas = experiment["synthetic_canvas"]
    size = canvas["width_px"], canvas["height_px"]
    target = tuple(canvas["target_center_fraction_xy"])
    metrics = experiment["evaluation"]
    threshold = metrics["normalized_success_threshold"]
    if threshold is not None and (type(threshold) not in (int, float) or not isfinite(threshold) or threshold < 0):
        raise ValueError("Invalid normalized centering threshold")
    historical = metrics["historical_success"]["max_error_px_inclusive"]
    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    identity = {
        "dataset": "lfw", "images": list(selected), "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "technical_sha256": sha256(technical) if technical else None,
        "config_sha256": {name: sha256(path) for name, path in (*paths.items(), ("e1", args.config))},
        "detectors": experiment["method_ids"], "strategies": STRATEGIES,
        "expected_rows": sum(map(len, selected.values())) * len(experiment["method_ids"]) * len(STRATEGIES),
        "environment": environment(ROOT), "threshold": threshold,
        "export_images": getattr(args, "export_images", True),
    }
    if args.resume:
        output = args.resume.resolve(strict=True)
    elif args.run_dir:
        output = new_run_dir(args.run_dir)
    else:
        root = ROOT / "results/e1_centering"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="run-", dir=root))
    cv2.setNumThreads(common["execution"]["threads"])
    aligners = {"padding": PaddingAligner(PaddingConfig(target)), "cropping": CroppingAligner(CroppingConfig(target))}
    with experiment_logging("E1", args.log_level, output / "execution.log" if args.log_file else None) as log:
        with journal(output, identity, resume=bool(args.resume)) as store:
            log.total = identity["expected_rows"]
            for batch in store.batches():
                log.completed += len(batch)
                log.failures += sum(row["status"] == "error" for row in batch)
            log.logger.info("Starting experiment | %d LFW sources | %d planned rows", len(selected), log.total)
            write_json(output / "config.json", identity)
            try:
                for model_index, detector in enumerate(identity["detectors"]):
                    done = store.done(detector)
                    if len(done) == len(selected):
                        continue
                    try:
                        model, signature, _ = load_detector(detector, paths["methods"], log)
                        detect = model.detect
                    except PROCESSING_ERRORS as exc:
                        reason = str(exc)
                        log.loaded(detector, 0, error=reason)
                        signature = {"error": reason}

                        def detect(_):
                            raise RuntimeError(reason)

                    previous = store.get(f"detector:{detector}")
                    if done and fingerprint(previous) != fingerprint(signature):
                        raise ValueError(f"Cannot resume: detector changed for {detector}")
                    store.set(f"detector:{detector}", signature)
                    model_started = perf_counter()
                    processed = 0
                    for index, (image_id, variants) in enumerate(selected.items(), 1):
                        if (image_id, 1) in done:
                            continue
                        rows = []
                        filename = variants[0]["image"]
                        task = Task(
                            index, len(selected), image_id, Path(filename).name, detector, "Synthetic",
                            overall=(model_index * len(selected) + index,
                                     len(identity["detectors"]) * len(selected)),
                        )
                        log.processing(task)
                        started = perf_counter()
                        try:
                            rgb = read_rgb(raw_file(dataset_root, "lfw", filename))
                            # Reuse geometry that is identical across scenario rows.
                            for _, grouped in groupby(sorted(variants, key=lambda r: r["input_id"]),
                                                      key=lambda r: r["input_id"]):
                                repeats = list(grouped)
                                first = repeats[0]
                                prepared = render_variant(rgb, first, size)
                                reference = float(first["reference_x"]), float(first["reference_y"])
                                def save(strategy, aligned):
                                    return save_aligned(output, detector, first["input_id"], strategy, aligned)

                                scores = list(evaluate(
                                    prepared, detect, aligners, reference, target, historical, threshold,
                                    save=save if identity["export_images"] else None,
                                ))
                                for variant in repeats:
                                    rows.extend(result_row(variant, detector, common["seed"], score)
                                                for score in scores)
                        except PROCESSING_ERRORS as exc:
                            rows = [result_row(v, detector, common["seed"], {
                                "strategy": strategy, "status": "error", "failure_stage": "input",
                                "error_reason": str(exc), "success_normalized": False if threshold is not None else None,
                            }) for v in variants for strategy in STRATEGIES]
                        store.save(detector, image_id, 1, rows)
                        processed += 1
                        failures = sum(row["status"] == "error" for row in rows)
                        log.completed += len(rows)
                        log.failures += failures
                        log.logger.log(
                            logging.WARNING if failures else logging.INFO,
                            "%s | %d combinations | %d failures | %.0f ms",
                            task, len(rows), failures, (perf_counter() - started) * 1000,
                            extra={"completed_stage": not failures},
                        )
                        for row in rows:
                            if row["status"] == "error":
                                log.logger.debug("%s | %s | %s: %s", task, row["sample_id"],
                                                 row["failure_stage"], row["error_reason"])
                        log.active = None
                    log.model_finished(detector, perf_counter() - model_started, processed)
                    del detect
                    model = None
            finally:
                failures = export(output, store, identity)
                record_stage(output, ROOT, (*paths.values(), args.config), identity)
            report_table(store, log)
            log.finish()
    return output, failures


def result_row(variant, detector, seed, score):
    keys = ("image_id", "sample_id", "input_id", "scenario_id", "variant_id",
            "rotation_deg", "scale", "offset_x", "offset_y")
    return {**{key: variant[key] for key in keys}, "detector": detector, "seed": seed, **score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--export-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-level", choices=LEVELS, default="INFO")
    parser.add_argument("--log-file", action=argparse.BooleanOptionalAction, default=True)
    try:
        output, failures = run(parser.parse_args())
    except KeyboardInterrupt:
        return 130
    except (*PROCESSING_ERRORS, KeyError, TypeError, csv.Error, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"E1 failed: {exc}\n")
    print(f"E1 results: {output} ({failures} failed rows)")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
