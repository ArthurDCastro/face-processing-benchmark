#!/usr/bin/env python3
"""Audit an E2 numeric run without opening images or running inference."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from _e2_results import fingerprint

from face_processing_benchmark.evaluation.segmentation_metrics import boundary_identity, boundary_tolerance_px

METRICS = ("iou", "dice", "boundary_f1", "sad", "mse", "mae")
SUCCESS = ("ok", "skipped_uniform")
NEURAL = {"modnet", "birefnet_portrait"}
EXPECTED = {
    "grabcut": ("grabcut", False, "binary_mask"),
    "grabcut_closed_form_matting": ("grabcut", True, "alpha"),
    "mbs": ("mbs", False, "binary_mask"),
    "mbs_closed_form_matting": ("mbs", True, "alpha"),
    "modnet": ("modnet", False, "alpha"),
    "birefnet_portrait": ("birefnet_portrait", False, "foreground_probability_used_as_alpha"),
}


def unique_rows(path, key_factory, required=()):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: invalid CSV header")
        if not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required columns")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: invalid column count")
            key = key_factory(row)
            if key in rows:
                raise ValueError(f"{path}: duplicate result key {key}")
            rows[key] = row
    return rows


def number(value, name, maximum=None, *, signed=False):
    n = float(value)
    if not math.isfinite(n) or (not signed and n < 0) or (maximum is not None and n > maximum):
        raise ValueError(f"Invalid {name}: {value}")
    return n


def read_json(path):
    def reject(token):
        raise ValueError(f"{path}: invalid JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def validate(output: Path, *, require_final=False):
    config = read_json(output / "config.json")
    files = config["output_files"]
    summary = read_json(output / files["summary"])
    setup = config["environment"]
    if not all(setup.get(key) for key in ("cpu", "os", "python", "packages", "source_sha256")):
        raise ValueError("Missing hardware, software or source metadata")
    manifest = Path(config["manifest"])
    if manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Source manifest checksum changed")
    ids = config["image_ids"]
    configurations = config["configurations"]
    if not ids or len(set(ids)) != len(ids) or not configurations:
        raise ValueError("Invalid image or configuration selection")
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            source_ids = {row["id"] for row in csv.DictReader(stream, strict=True)}
        if not set(ids).issubset(source_ids) or (require_final and set(ids) != source_ids):
            raise ValueError("Selected IDs do not match the source manifest")
    for cid, spec in configurations.items():
        if (
            spec["identifier"] != cid
            or (spec["method"], spec["refined"], spec["semantics"]) != EXPECTED.get(cid)
        ):
            raise ValueError(f"Invalid configuration metadata: {cid}")
    dataset = {"technical_validation": "ppm100", "full_development": "ppm100", "final_evaluation": "p3m500np"}[config["mode"]]
    if config["dataset"] != dataset:
        raise ValueError("Dataset does not match the run mode")
    if require_final and (dataset != "p3m500np" or len(ids) != 500 or set(configurations) != EXPECTED.keys()):
        raise ValueError("Expected the full final selection of 500 images and six configurations")

    performance = config["performance"]
    scenarios = ("E2-S2", "E2-S3") if performance else ("E2-S1",)
    if config["scenario"] not in scenarios:
        raise ValueError("Scenario does not match the run settings")
    rows, failures = validate_view(
        output, config, summary, files["results"], files["pairs"], performance,
        summary["configurations"],
    )
    if config["scenario"] == "E2-S3":
        quality_rows, quality_failures = validate_view(
            output, config, summary, files["quality"], files["quality_pairs"], None,
            summary["quality_configurations"],
        )
        rows += quality_rows
        failures += quality_failures
    return len(ids), len(configurations), rows, failures


def validate_view(output, config, summary, results_file, pairs_file, performance, expected_counts):
    ids, configurations, dataset = config["image_ids"], config["configurations"], config["dataset"]
    repeats = performance["repetitions"] if performance else 1
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Invalid repetition count")

    def key(row):
        return row["image_id"], row["configuration_id"], int(row["repetition"]) if performance else 1

    fields = ("image_id", "configuration_id", "base_ms", "total_ms", "shared_mask_id")
    fields += ("repetition", "sampled_peak_rss_mib") if performance else METRICS
    results = unique_rows(output / results_file, key, fields)
    expected = set(product(ids, configurations, range(1, repeats + 1)))
    if results.keys() != expected:
        raise ValueError(f"Coverage mismatch: {len(expected - results.keys())} missing, "
                         f"{len(results.keys() - expected)} unexpected")
    counts = {cid: Counter() for cid in configurations}
    for (_, cid, _), row in results.items():
        spec = configurations[cid]
        if (
            row["condition"] != "C0" or row["dataset"] != dataset
            or row["method"] != spec["method"] or row["output_semantics"] != spec["semantics"]
        ):
            raise ValueError(f"Result identity mismatch: {key(row)}")
        load = summary["method_loads"][spec["method"]]["signature"]
        digest = fingerprint({
            "configuration": spec, "method": load, "threshold": config["threshold"],
            **boundary_identity(config),
            "refinement": config["classical_refinement"] if spec["refined"] else None,
        })
        if row["config_hash"] != digest or any(
            row[field] != (load[field] or "") for field in ("device", "checkpoint_id", "checkpoint_sha256")
        ):
            raise ValueError(f"Result configuration, device or checkpoint mismatch: {key(row)}")
        status = row["status"]
        counts[cid][status] += 1
        if status == "error":
            if not row["failure_stage"] or not row["error_reason"]:
                raise ValueError(f"Missing error detail: {key(row)}")
            counts[cid][f"failed:{row['failure_stage']}"] += 1
        elif status not in SUCCESS:
            raise ValueError(f"Unknown status: {key(row)}")
        else:
            if spec["method"] in NEURAL and (
                not load["checkpoint_id"] or len(load["checkpoint_sha256"] or "") != 64
            ):
                raise ValueError(f"Missing neural checkpoint identity: {key(row)}")
            if performance and row["device"].split(":")[0] != performance["device"]:
                raise ValueError(f"Mixed timing devices: {key(row)}")
            number(row["total_ms"], "total_ms")
            for field in ("image_width", "image_height"):
                if int(row[field]) < 1:
                    raise ValueError(f"Invalid image dimensions: {key(row)}")
            if not performance:
                if config.get("boundary_policy") is not None:
                    expected_tolerance = boundary_tolerance_px(
                        int(row["image_width"]), int(row["image_height"]), **config["boundary_policy"],
                    )
                    if float(row["boundary_tolerance_px"]) != expected_tolerance:
                        raise ValueError(f"Boundary tolerance differs from policy: {key(row)}")
                for field in ("sad", "mse", "mae"):
                    number(row[field], field, None if field == "sad" else 1)
                if config.get("metric_version"):
                    for field in ("iou", "dice"):
                        number(row[field], field, 1)
        for metric in METRICS:
            if row.get(metric):
                if performance:
                    raise ValueError(f"Quality metric in performance results: {key(row)}")
                number(row[metric], metric, None if metric == "sad" else 1)
        for field, value in row.items():
            if value and field.endswith(("_ms", "_mib")):
                number(value, field)
    if counts != expected_counts:
        raise ValueError("Summary counts do not match the results")

    metrics = ("total_ms",) if performance else (*METRICS, "total_ms")
    pairs = unique_rows(output / pairs_file, key, [f"delta_{metric}" for metric in metrics])
    paired_configs = {cid for cid, spec in configurations.items()
                      if spec["refined"] and spec["method"] in configurations}
    if pairs.keys() != {k for k in expected if k[1] in paired_configs}:
        raise ValueError("Paired result coverage mismatch")
    for (image, cid, rep), pair in pairs.items():
        method = configurations[cid]["method"]
        base, refined = results[image, method, rep], results[image, cid, rep]
        if (pair["method"], pair["base_status"], pair["refined_status"]) != (
            method, base["status"], refined["status"]
        ):
            raise ValueError(f"Paired identity mismatch: {key(pair)}")
        if any(base[field] != refined[field] for field in ("shared_mask_id", "base_ms")):
            raise ValueError(f"Pair used different initial masks: {key(pair)}")
        for metric in metrics:
            recorded = pair[f"delta_{metric}"]
            if all(row["status"] in SUCCESS and row.get(metric) for row in (base, refined)):
                expected_delta = float(refined[metric]) - float(base[metric])
                if not math.isclose(number(recorded, metric, signed=True), expected_delta, abs_tol=1e-12):
                    raise ValueError(f"Inconsistent paired delta: {key(pair)}")
            elif recorded:
                raise ValueError(f"Unexpected paired delta: {key(pair)}")
    return len(results), sum(c["error"] for c in counts.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    try:
        images, configurations, rows, errors = validate(args.run_dir, require_final=args.require_final)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error) as exc:
        parser.exit(1, f"E2 results invalid: {exc}\n")
    print(f"E2 results valid | {images} images | {configurations} configurations | "
          f"{rows} rows | {errors} recorded failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
