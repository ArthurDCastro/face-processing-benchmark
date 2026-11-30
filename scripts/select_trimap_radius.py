#!/usr/bin/env python3
"""Select a shared trimap radius using only the full PPM-100 development set."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from types import SimpleNamespace

import cv2
from _e2_results import fingerprint, sha256, write_csv, write_json
from _run_manifest import input_content_digest
from create_test_samples import raw_file, read_samples, unique_candidates
from run_e2 import (DEFAULT_CONFIG, ROOT, error_record, load_refiner, load_yaml,
                    method_definition, read_reference, read_rgb)
from face_processing_benchmark.evaluation.e2 import Configuration, PROCESSING_ERRORS, SUCCESS, evaluate_image
from face_processing_benchmark.evaluation.run_logging import experiment_logging
from face_processing_benchmark.evaluation.segmentation_metrics import boundary_tolerance_px

RADII = (4, 8, 12)
METHODS = ("grabcut", "mbs")
TIE_TOLERANCE = 1e-12
FIELDS = ("image_id", "method", "radius", "status", "iou", "boundary_f1", "base_ms",
          "trimap_ms", "refinement_ms", "failure_stage", "error_reason")


def valid_score(value):
    return value is not None and math.isfinite(value) and 0 <= value <= 1

def summarize(rows):
    grouped = defaultdict(dict)
    failures = Counter()
    exclusions = Counter()
    for row in rows:
        method, radius = row["method"], row["radius"]
        radii = grouped[method, row["image_id"]]
        if radius in radii:
            raise ValueError("Duplicate image/method/radius")
        radii[radius] = row
        if row["status"] not in SUCCESS:
            failures[method, radius, row.get("failure_stage"), row.get("error_reason")] += 1
    common = defaultdict(list)
    boundary_common = defaultdict(list)
    for (method, _), radii in grouped.items():
        if all(radius in radii and radii[radius]["status"] in SUCCESS
               and valid_score(radii[radius].get("iou")) for radius in RADII):
            common[method].append(radii)
            if all(valid_score(radii[radius].get("boundary_f1")) for radius in RADII):
                boundary_common[method].append(radii)
            else:
                exclusions[method, "undefined_boundary_f1"] += 1
        else:
            exclusions[method, "missing_failed_or_undefined_iou"] += 1
    scores = []
    for radius in RADII:
        methods = {}
        for method in METHODS:
            ious = [entry[radius]["iou"] for entry in common[method]]
            edges = [entry[radius]["boundary_f1"] for entry in boundary_common[method]]
            methods[method] = {"n": len(ious), "boundary_n": len(edges),
                               "iou": mean(ious) if ious else None,
                               "boundary_f1": mean(edges) if edges else None}

        def joint(metric):
            values = [methods[method][metric] for method in METHODS]
            return mean(values) if all(value is not None for value in values) else None

        scores.append(dict(radius=radius, methods=methods, score=joint("iou"),
                           boundary_f1=joint("boundary_f1")))
    candidates = [row for row in scores if row["score"] is not None]
    if candidates:
        best = max(row["score"] for row in candidates)
        candidates = [row for row in candidates if math.isclose(row["score"], best, rel_tol=0,
                                                                abs_tol=TIE_TOLERANCE)]
        edges = [row["boundary_f1"] for row in candidates if row["boundary_f1"] is not None]
        if edges:
            candidates = [row for row in candidates if row["boundary_f1"] is not None
                          and math.isclose(row["boundary_f1"], max(edges), rel_tol=0,
                                           abs_tol=TIE_TOLERANCE)]
    return {
        "selected_radius": min(row["radius"] for row in candidates) if candidates else None,
        "criterion": "Maximize mean of the two method IoU means, then joint Boundary F1, then smallest radius",
        "absolute_tie_tolerance": TIE_TOLERANCE, "scores": scores,
        "failures": [dict(method=m, radius=r, stage=s, reason=e, count=n)
                     for (m, r, s, e), n in failures.items()],
        "exclusions": [dict(method=m, reason=r, count=n) for (m, r), n in exclusions.items()],
    }



def selection_identity():
    experiment = load_yaml(DEFAULT_CONFIG, "experiment")
    del experiment["classical_refinement"]["trimap"]["unknown_band_radius_px"]
    paths = {name: ROOT / path for name, path in experiment["config_files"].items()}
    dataset = load_yaml(paths["datasets"], "datasets")["datasets"]["ppm100"]
    manifest = ROOT / dataset["manifest"]
    common = load_yaml(paths["common"], "common")
    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    source = ROOT / "src/face_processing_benchmark"
    code = [
        Path(__file__), ROOT / "scripts/run_e2.py", source / "evaluation/e2.py",
        source / "evaluation/segmentation_metrics.py", *sorted(
            (source / "methods/segmentation/classical").glob("*.py"),
        ),
    ]
    spec = {"ppm100": {"manifest": str(manifest), "dataset": "ppm100",
                       "image_ids": [image for image, *_ in read_samples(manifest)]}}
    return {"dataset": "ppm100", "manifest_sha256": sha256(manifest),
            "development_content_sha256": input_content_digest(dataset_root, spec),
            "configuration_sha256": {key: sha256(path) for key, path in paths.items()},
            "sweep_config_sha256": fingerprint(experiment),
            "implementation_sha256": fingerprint({str(path.relative_to(ROOT)): sha256(path) for path in code})}


def validate_selection(path):
    from validate_e2_results import read_json, unique_rows

    result = read_json(path)
    identity = selection_identity()
    rows_path = path.with_name("per_image.csv")
    if (result.get("image_count") != 100 or any(result.get(key) != v for key, v in identity.items())
            or result.get("per_image_sha256") != sha256(rows_path)):
        raise ValueError("Selection artifact differs from the development protocol")
    rows = unique_rows(rows_path, lambda row: (row["image_id"], row["method"], int(row["radius"])))
    experiment = load_yaml(DEFAULT_CONFIG, "experiment")
    datasets = load_yaml(ROOT / experiment["config_files"]["datasets"], "datasets")["datasets"]
    ids = {image_id for image_id, *_ in read_samples(ROOT / datasets["ppm100"]["manifest"])}
    if rows.keys() != {(image, method, radius) for image in ids for method in METHODS for radius in RADII}:
        raise ValueError("Selection does not cover all PPM-100 image/method/radius combinations")
    normalized = [{**row, "radius": int(row["radius"]), **{
        key: float(row[key]) if row[key] else None for key in ("iou", "boundary_f1")
    }} for row in rows.values()]
    computed = summarize(normalized)
    if any(result[key] != computed[key] for key in ("scores", "selected_radius")) or (
        computed["selected_radius"] not in RADII
    ):
        raise ValueError("Selection result does not match the development measurements")
    return computed["selected_radius"]

def run(output_root):
    from functools import cache

    experiment = load_yaml(DEFAULT_CONFIG, "experiment")
    paths = {name: ROOT / path for name, path in experiment["config_files"].items()}
    common = load_yaml(paths["common"], "common")
    registry = load_yaml(paths["methods"], "methods")
    dataset = load_yaml(paths["datasets"], "datasets")["datasets"]["ppm100"]
    manifest = ROOT / dataset["manifest"]
    samples = read_samples(manifest)
    if (len(samples) != 100 or len(unique_candidates(samples)) != 100
            or any(not source.strip() or not matte.strip() for _, source, matte in samples)
            or {Path(source) for _, source, _ in samples} & {Path(matte) for _, _, matte in samples}):
        raise ValueError("Expected 100 distinct PPM-100 image/reference pairs")
    if tuple(experiment["classical_refinement"]["development_unknown_band_radii_px"]) != RADII:
        raise ValueError("Unexpected development trimap radii")
    provenance = selection_identity()
    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    metrics = common["policies"]["segmentation"]["metrics"]
    threshold = common["policies"]["segmentation"]["binary_threshold"]
    configurations = tuple(Configuration(str(radius), "", True, "alpha") for radius in RADII)
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=output_root))
    rows = []
    cv2.setNumThreads(common["execution"]["threads"])
    with experiment_logging("TRIMAP", "INFO", output / "execution.log") as log:
        log.start(len(samples), len(METHODS) * len(RADII))
        refiners = {}
        segments = {}
        for radius in RADII:
            refiner, error, *_ = load_refiner(SimpleNamespace(config=DEFAULT_CONFIG, trimap_radius=radius),
                                             {"classical": configurations}, paths["methods"], log)
            refiners[radius] = refiner, error
        for method in METHODS:
            try:
                definition = method_definition(method, registry, paths["methods"], common["seed"])
                segments[method] = definition.build(definition.config), None
            except PROCESSING_ERRORS as exc:
                segments[method] = None, str(exc)

        class Sweep:
            def refine(self, image, initial, *, measure):
                refiner, error = refiners[self.radius]
                if error is not None:
                    raise RuntimeError(error)
                return refiner.refine(image, initial, measure=measure)

        sweep = Sweep()
        for index, (image_id, source, matte) in enumerate(samples, 1):
            log.logger.info("[%03d/100] %s", index, image_id)
            try:
                image = read_rgb(raw_file(dataset_root, "ppm100", source))
                tolerance = boundary_tolerance_px(*image.shape[:2][::-1],
                                                  **metrics["boundary_f1"]["tolerance"])
                image_error = None
            except PROCESSING_ERRORS as exc:
                image_error = str(exc)

            @cache
            def reference():
                path = raw_file(dataset_root, "ppm100", matte)
                if path == raw_file(dataset_root, "ppm100", source):
                    raise ValueError("Image and reference must be different files")
                return read_reference(path, image.shape[:2])

            for method, (segmenter, load_error) in segments.items():
                failure = ("model_load", load_error) if load_error is not None else ("image", image_error)
                records = ([error_record(cfg, *failure) for cfg in configurations]
                           if failure[1] is not None else evaluate_image(
                               image, reference, segmenter=segmenter, configurations=configurations,
                               refiner=sweep, threshold=threshold, boundary_tolerance_px=tolerance,
                               before_refinement=lambda cfg: setattr(sweep, "radius", int(cfg.identifier)),
                           ))
                for record in records:
                    row = dict(image_id=image_id, method=method, radius=int(record["configuration_id"]),
                               **{key: record.get(key) for key in FIELDS[3:]})
                    rows.append(row)
                    if row["status"] not in SUCCESS:
                        log.logger.error("%s | %s | %s px | %s: %s", image_id, method, row["radius"],
                                         row["failure_stage"], row["error_reason"])
    write_csv(output / "per_image.csv", FIELDS, rows)
    result = summarize(rows)
    result.update(provenance, image_count=len(samples),
                  per_image_sha256=sha256(output / "per_image.csv"))
    write_csv(output / "failures.csv", FIELDS, (row for row in rows if row["status"] not in SUCCESS))
    write_json(output / "selection.json", result)
    return output, result["selected_radius"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/trimap_selection")
    output, radius = run(parser.parse_args().output_root)
    print(f"Trimap selection: {radius if radius is not None else 'unavailable'} | {output}")
    return int(radius is None)


if __name__ == "__main__":
    raise SystemExit(main())
