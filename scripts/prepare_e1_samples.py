#!/usr/bin/env python3
"""Prepare a metadata-only, reproducible LFW manifest for E1."""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import yaml
from create_test_samples import raw_file, read_samples, unique_candidates

from face_processing_benchmark.methods.alignment.synthetic import (
    MATRIX_FIELDS,
    SyntheticConfig,
    validate_geometry,
    variants,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/experiments/e1_centering.yaml"
FIELDS = (
    "sample_id", "input_id", "image_id", "image", "source_width", "source_height",
    "scenario_id", "variant_id", "rotation_deg", "scale", "offset_x", "offset_y",
    *MATRIX_FIELDS, "reference_x", "reference_y",
)


def yaml_config(path: Path, kind: str) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (data.get("schema_version"), data.get("kind")) != (2, kind):
        raise ValueError(f"{path}: expected a version 2 {kind} configuration")
    return data


def checked_report(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"id", "image", "status", "errors", "image_width", "image_height"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: invalid LFW validation report")
        rows = {}
        for row in reader:
            key = row["id"], row["image"]
            if key in rows:
                raise ValueError(f"{path}: duplicate validation entry for {key!r}")
            rows[key] = row
        return rows


def select_sources(samples, report, dataset_root: Path, count: int, config: SyntheticConfig):
    """Shuffle canonical candidates, requiring verified metadata and existing raw files."""
    candidates = unique_candidates(samples)
    selected = []
    rejected = []
    used_paths = set()
    eligible = []
    checked_geometry = cache(lambda size: validate_geometry(size, config))

    for sample in sorted(set(samples)):
        image_id, image, matte = sample
        row = report.get((image_id, image))
        try:
            if sample not in candidates:
                raise ValueError("Empty or duplicate manifest ID or path")
            if matte:
                raise ValueError("Unexpected LFW matte")
            if row is None or row["status"] != "OK":
                detail = "missing report entry" if row is None else (row["errors"] or row["status"])
                raise ValueError(f"LFW validation did not pass: {detail}")
            size = int(row["image_width"]), int(row["image_height"])
            checked_geometry(size)
            eligible.append((image_id, image, size))
        except (ValueError, TypeError) as exc:
            rejected.append({"image_id": image_id, "image": image, "reason": str(exc)})

    random.Random(config.seed).shuffle(eligible)
    for image_id, image, size in eligible:
        try:
            path = raw_file(dataset_root, "lfw", image)
            if path in used_paths:
                raise ValueError("Raw path already selected under another manifest entry")
        except (OSError, ValueError) as exc:
            rejected.append({"image_id": image_id, "image": image, "reason": str(exc)})
            continue
        used_paths.add(path)
        selected.append((image_id, image, size))
        if len(selected) == count:
            break

    if len(selected) < count:
        for entry in rejected:
            print(f"Skipping {entry['image_id']}: {entry['reason']}", file=sys.stderr)
        raise ValueError(f"Found only {len(selected)} of {count} eligible LFW images")
    return selected, rejected


def write_manifest(output: Path, sources, config: SyntheticConfig) -> Counter:
    totals = Counter()
    identities = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=output.parent, newline="", encoding="utf-8", delete=False,
    ) as stream:
        temp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for image_id, image, size in sources:
                for row in variants(image_id, size, config):
                    if row["sample_id"] in identities:
                        raise ValueError(f"Duplicate E1 sample ID: {row['sample_id']}")
                    identities.add(row["sample_id"])
                    totals[row["scenario_id"]] += 1
                    writer.writerow(dict(
                        row, image_id=image_id, image=image,
                        source_width=size[0], source_height=size[1],
                    ))
            stream.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    return totals


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preparation_fingerprint(config_path: Path) -> str:
    config = yaml_config(config_path, "experiment")
    # Centering success is an evaluation setting, independent of prepared geometry.
    config["evaluation"].pop("normalized_success_threshold", None)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def prepare(config_path: Path, *, limit: int | None, output: Path | None) -> Path:
    experiment = yaml_config(config_path, "experiment")
    if (experiment["experiment_id"], experiment["dataset_id"]) != ("e1_centering", "lfw"):
        raise ValueError("Expected the E1 centering experiment on LFW")
    references = experiment["config_files"]
    common = yaml_config(ROOT / references["common"], "common")
    datasets = yaml_config(ROOT / references["datasets"], "datasets")
    lfw = datasets["datasets"]["lfw"]
    sampling = experiment["sampling"]
    canvas = experiment["synthetic_canvas"]
    scenarios = experiment["scenarios"]
    if (
        not sampling["same_transformed_input_for_all_methods"]
        or sampling["full_cartesian_product"]
        or sampling["variants_per_defined_image_combination"] != 1
        or not experiment["evaluation"]["transform_face_reference_with_image"]
        or canvas["rendering_policy"] != "bilinear_black_border"
        or experiment["evaluation"]["face_reference_rule"] != "source_image_center_approximation"
        or scenarios["E1-S1"]["variants_per_image"] != 2
        or scenarios["E1-S1"]["offset_sampling_rule"] != "uniform_nonzero_integer_without_clipping"
        or scenarios["E1-S2"]["allocation"] != "all_levels_per_image"
        or scenarios["E1-S3"]["allocation"] != "all_levels_per_image"
        or scenarios["E1-S4"]["variants_per_image"] != 1
        or scenarios["E1-S4"]["joint_sampling_rule"] != "independent_uniform_levels_then_admissible_offset"
    ):
        raise ValueError("Unsupported E1 sampling, rendering or reference policy")
    if (
        sampling["count_from"] != "datasets.datasets.lfw.initial_sample_count"
        or sampling["seed_from"] != "common.seed"
    ):
        raise ValueError("Unsupported E1 count or seed source")
    config = SyntheticConfig(
        (canvas["width_px"], canvas["height_px"]), tuple(canvas["target_center_fraction_xy"]),
        tuple(scenarios["E1-S2"]["rotation_deg"]), tuple(scenarios["E1-S3"]["scale"]),
        common["seed"],
    )
    full_count = lfw["initial_sample_count"]
    count = full_count if limit is None else limit
    if type(full_count) is not int or not 1 <= count <= full_count:
        raise ValueError("Expected a positive count within the configured E1 sample size")
    target = ROOT / sampling["manifest"]
    output = output or target
    if output.suffix.lower() != ".csv":
        raise ValueError("E1 output path must end in .csv")
    if limit is not None and output.resolve() == target.resolve():
        raise ValueError("Use --output with --limit to preserve the full E1 manifest")

    dataset_root = (ROOT / common["paths"]["datasets_root"]).resolve()
    manifest = ROOT / lfw["manifest"]
    report = ROOT / sampling["source_validation_report"]
    if output.resolve() in (manifest.resolve(), report.resolve()):
        raise ValueError("E1 output must be separate from the source manifest and validation report")

    sources, rejected = select_sources(
        read_samples(manifest), checked_report(report), dataset_root, count, config
    )
    totals = write_manifest(output, sources, config)
    metadata = {
        "schema_version": 1,
        "dataset": "lfw", "variant": lfw["variant"],
        "seed": config.seed, "source_count": count, "scenario_counts": dict(totals),
        "canvas_wh": config.canvas_wh, "target_xy": config.target_xy,
        "reference_rule": experiment["evaluation"]["face_reference_rule"],
        "rendering_policy": canvas["rendering_policy"], "opencv_version": cv2.__version__,
        "source_manifest_sha256": sha256(manifest), "source_validation_sha256": sha256(report),
        "experiment_config_sha256": sha256(config_path),
        "preparation_config_sha256": preparation_fingerprint(config_path), "manifest_sha256": sha256(output),
        "excluded_entries": rejected,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"E1 manifest: {count} sources, {sum(totals.values())} rows, "
          f"{len(rejected)} excluded entries. Output: {output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Prepare a smaller manifest for validation.")
    args = parser.parse_args()
    try:
        prepare(args.config, limit=args.limit, output=args.output)
    except (OSError, ValueError, TypeError, KeyError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"E1 preparation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
