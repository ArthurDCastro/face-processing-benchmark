#!/usr/bin/env python3
"""Validate GrabCut on the 20 selected PPM-100 image/matte pairs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from tempfile import mkdtemp

import cv2
import numpy as np
import yaml
from create_test_samples import SAMPLE_COUNT, raw_file, read_samples, unique_candidates

from face_processing_benchmark.evaluation.segmentation_metrics import (
    evaluate_binary_segmentation,
    boundary_tolerance_px,
)
from face_processing_benchmark.methods.segmentation.classical.grabcut import (
    GrabCutConfig,
    GrabCutSegmenter,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATASET = "ppm100"
METRICS = ("iou", "dice", "boundary_f1", "sad", "mse", "mae")
ARTIFACTS = ("initialization", "masks", "cutouts", "visuals")


def write_png(run_dir: Path, kind: str, name: str, image: np.ndarray) -> str:
    relative = Path(kind) / f"{name}.png"
    if not cv2.imwrite(str(run_dir / relative), image):
        raise OSError(f"Could not write {run_dir / relative}")
    return relative.as_posix()


def process_sample(
    root: Path,
    run_dir: Path,
    sample: tuple[str, str, str],
    name: str,
    segmenter: GrabCutSegmenter,
    threshold: float,
    boundary_policy: dict,
) -> dict:
    image_id, image_path, matte_path = sample
    record = {
        "image_id": image_id,
        "image": image_path,
        "matte": matte_path,
        "method": "grabcut",
        "dataset": DATASET,
        "image_width": None,
        "image_height": None,
        "internal_width": None,
        "internal_height": None,
        "resize": None,
        "output_resampling": None,
        "output_semantics": "binary_mask",
        "preprocess_ms": None,
        "initialization_ms": None,
        "inference_ms": None,
        "postprocess_ms": None,
        "total_ms": None,
        "segmentation_status": None,
        "status": "error",
        "failure_stage": None,
        "error_reason": None,
        **dict.fromkeys(METRICS),
        **dict.fromkeys(ARTIFACTS),
    }
    stage = "image_read"
    try:
        source = raw_file(root, DATASET, image_path)
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Could not decode image: {image_path}")
        height, width = bgr.shape[:2]
        record.update(image_width=width, image_height=height)

        stage = "segmentation"
        result = segmenter.segment(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        record.update(
            preprocess_ms=result.preprocess_ms,
            initialization_ms=result.initialization_ms,
            inference_ms=result.inference_ms,
            postprocess_ms=result.postprocess_ms,
            total_ms=result.total_ms,
            segmentation_status=result.status,
        )
        if result.internal_size_wh is not None:
            resized = result.internal_size_wh != (width, height)
            record.update(
                internal_width=result.internal_size_wh[0],
                internal_height=result.internal_size_wh[1],
                resize=resized,
                output_resampling="nearest_neighbor" if resized else "identity",
            )
        if result.status == "error":
            record.update(
                failure_stage=result.failure_stage, error_reason=result.error_reason
            )

        stage = "artifacts"
        if result.initialization_mask is not None:
            record["initialization"] = write_png(
                run_dir, "initialization", name, result.initialization_mask
            )
        if result.mask is None:
            return record

        mask_png = result.mask * 255
        cutout = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        cutout[..., 3] = mask_png
        cutout[result.mask == 0] = 0
        record["masks"] = write_png(run_dir, "masks", name, mask_png)
        record["cutouts"] = write_png(run_dir, "cutouts", name, cutout)

        stage = "evaluation"
        matte_source = raw_file(root, DATASET, matte_path)
        if matte_source == source:
            raise ValueError("Image and matte refer to the same file")
        matte = cv2.imread(str(matte_source), cv2.IMREAD_UNCHANGED)
        if matte is None or matte.shape != (height, width) or matte.dtype != np.uint8:
            raise ValueError(f"Expected an aligned 8-bit grayscale matte: {matte_path}")
        reference_alpha = matte.astype(np.float32) / 255
        record.update(evaluate_binary_segmentation(
            result.mask, reference_alpha, threshold=threshold,
            boundary_tolerance_px=boundary_tolerance_px(width, height, **boundary_policy),
        ))

        stage = "visuals"
        scale = min(1.0, 480 / max(width, height))
        preview_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        original = cv2.resize(bgr, preview_size, interpolation=cv2.INTER_AREA)
        removed = cv2.resize(cutout, preview_size, interpolation=cv2.INTER_AREA)
        reference = cv2.resize(matte, preview_size, interpolation=cv2.INTER_AREA)
        reference = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
        record["visuals"] = write_png(
            run_dir, "visuals", name, cv2.hconcat([original, removed[..., :3], reference])
        )
        record["status"] = "ok"
    except (OSError, ValueError, cv2.error) as exc:
        if record["error_reason"] is None:
            record.update(failure_stage=stage, error_reason=str(exc))
    return record


def run(
    root: Path, output_root: Path, methods_path: Path, common_path: Path
) -> Path:
    root = root.resolve()
    manifest = root / DATASET / "processed" / "test_samples.csv"
    samples = read_samples(manifest)
    image_paths = {Path(image) for _, image, _ in samples}
    matte_paths = {Path(matte) for _, _, matte in samples}
    if (
        len(samples) != SAMPLE_COUNT
        or len(unique_candidates(samples)) != SAMPLE_COUNT
        or any(not image.strip() or not matte.strip() for _, image, matte in samples)
        or image_paths & matte_paths
    ):
        raise ValueError(f"{manifest}: expected {SAMPLE_COUNT} unique image/matte pairs")

    try:
        common = yaml.safe_load(common_path.read_text(encoding="utf-8"))
        if common["schema_version"] != 2 or common["kind"] != "common":
            raise ValueError("Expected a version 2 common configuration")
        threshold = common["policies"]["segmentation"]["binary_threshold"]
        boundary_policy = common["policies"]["segmentation"]["metrics"]["boundary_f1"]["tolerance"]
        boundary_tolerance_px(1, 1, **boundary_policy)
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("binary_threshold must be in (0, 1]")
        seed = common["seed"]
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{common_path}: invalid common configuration: {exc}") from exc

    config = GrabCutConfig.from_yaml(methods_path, rng_seed=seed)
    segmenter = GrabCutSegmenter(config)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=output_root))
    for kind in ARTIFACTS:
        (run_dir / kind).mkdir()

    records = [
        process_sample(root, run_dir, sample, f"{index:02d}", segmenter, threshold, boundary_policy)
        for index, sample in enumerate(samples, 1)
    ]
    with (run_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    successful = [record for record in records if record["status"] == "ok"]
    parameters = {
        "grabcut": asdict(config),
        "binary_threshold": threshold,
    }
    times = [
        record["total_ms"]
        for record in records
        if record["segmentation_status"] == "ok"
    ]
    summary = {
        "method_id": "grabcut",
        "dataset_id": DATASET,
        "sample_count": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "failures_by_stage": dict(Counter(
            record["failure_stage"] for record in records if record["failure_stage"]
        )),
        "metrics": {},
        "boundary_policy": boundary_policy,
        "alpha_evaluation": "binary_0_1_approximation",
        "median_segmentation_ms": median(times) if times else None,
        "parameters": parameters,
        "config_sha256": hashlib.sha256(
            json.dumps(parameters, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "opencv_version": cv2.__version__,
    }
    for metric in METRICS:
        values = [r[metric] for r in successful if r[metric] is not None]
        summary["metrics"][metric] = {
            "sample_count": len(values),
            "mean": mean(values) if values else None,
            "median": median(values) if values else None,
        }
    for filename, data in (("per_image.json", records), ("summary.json", summary)):
        (run_dir / filename).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"{len(successful)}/{len(records)} samples completed. Results: {run_dir}")
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPOSITORY_ROOT / "datasets")
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs" / "methods.yaml"
    )
    parser.add_argument(
        "--common-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs" / "common.yaml",
    )
    parser.add_argument(
        "--output-root", type=Path, default=REPOSITORY_ROOT / "results" / "grabcut"
    )
    args = parser.parse_args()
    try:
        run(args.root, args.output_root, args.config, args.common_config)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        parser.exit(1, f"GrabCut test failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
