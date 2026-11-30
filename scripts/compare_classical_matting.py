#!/usr/bin/env python3
"""Compare paired classical segmentations on the PPM-100 development samples."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
import yaml
from create_test_samples import (
    SAMPLE_COUNT,
    Sample,
    raw_file,
    read_samples,
    unique_candidates,
)

from face_processing_benchmark.evaluation.segmentation_metrics import (
    evaluate_alpha_segmentation,
)
from face_processing_benchmark.methods.segmentation.classical.closed_form_matting import (
    ClosedFormMattingConfig,
)
from face_processing_benchmark.methods.segmentation.classical.grabcut import (
    GrabCutConfig,
    GrabCutSegmenter,
)
from face_processing_benchmark.methods.segmentation.classical.mbs import (
    MBSConfig,
    MBSSegmenter,
)
from face_processing_benchmark.methods.segmentation.classical.refinement import (
    ClassicalMattingRefiner,
    RefinementConfig,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ppm100"
STAGES = ("base", "trimap", "refinement")
METRICS = ("iou", "dice", "boundary_f1", "sad", "mse", "mae")
RSS_PATH = Path("/proc/self/statm")


@dataclass(frozen=True)
class ComparisonConfig:
    refinement: RefinementConfig
    matting: ClosedFormMattingConfig
    threshold: float
    boundary_tolerance_px: float


def rss_mib() -> float:
    return int(RSS_PATH.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024**2


@contextmanager
def measure_stage(measurements: dict, stage: str):
    stop = Event()
    peak = rss_mib()

    def sample_rss():
        nonlocal peak
        while not stop.wait(0.002):
            peak = max(peak, rss_mib())

    sampler = Thread(target=sample_rss)
    sampler.start()
    started = perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (perf_counter() - started) * 1000
        stop.set()
        sampler.join()
        measurements[f"{stage}_ms"] = elapsed_ms
        measurements[f"{stage}_peak_rss_mib"] = max(peak, rss_mib())


def write_png(directory: Path, name: str, image: np.ndarray) -> Path:
    path = directory / f"{name}.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")
    return path


def cutout(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    result = np.empty((*alpha.shape, 4), dtype=np.uint16)
    result[..., :3] = bgr.astype(np.uint16) * 257
    result[..., 3] = np.rint(alpha.astype(np.float32, copy=False) * 65535).astype(
        np.uint16
    )
    result[result[..., 3] == 0] = 0
    return result


def write_preview(directory: Path, bgr: np.ndarray, panels: list) -> None:
    scale = min(1.0, 360 / max(bgr.shape[:2]))
    width, height = (max(1, round(side * scale)) for side in bgr.shape[:2][::-1])
    cells = []
    for label, image in panels:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cell = cv2.copyMakeBorder(resized, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(cell, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(cell)
    write_png(directory, "comparison", cv2.hconcat(cells))


def compare_sample(
    root: Path,
    output: Path,
    sample: Sample,
    index: int,
    method_config: GrabCutConfig | MBSConfig,
    config: ComparisonConfig,
) -> list[dict]:
    image_id, image_path, matte_path = sample
    is_grabcut = isinstance(method_config, GrabCutConfig)
    method = "grabcut" if is_grabcut else "mbs"
    directory = output / f"{index:02d}" / method
    directory.mkdir(parents=True)

    measurements = dict.fromkeys(
        f"{stage}_{suffix}" for stage in STAGES for suffix in ("ms", "peak_rss_mib")
    )
    base = {
        "image_id": image_id, "method": method, "configuration_id": method,
        "status": "error", "failure_stage": None, "error_reason": None,
        "output_semantics": "binary_mask",
        **dict.fromkeys((
            "base_mask", "trimap", "alpha", "cutout", "foreground_fraction",
            "background_fraction", "unknown_fraction", "evaluation_error",
        )),
        **dict.fromkeys(METRICS), **measurements,
        "total_ms": None, "peak_rss_mib": None,
    }
    records = [base]
    if config.refinement.enabled:
        records.append({
            **base,
            "configuration_id": f"{method}_closed_form_matting",
            "output_semantics": "alpha",
        })

    stage = "image_read"
    try:
        source = raw_file(root, DATASET, image_path)
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Could not decode {source}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        stage = "base"
        with measure_stage(measurements, stage):
            segmenter = GrabCutSegmenter(method_config) if is_grabcut else MBSSegmenter(
                method_config
            )
            initial = segmenter.segment(rgb)
        for record in records:
            record.update(measurements)
            record.update(total_ms=measurements["base_ms"],
                          peak_rss_mib=measurements["base_peak_rss_mib"])
        if initial.status != "ok" or initial.mask is None:
            raise ValueError(initial.error_reason or "Initial segmentation failed")

        # Finish both predictions before accessing the reference or writing artifacts.
        refined = None
        if config.refinement.enabled:
            refiner = ClassicalMattingRefiner(config.refinement, config.matting)
            refined = refiner.refine(
                rgb, initial, measure=lambda name: measure_stage(measurements, name)
            )
            records[1].update(
                measurements,
                total_ms=sum(measurements[f"{name}_ms"] or 0 for name in STAGES),
                peak_rss_mib=max(
                    measurements[f"{name}_peak_rss_mib"] or 0 for name in STAGES
                ),
                status=refined.status,
                failure_stage=refined.failure_stage,
                error_reason=refined.error_reason,
            )

        stage = "artifacts"
        mask_png = initial.mask * 255
        mask_path = write_png(directory, "initial_mask", mask_png).relative_to(output)
        for record in records:
            record["base_mask"] = str(mask_path)
        base.update(
            status="ok",
            cutout=str(write_png(directory, "initial_cutout", cutout(
                bgr, initial.mask
            )).relative_to(output)),
        )
        panels = [
            ("Original", bgr), ("Initial mask", mask_png),
            ("Initial cutout", np.where(initial.mask[..., None], bgr, 0)),
        ]
        predictions = [(base, initial.mask)]
        if refined is not None:
            record = records[1]
            if refined.trimap is not None:
                trimap_png = np.rint(refined.trimap * 255).astype(np.uint8)
                record["trimap"] = str(
                    write_png(directory, "trimap", trimap_png).relative_to(output)
                )
                for label, name in ((0, "background"), (0.5, "unknown"), (1, "foreground")):
                    record[f"{name}_fraction"] = float(np.mean(refined.trimap == label))
                panels.append(("Trimap", trimap_png))
            if refined.alpha is not None:
                np.save(directory / "alpha.npy", refined.alpha, allow_pickle=False)
                record["alpha"] = str((directory / "alpha.npy").relative_to(output))
                record["cutout"] = str(write_png(
                    directory, "refined_cutout", cutout(bgr, refined.alpha)
                ).relative_to(output))
                panels.extend([
                    ("Refined alpha", np.rint(refined.alpha * 255).astype(np.uint8)),
                    ("Refined cutout", np.rint(bgr * refined.alpha[..., None]).astype(np.uint8)),
                ])
                predictions.append((record, refined.alpha))
            else:
                panels.append((f"Failed: {refined.failure_stage}", np.zeros_like(bgr)))

        stage = "evaluation"
        try:
            reference_path = raw_file(root, DATASET, matte_path)
            if reference_path == source:
                raise ValueError("Image and reference matte must be different files")
            matte = cv2.imread(str(reference_path), cv2.IMREAD_UNCHANGED)
            if matte is None or matte.dtype != np.uint8 or matte.shape != rgb.shape[:2]:
                raise ValueError(f"Expected an aligned 8-bit grayscale matte: {reference_path}")
            reference = matte.astype(np.float32) / 255
            for record, prediction in predictions:
                record.update(evaluate_alpha_segmentation(
                    prediction, reference, threshold=config.threshold,
                    boundary_tolerance_px=config.boundary_tolerance_px,
                ))
            panels.append(("Reference", matte))
        except (ValueError, OSError, cv2.error) as exc:
            for record in records:
                record["evaluation_error"] = str(exc)

        stage = "artifacts"
        write_preview(directory, bgr, panels)
    except (ValueError, OSError, RuntimeError, MemoryError, cv2.error) as exc:
        for record in records:
            if record["failure_stage"] is None:
                record.update(status="error", failure_stage=stage, error_reason=str(exc))
    return records


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_paired_results(output: Path, pairs: list[list[dict]]) -> None:
    fields = (*METRICS, "total_ms", "peak_rss_mib")
    deltas = []
    for base, refined in pairs:
        row = {
            "image_id": base["image_id"], "method": base["method"],
            "base_status": base["status"], "refined_status": refined["status"],
        }
        for field in fields:
            comparable = (
                base["status"] == "ok"
                and refined["status"] in ("ok", "skipped_uniform")
                and base[field] is not None and refined[field] is not None
            )
            row[f"delta_{field}"] = refined[field] - base[field] if comparable else None
        deltas.append(row)
    write_csv(output / "paired_deltas.csv", deltas)
    write_paired_summary(output, deltas)


def write_paired_summary(output: Path, deltas: list[dict]) -> None:
    fields = (*METRICS, "total_ms", "peak_rss_mib")
    summary = {}
    for method in ("grabcut", "mbs"):
        rows = [row for row in deltas if row["method"] == method]
        summary[method] = {"sample_count": len(rows)}
        for field in fields:
            column = f"delta_{field}"
            values = [float(row[column]) for row in rows if row[column] not in (None, "")]
            summary[method][field] = {
                "paired_count": len(values), "median_delta": median(values) if values else None,
                "positive": sum(value > 0 for value in values),
                "negative": sum(value < 0 for value in values),
                "unchanged": sum(value == 0 for value in values),
            }
    (output / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def run(args: argparse.Namespace) -> Path:
    if not RSS_PATH.is_file():
        raise ValueError("Stage RSS measurement requires Linux /proc/self/statm")
    common = yaml.safe_load(args.common_config.read_text(encoding="utf-8"))
    experiment = yaml.safe_load(args.experiment_config.read_text(encoding="utf-8"))
    refinement = RefinementConfig.from_yaml(args.experiment_config)
    threshold = common["policies"]["segmentation"]["binary_threshold"]
    tolerance = experiment["classical_refinement"]["development_boundary_tolerance_px"]
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("binary_threshold must be in (0, 1]")
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("development_boundary_tolerance_px must be finite and nonnegative")
    methods = (
        GrabCutConfig.from_yaml(args.methods_config, rng_seed=common["seed"]),
        MBSConfig.from_yaml(args.methods_config),
    )
    config = ComparisonConfig(
        refinement, ClosedFormMattingConfig.from_yaml(args.methods_config), threshold, tolerance
    )
    root = args.root.resolve()
    manifest = root / DATASET / "processed" / "test_samples.csv"
    samples = read_samples(manifest)
    if (
        len(samples) != SAMPLE_COUNT or len(unique_candidates(samples)) != SAMPLE_COUNT
        or any(not image.strip() or not matte.strip() for _, image, matte in samples)
        or {Path(image) for _, image, _ in samples} & {Path(matte) for _, _, matte in samples}
    ):
        raise ValueError(f"{manifest}: expected {SAMPLE_COUNT} unique image/matte pairs")
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=args.output_root)).resolve()
    metadata = {
        "comparison": asdict(config), "grabcut": asdict(methods[0]), "mbs": asdict(methods[1]),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "memory": "Linux process RSS sampled every 2 ms and at each stage boundary, MiB",
        "timing": "Cold worker per image and base method, refinement includes first solver use",
        "opencv_version": cv2.__version__,
    }
    (output / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as executor:
        pairs = [
            executor.submit(compare_sample, root, output, sample, index, method, config).result()
            for index, sample in enumerate(samples, 1)
            for method in methods
        ]
    write_csv(output / "per_image.csv", [record for pair in pairs for record in pair])
    if refinement.enabled:
        write_paired_results(output, pairs)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "classical_matting")
    parser.add_argument("--methods-config", type=Path, default=ROOT / "configs" / "methods.yaml")
    parser.add_argument("--common-config", type=Path, default=ROOT / "configs" / "common.yaml")
    parser.add_argument(
        "--experiment-config", type=Path,
        default=ROOT / "configs" / "experiments" / "e2_background_removal.yaml",
    )
    args = parser.parse_args()
    try:
        print(f"Comparison results: {run(args)}")
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
