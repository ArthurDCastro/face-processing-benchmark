"""Shared continuous-mask validation on the selected PPM-100 pairs."""

import csv
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median
from tempfile import mkdtemp
from typing import Any, Protocol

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
from face_processing_benchmark.core.interfaces import PersonSegmenter

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ppm100"
METRICS = ("iou", "dice", "boundary_f1", "sad", "mse", "mae")
TIMINGS = ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")
MEMORY = ("process_peak_rss_mib", "cuda_peak_allocated_mib")


class TimedTorchSegmenter(PersonSegmenter, Protocol):
    torch: Any
    device: Any
    load_ms: float
    cuda_fallback_reason: str | None
    checkpoint_sha256: str


def memory_stats(segmenter: TimedTorchSegmenter) -> dict[str, float | None]:
    rss = None
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = peak / (1024**2 if sys.platform == "darwin" else 1024)
    cuda = segmenter.device.type == "cuda"
    return {
        "process_peak_rss_mib": rss,
        "cuda_peak_allocated_mib": (
            segmenter.torch.cuda.max_memory_allocated(segmenter.device) / 1024**2
            if cuda else None
        ),
    }


def write_png(directory: Path, name: str, image: np.ndarray) -> str:
    path = directory / f"{name}.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")
    return str(Path(directory.name) / path.name)


def process_sample(
    root: Path,
    directory: Path,
    sample: Sample,
    segmenter: TimedTorchSegmenter,
    threshold: float,
    tolerance: float,
    *,
    method: str,
    output_semantics: str,
) -> dict:
    image_id, image_path, matte_path = sample
    record = {
        "image_id": image_id, "image": image_path, "reference": matte_path,
        "dataset": DATASET, "method": method, "output_semantics": output_semantics,
        "device": segmenter.device.type, "status": "error",
        **dict.fromkeys((
            "failure_stage", "error_reason", "image_width", "image_height",
            "internal_width", "internal_height", "alpha", "alpha_png", "cutout", "visual",
            *TIMINGS, *MEMORY, *METRICS,
        )),
    }
    stage = "image_read"
    try:
        source = raw_file(root, DATASET, image_path)
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Could not decode {source}")
        height, width = bgr.shape[:2]
        record.update(image_width=width, image_height=height)

        stage = "segmentation"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if segmenter.device.type == "cuda":
            segmenter.torch.cuda.reset_peak_memory_stats(segmenter.device)
        result = segmenter.segment(rgb)
        record.update({name: getattr(result, name) for name in TIMINGS})
        record.update(memory_stats(segmenter))
        internal_size = getattr(result, "internal_size_wh", None)
        if internal_size is not None:
            record["internal_width"], record["internal_height"] = internal_size
        if result.mask is None:
            record.update(failure_stage=result.failure_stage, error_reason=result.error_reason)
            return record

        stage = "artifacts"
        directory.mkdir()
        alpha = result.mask
        np.save(directory / "alpha.npy", alpha, allow_pickle=False)
        record["alpha"] = str(Path(directory.name) / "alpha.npy")
        alpha_png = np.rint(alpha * 65535).astype(np.uint16)
        record["alpha_png"] = write_png(directory, "alpha", alpha_png)
        cutout = cv2.cvtColor(bgr.astype(np.uint16) * 257, cv2.COLOR_BGR2BGRA)
        cutout[..., 3] = alpha_png
        cutout[alpha_png == 0] = 0
        record["cutout"] = write_png(directory, "cutout", cutout)

        stage = "evaluation"
        reference_path = raw_file(root, DATASET, matte_path)
        if reference_path == source:
            raise ValueError("Image and reference must be different files")
        reference = cv2.imread(str(reference_path), cv2.IMREAD_UNCHANGED)
        if reference is None or reference.dtype != np.uint8 or reference.shape != alpha.shape:
            raise ValueError(f"Expected an aligned 8-bit grayscale matte: {reference_path}")
        # Only overlap and boundary metrics threshold alpha.
        record.update(evaluate_alpha_segmentation(
            alpha, reference.astype(np.float32) / 255,
            threshold=threshold, boundary_tolerance_px=tolerance,
        ))

        stage = "visual"
        scale = min(1.0, 360 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        panels = (
            bgr,
            cv2.cvtColor(np.rint(alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            np.rint(bgr * alpha[..., None]).astype(np.uint8),
            cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR),
        )
        preview = cv2.hconcat([
            cv2.resize(panel, size, interpolation=cv2.INTER_AREA) for panel in panels
        ])
        record.update(visual=write_png(directory, "comparison", preview), status="ok")
    except (OSError, ValueError, RuntimeError, MemoryError, cv2.error) as exc:
        record.update(failure_stage=stage, error_reason=str(exc))
    return record


def run_alpha_validation(
    root: Path,
    *,
    method: str,
    output_semantics: str,
    output_dir: Path,
    parameters: dict,
    load_segmenter: Callable[[], TimedTorchSegmenter],
) -> Path:
    common = yaml.safe_load((ROOT / "configs/common.yaml").read_text(encoding="utf-8"))
    e2 = yaml.safe_load((ROOT / "configs/experiments/e2_background_removal.yaml").read_text(
        encoding="utf-8"
    ))
    threshold = common["policies"]["segmentation"]["binary_threshold"]
    tolerance = e2["classical_refinement"]["development_boundary_tolerance_px"]
    if type(threshold) not in (float, int) or not 0 < threshold <= 1:
        raise ValueError("binary_threshold must be in (0, 1]")
    if type(tolerance) not in (float, int) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("development_boundary_tolerance_px must be finite and nonnegative")

    manifest = root / DATASET / "processed" / "test_samples.csv"
    samples = read_samples(manifest)
    if (
        len(samples) != SAMPLE_COUNT or len(unique_candidates(samples)) != SAMPLE_COUNT
        or any(not image.strip() or not matte.strip() for _, image, matte in samples)
        or {Path(image) for _, image, _ in samples} & {Path(matte) for _, _, matte in samples}
    ):
        raise ValueError(f"{manifest}: expected {SAMPLE_COUNT} unique image/matte pairs")

    segmenter = load_segmenter()
    if segmenter.cuda_fallback_reason is not None:
        print(f"{method} auto selected CPU: {segmenter.cuda_fallback_reason}", file=sys.stderr)
    load_memory = memory_stats(segmenter)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=output_dir))
    records = [
        process_sample(
            root, output / f"{index:02d}", sample, segmenter, threshold, tolerance,
            method=method, output_semantics=output_semantics,
        )
        for index, sample in enumerate(samples, 1)
    ]
    with (output / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    successful = [record for record in records if record["status"] == "ok"]
    cuda_peaks = [
        record["cuda_peak_allocated_mib"] for record in records
        if record["cuda_peak_allocated_mib"] is not None
    ]
    memory = memory_stats(segmenter)
    memory["cuda_peak_allocated_mib"] = max(cuda_peaks, default=None)
    summary = {
        "method": method, "dataset": DATASET, "sample_count": len(records),
        "successful": len(successful), "failed": len(records) - len(successful),
        "device": str(segmenter.device), "pytorch_version": segmenter.torch.__version__,
        "cuda_fallback_reason": segmenter.cuda_fallback_reason,
        "cuda_version": segmenter.torch.version.cuda,
        "opencv_version": cv2.__version__,
        "load_ms": segmenter.load_ms, "load_memory": load_memory,
        "parameters": parameters, "checkpoint_sha256": segmenter.checkpoint_sha256,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "binary_threshold": threshold, "boundary_tolerance_px": tolerance,
        "memory_scope": "Process lifetime peak RSS and per-image PyTorch CUDA peak allocated",
        "visual_panel_order": ["original", "alpha", "cutout_on_black", "reference"],
        "metrics": {}, "timings": {}, "memory": memory,
    }
    for keys, group in ((METRICS, "metrics"), (TIMINGS, "timings")):
        for key in keys:
            values = [record[key] for record in successful if record[key] is not None]
            summary[group][key] = {
                "count": len(values), "mean": mean(values) if values else None,
                "median": median(values) if values else None,
            }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{len(successful)}/{len(records)} samples completed. Results: {output}")
    return output
