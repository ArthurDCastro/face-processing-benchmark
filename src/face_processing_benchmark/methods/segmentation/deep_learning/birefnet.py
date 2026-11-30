"""Inference adapter for the official BiRefNet Portrait checkpoint."""

import hashlib
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from face_processing_benchmark.core.types import PersonSegmentationResult

from ._torch_device import cuda_unavailability_reason

CHECKPOINT_ID = "ZhengPeng7/BiRefNet-portrait"
CHECKPOINT_FILES = ("config.json", "BiRefNet_config.py", "birefnet.py", "model.safetensors")


@dataclass(frozen=True)
class BiRefNetConfig:
    checkpoint_id: str
    revision: str
    weights_sha256: str
    cache_dir: Path
    device: str
    input_size_wh: tuple[int, int]
    resize_strategy: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    output_dir: Path

    def __post_init__(self) -> None:
        if self.checkpoint_id != CHECKPOINT_ID:
            raise ValueError(f"Expected the official Portrait checkpoint {CHECKPOINT_ID}")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be a full Hugging Face commit hash")
        if not isinstance(self.weights_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.weights_sha256
        ):
            raise ValueError("weights_sha256 must be a SHA-256 hex digest")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if len(self.input_size_wh) != 2 or any(
            type(side) is not int or side < 64 or side % 64 for side in self.input_size_wh
        ):
            raise ValueError("Input width and height must be positive multiples of 64")
        if self.resize_strategy != "stretch_bilinear":
            raise ValueError("Expected the official stretch_bilinear resize strategy")
        for name, values in (("mean", self.mean), ("std", self.std)):
            if len(values) != 3 or any(
                type(value) not in (int, float) or not isfinite(value)
                or (name == "std" and value <= 0)
                for value in values
            ):
                raise ValueError(f"Invalid RGB normalization {name}")

    @classmethod
    def from_yaml(cls, path: Path, *, root: Path) -> "BiRefNetConfig":
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if (data["schema_version"], data["kind"], data["method_id"]) != (
                2, "method", "birefnet_portrait"
            ):
                raise ValueError("Expected a version 2 BiRefNet Portrait method configuration")
            params = data["parameters"].copy()
            for key in ("cache_dir", "output_dir"):
                params[key] = (root / params[key]).resolve()
            for key in ("input_size_wh", "mean", "std"):
                params[key] = tuple(params[key])
            return cls(**params)
        except (AttributeError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid BiRefNet Portrait configuration: {exc}") from exc


def checkpoint_snapshot(config: BiRefNetConfig, *, download: bool) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = Path(snapshot_download(
            repo_id=config.checkpoint_id,
            revision=config.revision,
            cache_dir=config.cache_dir,
            allow_patterns=list(CHECKPOINT_FILES),
            local_files_only=not download,
            token=False,
        ))
    except LocalEntryNotFoundError as exc:
        raise FileNotFoundError(
            f"BiRefNet Portrait checkpoint is missing from {config.cache_dir}. "
            "Run scripts/test_birefnet.py --download-only to populate the cache."
        ) from exc
    for filename in CHECKPOINT_FILES:
        if not (snapshot / filename).is_file():
            raise FileNotFoundError(f"Incomplete BiRefNet Portrait snapshot: {snapshot / filename}")
    return snapshot


def verify_checkpoint(snapshot: Path, expected_sha256: str) -> str:
    weights = snapshot / "model.safetensors"
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"BiRefNet Portrait weights SHA-256 mismatch: {weights}")
    return digest


def load_official_model(snapshot: Path):
    from transformers import AutoModelForImageSegmentation
    from transformers.utils import logging as transformers_logging

    # The pinned model defines its architecture in the two local Python files.
    progress_enabled = transformers_logging.is_progress_bar_enabled()
    transformers_logging.disable_progress_bar()
    try:
        model, info = AutoModelForImageSegmentation.from_pretrained(
            snapshot, trust_remote_code=True, local_files_only=True,
            use_safetensors=True, output_loading_info=True,
        )
    finally:
        if progress_enabled:
            transformers_logging.enable_progress_bar()
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incompatible BiRefNet Portrait checkpoint ({key}): {info[key]}")
    return model


@dataclass(frozen=True)
class BiRefNetResult(PersonSegmentationResult):
    mask: NDArray[np.float32] | None
    internal_size_wh: tuple[int, int] | None = None


class BiRefNetSegmenter:
    """Predict continuous foreground opacity from RGB uint8 images."""

    def __init__(self, config: BiRefNetConfig) -> None:
        started = perf_counter()
        snapshot = checkpoint_snapshot(config, download=False)
        self.checkpoint_sha256 = verify_checkpoint(snapshot, config.weights_sha256)

        import torch

        self.config = config
        self.torch = torch
        issue = None if config.device == "cpu" else cuda_unavailability_reason(torch)
        if config.device == "cuda" and issue is not None:
            raise RuntimeError(f"CUDA was requested for BiRefNet Portrait. {issue}")
        self.cuda_fallback_reason = issue
        self.device = torch.device("cuda" if config.device != "cpu" and issue is None else "cpu")
        self.model = load_official_model(snapshot).eval().to(self.device, dtype=torch.float32)
        self.mean = torch.tensor(config.mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(config.std, dtype=torch.float32).view(3, 1, 1)
        self._synchronize()
        self.load_ms = (perf_counter() - started) * 1000

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def segment(self, image: NDArray[np.uint8]) -> BiRefNetResult:
        torch = self.torch
        started = stage_started = perf_counter()
        stage = "preprocess"
        timings: dict[str, float] = {}
        size_wh = None
        mask = None
        error = None
        try:
            with torch.inference_mode():
                if (
                    not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.ndim != 3 or image.shape[2] != 3 or not image.size
                ):
                    raise ValueError("Expected a nonempty uint8 RGB image")
                size_wh = self.config.input_size_wh
                resized = Image.fromarray(image).resize(size_wh, Image.Resampling.BILINEAR)
                rgb = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div_(255)
                inputs = ((rgb - self.mean) / self.std).unsqueeze(0).to(self.device)
                self._synchronize()
                finished = perf_counter()
                timings["preprocess_ms"] = (finished - stage_started) * 1000

                stage, stage_started = "inference", finished
                predictions = self.model(inputs)
                self._synchronize()
                finished = perf_counter()
                timings["inference_ms"] = (finished - stage_started) * 1000

                stage, stage_started = "postprocess", finished
                if not isinstance(predictions, (tuple, list)) or not predictions:
                    raise ValueError("BiRefNet Portrait returned no prediction maps")
                logits = predictions[-1]
                if (
                    not torch.is_tensor(logits) or logits.ndim != 4
                    or logits.shape[:2] != (1, 1) or not logits.numel()
                    or not torch.is_floating_point(logits)
                ):
                    raise ValueError("BiRefNet Portrait returned an invalid final logit map")
                if not torch.isfinite(logits).all().item():
                    raise ValueError("BiRefNet Portrait returned nonfinite logits")
                restored = torch.nn.functional.interpolate(
                    logits.float().sigmoid(), size=image.shape[:2],
                    mode="bilinear", align_corners=False,
                )
                mask = restored[0, 0].cpu().numpy()
                np.clip(mask, 0, 1, out=mask)
        except (ValueError, RuntimeError, MemoryError) as exc:
            mask = None
            error = str(exc).strip() or type(exc).__name__
        finished = perf_counter()
        timings[f"{stage}_ms"] = (finished - stage_started) * 1000
        return BiRefNetResult(
            mask=mask,
            status="ok" if error is None else "error",
            failure_stage=stage if error is not None else None,
            error_reason=error,
            total_ms=(finished - started) * 1000,
            internal_size_wh=size_wh,
            **timings,
        )
