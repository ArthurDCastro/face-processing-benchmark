"""Inference adapter for the official photographic MODNet checkpoint."""

import hashlib
import pickle
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from numpy.typing import NDArray

from face_processing_benchmark.core.types import PersonSegmentationResult

from ._torch_device import cuda_unavailability_reason


@dataclass(frozen=True)
class MODNetConfig:
    source_path: Path
    weights_path: Path
    weights_sha256: str | None
    device: str
    reference_size: int
    resize_strategy: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    output_dir: Path

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if self.resize_strategy not in ("official", "long_side"):
            raise ValueError("resize_strategy must be official or long_side")
        if (
            type(self.reference_size) is not int
            or self.reference_size < 32
            or self.reference_size % 32
        ):
            raise ValueError("reference_size must be a positive multiple of 32")
        for name, values in (("mean", self.mean), ("std", self.std)):
            if len(values) != 3 or any(
                type(value) not in (int, float) or not isfinite(value)
                or (name == "std" and value <= 0)
                for value in values
            ):
                raise ValueError(f"Invalid RGB normalization {name}")
        if self.weights_sha256 is not None and (
            not isinstance(self.weights_sha256, str)
            or not re.fullmatch(r"[a-fA-F0-9]{64}", self.weights_sha256)
        ):
            raise ValueError("weights_sha256 must be null or a SHA-256 hex digest")

    @classmethod
    def from_yaml(cls, path: Path, *, root: Path) -> "MODNetConfig":
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if (data["schema_version"], data["kind"], data["method_id"]) != (
                2, "method", "modnet"
            ):
                raise ValueError("Expected a version 2 MODNet method configuration")
            params = data["parameters"].copy()
            for key in ("source_path", "weights_path", "output_dir"):
                params[key] = (root / params[key]).resolve()
            for key in ("mean", "std"):
                params[key] = tuple(params[key])
            return cls(**params)
        except (AttributeError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: invalid MODNet configuration: {exc}") from exc

    def size_hw(self, height: int, width: int) -> tuple[int, int]:
        short, long = sorted((height, width))
        reference = self.reference_size
        if self.resize_strategy == "long_side":
            height, width = height * reference // long, width * reference // long
        elif long < reference or short > reference:
            height, width = height * reference // short, width * reference // short
        # Keep extreme aspect ratios valid when official rounding would yield zero.
        return max(32, height // 32 * 32), max(32, width // 32 * 32)


def build_official_model(source_path: Path):
    models = (source_path / "src" / "models").resolve()
    entry = models / "modnet.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Official MODNet source not found: {entry}")

    # Load in an isolated namespace so the upstream 'src' does not shadow ours.
    suffix = hashlib.sha256(str(models).encode()).hexdigest()[:16]
    name = f"_fpb_modnet_{suffix}"
    module = sys.modules.get(name)
    if module is None:
        spec = spec_from_file_location(name, entry, submodule_search_locations=[str(models)])
        module = module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise
    return module.MODNet(backbone_pretrained=False)


@dataclass(frozen=True)
class MODNetResult(PersonSegmentationResult):
    mask: NDArray[np.float32] | None
    internal_size_wh: tuple[int, int] | None = None


class MODNetSegmenter:
    """Load the model once and predict continuous alpha from RGB uint8 images."""

    def __init__(self, config: MODNetConfig) -> None:
        started = perf_counter()
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"MODNet weights not found: {config.weights_path}")

        import torch

        self.config = config
        self.torch = torch
        cuda_issue = None if config.device == "cpu" else cuda_unavailability_reason(torch)
        if config.device == "cuda" and cuda_issue is not None:
            raise RuntimeError(f"CUDA was requested for MODNet. {cuda_issue}")
        self.cuda_fallback_reason = cuda_issue
        cuda = config.device != "cpu" and cuda_issue is None
        self.device = torch.device("cuda" if cuda else "cpu")

        with config.weights_path.open("rb") as weights:
            self.checkpoint_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
            if (
                config.weights_sha256 is not None
                and self.checkpoint_sha256 != config.weights_sha256.lower()
            ):
                raise ValueError(f"MODNet weights SHA-256 mismatch: {config.weights_path}")
            weights.seek(0)
            try:
                state = torch.load(weights, map_location="cpu", weights_only=True)
            except (RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
                raise ValueError(f"Invalid MODNet weights: {config.weights_path}") from exc
        if not isinstance(state, Mapping) or not state or any(
            not isinstance(key, str) or not torch.is_tensor(value)
            for key, value in state.items()
        ):
            raise ValueError("MODNet weights must be a nonempty tensor state dictionary")
        if all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        model = build_official_model(config.source_path)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Incompatible MODNet weights: {exc}") from exc
        self.model = model.eval().to(self.device)
        self.mean = torch.tensor(config.mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(config.std, dtype=torch.float32).view(3, 1, 1)
        self._synchronize()
        self.load_ms = (perf_counter() - started) * 1000

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def segment(self, image: NDArray[np.uint8]) -> MODNetResult:
        torch = self.torch
        interpolate = torch.nn.functional.interpolate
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
                original_hw = image.shape[:2]
                size_hw = self.config.size_hw(*original_hw)
                size_wh = size_hw[::-1]
                rgb = torch.from_numpy(np.array(image, copy=True, order="C"))
                rgb = rgb.permute(2, 0, 1).to(torch.float32).div_(255)
                normalized = ((rgb - self.mean) / self.std).unsqueeze(0)
                inputs = interpolate(normalized, size=size_hw, mode="area").to(self.device)
                self._synchronize()
                finished = perf_counter()
                timings["preprocess_ms"] = (finished - stage_started) * 1000

                stage, stage_started = "inference", finished
                _, _, alpha = self.model(inputs, True)
                self._synchronize()
                finished = perf_counter()
                timings["inference_ms"] = (finished - stage_started) * 1000

                stage, stage_started = "postprocess", finished
                if not torch.is_tensor(alpha) or tuple(alpha.shape) != (1, 1, *size_hw):
                    raise ValueError("MODNet returned an unexpected alpha shape")
                restored = interpolate(alpha.to(torch.float32), size=original_hw, mode="area")
                mask = restored[0, 0].cpu().numpy()
                if not np.isfinite(mask).all():
                    raise ValueError("MODNet returned nonfinite alpha values")
                mask = np.clip(mask, 0, 1)
        except (ValueError, RuntimeError, MemoryError) as exc:
            mask = None
            error = str(exc).strip() or type(exc).__name__
        finished = perf_counter()
        timings[f"{stage}_ms"] = (finished - stage_started) * 1000
        return MODNetResult(
            mask=mask,
            status="ok" if error is None else "error",
            failure_stage=stage if error is not None else None,
            error_reason=error,
            total_ms=(finished - started) * 1000,
            internal_size_wh=size_wh,
            **timings,
        )
