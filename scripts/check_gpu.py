#!/usr/bin/env python3
"""Diagnose a local PyTorch GPU stack and optionally run offline model smoke tests."""

import argparse
import importlib
import json
import os
import platform
import traceback
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from _gpu_environment import nvidia_devices, torch_cuda_info

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"modnet": ("modnet", "MODNet"), "birefnet_portrait": ("birefnet", "BiRefNet")}


def check(operation, *, stage):
    try:
        return {"status": "ok", "stage": stage, "result": operation()}
    except Exception as exc:
        if stage == "model_setup" and isinstance(exc, FileNotFoundError):
            stage = "local_model_files"
        return {"status": "error", "stage": getattr(exc, "failure_stage", stage),
                "error": str(exc), "traceback": traceback.format_exc()}


def cuda_operations(torch, index):
    device = torch.device(f"cuda:{index}")
    functional = torch.nn.functional
    tests = {
        "host_to_device": lambda: torch.ones(4).to(device),
        "convolution": lambda: functional.conv2d(torch.ones((1, 3, 16, 16), device=device),
                                                  torch.ones((8, 3, 3, 3), device=device)),
        "matrix_multiply": lambda: torch.eye(16, device=device) @ torch.eye(16, device=device),
        "interpolate": lambda: functional.interpolate(torch.ones((1, 1, 8, 8), device=device),
                                                       size=(16, 16), mode="bilinear", align_corners=False),
    }

    def execute(operation):
        with torch.inference_mode():
            values = operation()
            torch.cuda.synchronize(device)
            if not torch.isfinite(values.cpu()).all().item():
                raise RuntimeError("CUDA operation returned nonfinite values")
            return list(values.shape)

    return [check(lambda: execute(operation), stage=stage) for stage, operation in tests.items()]


def smoke(name, device):
    import numpy as np

    module, prefix = MODELS[name]
    imported = importlib.import_module(
        f"face_processing_benchmark.methods.segmentation.deep_learning.{module}"
    )
    config = getattr(imported, f"{prefix}Config").from_yaml(ROOT / "configs" / f"{name}.yaml", root=ROOT)
    adapter = getattr(imported, f"{prefix}Segmenter")(replace(config, device=device))
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    result = adapter.segment(image)
    report = {"status": result.status, "stage": result.failure_stage or "inference",
              "device": str(adapter.device), "fallback": adapter.cuda_fallback_reason,
              "internal_size_wh": result.internal_size_wh, "error": result.error_reason}
    if result.status == "ok" and (result.mask is None or result.mask.shape != image.shape[:2]
                                 or result.mask.dtype != np.float32 or not np.isfinite(result.mask).all()
                                 or not ((result.mask >= 0) & (result.mask <= 1)).all()):
        report.update(status="error", stage="output_validation", error="Invalid alpha output")
    return report


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def diagnose(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "nvidia_smi": nvidia_devices(),
              "packages": {name: installed(name) for name in ("torch", "torchvision", "transformers")},
              "checks": [], "models": {}}
    checks = report["checks"]
    torch_check = check(lambda: importlib.import_module("torch").__version__, stage="import_torch")
    checks.append(torch_check)
    if torch_check["status"] == "ok":
        import torch

        report["torch_build_cuda"] = torch.version.cuda
        if args.device != "cpu":
            info = check(lambda: torch_cuda_info(torch), stage="cuda_inventory")
            checks.append(info)
            if info["status"] == "ok" and info["result"]["available"]:
                for device in info["result"]["devices"]:
                    checks.extend(dict(test, cuda_index=device["index"])
                                  for test in cuda_operations(torch, device["index"]))
            elif args.device == "cuda":
                checks.append({"status": "error", "stage": "cuda_availability",
                               "error": "No PyTorch CUDA device available"})
            else:
                checks.append({"status": "skipped", "stage": "cuda_operations",
                               "reason": "No usable CUDA inventory. Auto smoke tests may select CPU."})
        for package in ("torchvision", "transformers"):
            if report["packages"][package] is not None or "birefnet_portrait" in args.model:
                checks.append(check(lambda: importlib.import_module(package).__version__,
                                    stage=f"import_{package}"))
        for model in args.model:
            tested = check(lambda: smoke(model, args.device), stage="model_setup")
            report["models"][model] = tested.get("result", tested)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda",
                        help="Smoke-test device; use CUDA_VISIBLE_DEVICES to select a GPU.")
    parser.add_argument("--model", choices=MODELS, action="append", default=[],
                        help="Run one synthetic image with the configured local weights. Repeat to test both.")
    args = parser.parse_args()
    report = diagnose(args)
    print(json.dumps(report, indent=2))
    return int(any(item["status"] == "error" for item in [*report["checks"], *report["models"].values()]))


if __name__ == "__main__":
    raise SystemExit(main())
