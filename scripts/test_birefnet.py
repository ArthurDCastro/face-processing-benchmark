#!/usr/bin/env python3
"""Validate BiRefNet Portrait on the 20 selected PPM-100 image/matte pairs."""

import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import yaml
from _ppm_alpha import ROOT, run_alpha_validation

from face_processing_benchmark.methods.segmentation.deep_learning.birefnet import (
    BiRefNetConfig,
    BiRefNetSegmenter,
    checkpoint_snapshot,
    verify_checkpoint,
)


def run(root: Path, config: BiRefNetConfig) -> Path:
    return run_alpha_validation(
        root, method="birefnet_portrait",
        output_semantics="foreground_probability_used_as_alpha",
        output_dir=config.output_dir, parameters={
            **asdict(config),
            "transformers_version": version("transformers"),
            "torchvision_version": version("torchvision"),
        },
        load_segmenter=lambda: BiRefNetSegmenter(config),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/birefnet_portrait.yaml")
    parser.add_argument(
        "--download-only", action="store_true",
        help="Cache and verify the pinned snapshot without loading the model or dataset.",
    )
    args = parser.parse_args()
    try:
        config = BiRefNetConfig.from_yaml(args.config, root=ROOT)
        if args.download_only:
            snapshot = checkpoint_snapshot(config, download=True)
            verify_checkpoint(snapshot, config.weights_sha256)
            print(f"Verified BiRefNet Portrait checkpoint: {snapshot}")
        else:
            run(args.root.resolve(), config)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"BiRefNet Portrait validation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
