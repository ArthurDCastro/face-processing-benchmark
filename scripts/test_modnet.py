#!/usr/bin/env python3
"""Validate MODNet on the 20 selected PPM-100 image/matte pairs."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import yaml
from _ppm_alpha import ROOT, run_alpha_validation

from face_processing_benchmark.methods.segmentation.deep_learning.modnet import (
    MODNetConfig,
    MODNetSegmenter,
)


def run(root: Path, config: MODNetConfig) -> Path:
    return run_alpha_validation(
        root, method="modnet", output_semantics="alpha", output_dir=config.output_dir,
        parameters=asdict(config), load_segmenter=lambda: MODNetSegmenter(config),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/modnet.yaml")
    args = parser.parse_args()
    try:
        run(args.root.resolve(), MODNetConfig.from_yaml(args.config, root=ROOT))
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"MODNet validation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
