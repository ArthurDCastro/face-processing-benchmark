"""Strict provenance and optional full-resolution E2 baseline reuse."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from _e2_results import fingerprint, sha256
from face_processing_benchmark.evaluation.e2 import METRICS, SUCCESS, checked_alpha


class BaselineMismatch(ValueError):
    """The requested E2 baseline cannot be reused safely."""


class Baseline:
    def __init__(self, output, identity):
        self.output = output.resolve()
        self.config = json.loads((self.output / "config.json").read_text())
        self.summary = json.loads((self.output / "summary.json").read_text())
        if self.config.get("scenario") not in ("E2-S1", "E2-S3") or not self.config.get("retain_c0_alpha"):
            raise BaselineMismatch("E2 run has no verified retained alpha; run E2 with --retain-c0-alpha")
        keys = ("dataset", "manifest_sha256", "threshold", "boundary_tolerance_px", "environment")
        if "modnet_source_sha256" in identity:
            keys += ("modnet_source_sha256",)
        for key in keys:
            if fingerprint(self.config.get(key)) != fingerprint(identity.get(key)):
                raise BaselineMismatch(f"E2 baseline differs in {key}; run E2 with --retain-c0-alpha")
        files = self.config["output_files"]
        results = self.output / files.get("quality", files["results"])
        with results.open(newline="", encoding="utf-8") as stream:
            self.rows = {}
            for row in csv.DictReader(stream, strict=True):
                key = row["image_id"], row["configuration_id"]
                if key in self.rows:
                    raise BaselineMismatch("Duplicate rows in E2 baseline")
                self.rows[key] = row
        self.identity = {
            "path": str(self.output), "config_sha256": sha256(self.output / "config.json"),
            "summary_sha256": sha256(self.output / "summary.json"), "results_sha256": sha256(results),
        }

    def check_method(self, method, signature, configs, refiner):
        saved = (self.summary["method_loads"].get(method) or {}).get("signature")
        if fingerprint(saved) != fingerprint(signature):
            raise BaselineMismatch(f"E2 parameters, checkpoint or device differ for {method}")
        for cfg in configs:
            if self.config["configurations"].get(cfg.identifier) != vars(cfg):
                raise BaselineMismatch(f"E2 configuration differs: {cfg.identifier}")
            if cfg.refined and fingerprint(self.config["classical_refinement"]) != fingerprint(refiner):
                raise BaselineMismatch("E2 refinement parameters differ")

    def prediction(self, image_id, cfg, source_digest, reference_digest, shape):
        row = self.rows.get((image_id, cfg.identifier))
        if (
            not row or row["status"] not in SUCCESS or row["condition"] != "C0"
            or row["method"] != cfg.method or row["output_semantics"] != cfg.semantics
            or row["dataset"] != self.config["dataset"]
            or (int(row["image_height"]), int(row["image_width"])) != shape
        ):
            raise BaselineMismatch(f"No successful E2 C0 row for {image_id}/{cfg.identifier}")
        if (row.get("source_sha256"), row.get("reference_sha256")) != (source_digest, reference_digest):
            raise BaselineMismatch(f"E2 image or reference bytes changed for {image_id}")
        relative = row.get("alpha_path")
        path = (self.output / relative).resolve() if relative else None
        if (
            path is None or not path.is_relative_to(self.output) or not path.is_file()
            or sha256(path) != row.get("alpha_sha256")
        ):
            raise BaselineMismatch(f"E2 alpha is missing or invalid for {image_id}/{cfg.identifier}")
        mask = checked_alpha(np.load(path, allow_pickle=False), shape, binary=cfg.semantics == "binary_mask")
        signature = self.summary["method_loads"][cfg.method]["signature"]
        expected = fingerprint({
            "configuration": vars(cfg), "method": signature, "threshold": self.config["threshold"],
            "boundary_tolerance_px": self.config["boundary_tolerance_px"],
            "refinement": self.config["classical_refinement"] if cfg.refined else None,
        })
        if row["config_hash"] != expected or any(
            row[key] != (signature[key] or "") for key in ("device", "checkpoint_id", "checkpoint_sha256")
        ):
            raise BaselineMismatch(f"E2 baseline row provenance differs: {image_id}/{cfg.identifier}")
        full = {metric: float(row[metric]) if row[metric] else None for metric in METRICS}
        if any(value is not None and (
            not math.isfinite(value) or value < 0 or (metric != "sad" and value > 1)
        ) for metric, value in full.items()):
            raise BaselineMismatch(f"Invalid E2 baseline metrics: {image_id}/{cfg.identifier}")
        return row, mask, full
