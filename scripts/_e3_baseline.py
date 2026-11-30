"""Strict provenance and optional full-resolution E2 baseline reuse."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from _e2_results import fingerprint, sha256
from face_processing_benchmark.evaluation.segmentation_metrics import boundary_identity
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
        keys = ("dataset", "manifest_sha256", "threshold", "environment", "metric_version")
        if "modnet_source_sha256" in identity:
            keys += ("modnet_source_sha256",)
        for key in keys:
            saved, current = self.config.get(key), identity.get(key)
            if (key == "environment" and isinstance(saved, dict) and isinstance(current, dict)
                    and saved.get("c0_source_sha256") and current.get("c0_source_sha256")):
                saved = {field: value for field, value in saved.items() if field != "source_sha256"}
                current = {field: value for field, value in current.items() if field != "source_sha256"}
            if fingerprint(saved) == fingerprint(current):
                continue
            if key == "environment" and isinstance(saved, dict) and isinstance(current, dict):
                fields = sorted(field for field in saved.keys() | current.keys()
                                if fingerprint(saved.get(field)) != fingerprint(current.get(field)))
                key = f"environment ({', '.join(fields)})"
            raise BaselineMismatch(
                f"E2 baseline differs in {key}; use compatible E2 results with retained alpha"
            )
        files = self.config["output_files"]
        if boundary_identity(self.config) != boundary_identity(identity):
            raise BaselineMismatch("E2 boundary policy differs")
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

    def preflight(self, image_ids, configurations):
        failed = 0
        for image_id in image_ids:
            for key, spec in configurations.items():
                row = self.rows.get((image_id, key))
                if (row is None or row["condition"] != "C0" or row["dataset"] != self.config["dataset"]
                        or row["method"] != spec["method"] or row["output_semantics"] != spec["semantics"]
                        or self.config["configurations"].get(key) != spec):
                    raise BaselineMismatch(f"Missing or incompatible E2 C0 result for {image_id}/{key}")
                if row["status"] == "error":
                    failed += 1
                    continue
                if row["status"] not in SUCCESS:
                    raise BaselineMismatch(f"Unexpected E2 C0 status for {image_id}/{key}: {row['status']}")
                self.alpha_path(row, image_id, key)
        return failed

    def alpha_path(self, row, image_id, configuration_id):
        relative = row.get("alpha_path")
        path = (self.output / relative).resolve() if relative else None
        if (path is None or not path.is_relative_to(self.output) or not path.is_file()
                or not row.get("alpha_sha256")):
            raise BaselineMismatch(f"E2 C0 alpha missing for {image_id}/{configuration_id}")
        return path

    def check_method(self, method, signature, configs, refiner, *, check_refiner=True, allow_thread_difference=False):
        saved = (self.summary["method_loads"].get(method) or {}).get("signature")
        current = signature
        if allow_thread_difference and saved is not None:
            excluded = {"opencv_threads", "pytorch_threads"}
            saved = {key: value for key, value in saved.items() if key not in excluded}
            current = {key: value for key, value in current.items() if key not in excluded}
        if fingerprint(saved) != fingerprint(current):
            raise BaselineMismatch(f"E2 parameters, checkpoint or device differ for {method}")
        for cfg in configs:
            if self.config["configurations"].get(cfg.identifier) != vars(cfg):
                raise BaselineMismatch(f"E2 configuration differs: {cfg.identifier}")
            if cfg.refined and check_refiner and fingerprint(self.config["classical_refinement"]) != fingerprint(refiner):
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
        path = self.alpha_path(row, image_id, cfg.identifier)
        if sha256(path) != row["alpha_sha256"]:
            raise BaselineMismatch(f"E2 alpha checksum differs for {image_id}/{cfg.identifier}")
        mask = checked_alpha(np.load(path, allow_pickle=False, mmap_mode="r"), shape,
                             binary=cfg.semantics == "binary_mask")
        signature = self.summary["method_loads"][cfg.method]["signature"]
        expected = fingerprint({
            "configuration": vars(cfg), "method": signature, "threshold": self.config["threshold"],
            **boundary_identity(self.config),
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
