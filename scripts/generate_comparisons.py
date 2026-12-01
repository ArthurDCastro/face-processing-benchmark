#!/usr/bin/env python3
"""Generate qualitative comparison panels from recorded benchmark results."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from _e2_results import fingerprint, sha256, write_json
from create_test_samples import raw_file, read_samples
from run_e1 import DEFAULT_CONFIG as E1_CONFIG
from run_e2 import DEFAULT_CONFIG as E2_CONFIG
from run_e2 import ROOT, load_yaml, method_definition, read_reference, read_rgb
from run_e3 import detector_definition

from face_processing_benchmark.evaluation.e2 import PROCESSING_ERRORS, SUCCESS
from face_processing_benchmark.evaluation.e3_geometry import transform_reference
from face_processing_benchmark.methods.alignment.cropping import CroppingAligner, CroppingConfig
from face_processing_benchmark.methods.alignment.synthetic import render_variant

DEFAULT_METRIC = {"e1": "error_normalized", "e2": "iou", "e3": "iou_common"}


class NoSelection(ValueError):
    pass


def latest_benchmark(root):
    runs = [path.parent for path in root.glob("*/run-*/manifest.json")]
    if not runs:
        raise ValueError(f"No run_all execution found in {root}")
    return max(runs, key=lambda path: (path.name.split("-", 2)[1], path.stat().st_mtime_ns))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, strict=True))


def model(row):
    return row.get("configuration_id") or row["detector"]


def group(row):
    return model(row), row.get("condition") or row.get("strategy", "")


def rank(rows, metric, n, direction):
    grouped = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if row["status"] in SUCCESS and value not in ("", None):
            score = float(value)
            if math.isfinite(score):
                grouped[group(row)].append((score, row))
    for entries in grouped.values():
        entries.sort(key=lambda item: (
            direction * item[0], item[1]["image_id"], item[1].get("sample_id", ""),
        ))
        yield from (("best", row) for _, row in entries[:n])
        yield from (("worst", row) for _, row in reversed(entries[max(n, len(entries) - n):]))


def selected_id(sources, dataset_root, query):
    search = Path(query)
    if query in sources:
        return query
    matches = [
        key for key, (image, _) in sources.items()
        if query == image or (search.is_absolute() and search.resolve() == (dataset_root / image).resolve())
        or (len(search.parts) == 1 and query in (Path(image).name, Path(image).stem))
    ]
    if len(matches) != 1:
        if matches:
            raise ValueError(f"Image path or ID is ambiguous: {query}")
        raise NoSelection(f"Image path or ID not found: {query}")
    return matches[0]


def run_directory(path, experiment):
    path = path.resolve(strict=True)
    if not (path / "config.json").is_file():
        if not experiment:
            raise ValueError("Specify --experiment when using the benchmark parent directory")
        paths = ("e2-s3", "e2-s1") if experiment == "e2" else (experiment,)
        for name in paths:
            if (path / name / "config.json").is_file():
                return path / name
        state = json.loads((path / "manifest.json").read_text())
        for name in paths:
            entry = state["stages"].get(name, {})
            if entry.get("result_dir"):
                return Path(entry["result_dir"]).resolve(strict=True)
        raise NoSelection(f"No compatible child directory for {experiment}")
    return path


def artifact(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Comparison artifact is missing or outside the run: {value}")
    return path


def panel(images, title):
    width, height = 300, 235
    tiles = []
    for label, rgb in images:
        scale = min(width / rgb.shape[1], (height - 24) / rgb.shape[0], 1)
        size = tuple(max(1, round(side * scale)) for side in rgb.shape[:2][::-1])
        preview = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        canvas = np.full((height, width, 3), 242, dtype=np.uint8)
        x, y = (width - size[0]) // 2, 24 + (height - 24 - size[1]) // 2
        canvas[y:y + size[1], x:x + size[0]] = preview
        cv2.putText(canvas, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (28, 28, 28), 1, cv2.LINE_AA)
        tiles.append(canvas)
    body = np.concatenate(tiles, axis=1)
    banner = np.full((27, body.shape[1], 3), 230, dtype=np.uint8)
    cv2.putText(banner, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (25, 25, 25), 1, cv2.LINE_AA)
    return np.concatenate((banner, body), axis=0)


def gray(alpha):
    return np.repeat(np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)


def cutout(image, alpha):
    return np.rint(image * alpha[..., None] + 230 * (1 - alpha[..., None])).astype(np.uint8)


def restore_config(current, saved):
    if not saved:
        return current
    return replace(current, **{
        key: Path(value) if isinstance(getattr(current, key), Path)
        else tuple(value) if isinstance(getattr(current, key), tuple)
        else value
        for key, value in saved.items()
    })


class Comparisons:
    def __init__(self, path, experiment, *, recorded_only=False):
        self.path = path
        self.recorded_only = recorded_only
        self.config = json.loads((path / "config.json").read_text())
        self.experiment = ("e1" if self.config.get("dataset") == "lfw" else
                           "e3" if self.config.get("experiment_id") == "e3_preprocessing_effect" else "e2")
        if experiment and experiment != self.experiment:
            raise ValueError("The selected directory belongs to a different experiment")
        self.spec_path = E1_CONFIG if self.experiment == "e1" else E2_CONFIG
        self.spec = load_yaml(self.spec_path, "experiment")
        self.common = load_yaml(ROOT / self.spec["config_files"]["common"], "common")
        self.methods_path = ROOT / self.spec["config_files"]["methods"]
        self.registry = load_yaml(self.methods_path, "methods")
        self.dataset = self.config["dataset"]
        self.dataset_root = (ROOT / self.common["paths"]["datasets_root"]).resolve()
        self.methods = None
        self.active = None
        self.engine = None
        self.refiner = None
        if self.experiment == "e1":
            path = ROOT / self.config.get("manifest", self.spec["sampling"]["manifest"])
            self.check_manifest(path)
            variants = read_csv(path)
            self.variants = {row["sample_id"]: row for row in variants}
            self.sources = {row["image_id"]: (row["image"], None) for row in variants}
            self.rows = [row for row in read_csv(self.path / "per_image.csv") if row["strategy"] == "cropping"]
        else:
            path = ROOT / self.config["manifest"]
            self.check_manifest(path)
            self.sources = {key: (source, matte) for key, source, matte in read_samples(path)}
            if self.experiment == "e3":
                self.rows = [row for row in read_csv(self.path / "per_image_condition.csv") if row["condition"] in ("C0", "C1", "C2")]
                self.transforms = {(row["image_id"], row["condition"]): row
                                   for row in read_csv(self.path / "transformations.csv")}
            else:
                files = self.config.get("output_files", {})
                result = files.get("quality", files.get("results", "per_image.csv"))
                if self.config.get("scenario") == "E2-S2":
                    raise ValueError("Select a quality run (E2-S1 or E2-S3)")
                self.rows = read_csv(self.path / result)

    def check_manifest(self, path):
        if self.config.get("manifest_sha256") and sha256(path) != self.config["manifest_sha256"]:
            raise ValueError("Source manifest differs from the recorded run")

    def e1_panels(self, row, original):
        variant = self.variants[row["sample_id"]]
        canvas = self.spec["synthetic_canvas"]
        transformed = render_variant(original, variant, (canvas["width_px"], canvas["height_px"]))
        relative = row.get("output_image")
        if relative:
            aligned = read_rgb(artifact(self.path, relative))
            label = "Recorded alignment"
        elif self.recorded_only:
            raise NoSelection("No recorded alignment")
        else:
            name = row["detector"]
            if name != self.active:
                self.engine = None
                config, build = detector_definition(name, self.methods_path)
                summary = json.loads((self.path / "summary.json").read_text())
                signature = summary.get("detector_signatures", {}).get(name) or {}
                config = restore_config(config, signature.get("parameters"))
                checkpoint = getattr(config, "model_path", getattr(config, "cascade_path", None))
                if checkpoint and signature.get("checkpoint_sha256") and sha256(checkpoint) != signature["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint differs from the recorded {name} run")
                self.engine = build(config)
                self.active = name
            box = self.engine.detect(transformed).largest_face
            if box is None:
                raise ValueError("Could not reproduce face detection")
            target = tuple(canvas["target_center_fraction_xy"])
            aligner = CroppingAligner(CroppingConfig(target))
            aligned = aligner.align(transformed, box).image
            label = "Recreated alignment"
        return [("Source LFW", original), ("Synthetic input", transformed), (label, aligned)]

    def aligned_input(self, row, image, reference):
        if self.experiment == "e2" or row.get("condition") == "C0":
            return image, reference
        condition = row["condition"]
        geometry = self.transforms[row["image_id"], condition]
        args = self.config["alignment"][condition]
        aligner = CroppingAligner(CroppingConfig(**args))
        result = aligner.align(image, tuple(json.loads(geometry["face_box"])))
        if result.matrix.tolist() != json.loads(geometry["matrix"]):
            raise ValueError("Recreated alignment does not match the recorded transformation")
        shape = {
            "matrix": result.matrix, "output_size": result.image.shape[:2][::-1],
            "source_bounds": json.loads(geometry["source_bounds"]),
            "valid_bounds": json.loads(geometry["valid_bounds"]),
        }
        return result.image, transform_reference(reference, condition, shape)

    def base_prediction(self, row, image):
        name = row["method"]
        if name != self.active:
            self.engine = None
            definition = method_definition(name, self.registry, self.methods_path, self.common["seed"])
            if self.methods is None:
                summary = json.loads((self.path / "summary.json").read_text())
                self.methods = summary.get("method_loads", summary.get("methods", {}))
            saved = (self.methods.get(name) or {}).get("signature", {})
            config = restore_config(definition.config, saved.get("parameters"))
            self.engine = definition.build(config)
            checkpoint = row.get("checkpoint_sha256")
            if checkpoint and getattr(self.engine, "checkpoint_sha256", None) != checkpoint:
                raise ValueError(f"Checkpoint differs from the recorded {name} run")
            self.active = name
        result = self.engine.segment(image)
        if result.status != "ok" or result.mask is None:
            raise ValueError(result.error_reason or "Could not recreate the segmentation")
        return result

    def refine(self, image, base):
        if self.refiner is None:
            from face_processing_benchmark.methods.segmentation.classical.closed_form_matting import (
                ClosedFormMattingConfig,
            )
            from face_processing_benchmark.methods.segmentation.classical.refinement import (
                ClassicalMattingRefiner, RefinementConfig, TrimapConfig,
            )

            settings = self.config.get("classical_refinement")
            if settings:
                trimap = RefinementConfig(True, TrimapConfig(**settings["trimap"]))
                solver = ClosedFormMattingConfig(**settings["solver"])
            else:
                registry_digest = self.config.get("configuration_sha256", {})
                for key, path in (("e2", E2_CONFIG), ("methods", self.methods_path)):
                    if registry_digest.get(key) and sha256(path) != registry_digest[key]:
                        raise ValueError("Refinement configuration differs from the recorded run")
                trimap = RefinementConfig.from_yaml(E2_CONFIG)
                solver = ClosedFormMattingConfig.from_yaml(self.methods_path)
            self.refiner = ClassicalMattingRefiner(trimap, solver)
        result = self.refiner.refine(image, base)
        if result.status not in SUCCESS or result.alpha is None:
            raise ValueError(result.error_reason or "Could not recreate the refinement")
        return result

    def segmentation_panels(self, entries, original, reference):
        image, truth = self.aligned_input(entries[0][1], original, reference)
        source_panel = ("Source", original)
        if self.experiment == "e3":
            common = json.loads(entries[0][1].get("common_bounds") or "null")
            if common:
                left, top, right, bottom = common
                marked = original.copy()
                cv2.rectangle(marked, (left, top), (right - 1, bottom - 1), (255, 185, 0),
                              max(2, min(marked.shape[:2]) // 150))
                source_panel = ("Source / common region", marked)
        base = None
        for category, row in entries:
            panels = [source_panel]
            if self.experiment == "e3":
                panels.append((f"{row['condition']} aligned input", image))
            name = row["method"]
            refined = row["configuration_id"].endswith("_closed_form_matting")
            if row.get("alpha_path"):
                alpha_root = self.path
                if self.experiment == "e3" and row["condition"] == "C0":
                    baseline = self.config["baseline"]
                    alpha_root = Path(baseline["path"])
                    if (str(alpha_root) != row["c0_source"]
                            or sha256(alpha_root / "config.json") != baseline["config_sha256"]):
                        raise ValueError("E3 C0 baseline differs from the recorded run")
                path = artifact(alpha_root, row["alpha_path"])
                if row.get("alpha_sha256") and sha256(path) != row["alpha_sha256"]:
                    raise ValueError(f"Retained alpha checksum changed: {path.name}")
                alpha = np.load(path, allow_pickle=False)
                label = "Recorded alpha"
            elif self.recorded_only:
                raise NoSelection("No recorded alpha")
            else:
                if base is None:
                    base = self.base_prediction(row, image)
                if refined:
                    result = self.refine(image, base)
                    alpha = result.alpha
                    panels.append(("Initial mask", gray(base.mask)))
                    if result.trimap is not None:
                        panels.append(("Trimap", gray(result.trimap)))
                else:
                    alpha = base.mask
                    if name == "mbs" and getattr(base, "saliency", None) is not None:
                        panels.append(("Saliency", gray(base.saliency)))
                label = "Recreated alpha"
            if alpha.shape != image.shape[:2] or not np.all((alpha >= 0) & (alpha <= 1)):
                raise ValueError("Invalid comparison alpha")
            foreground = cutout(image, alpha)
            panels.extend(((label, gray(alpha)), ("Reference alpha", gray(truth)),
                           ("Cutout", foreground)))
            yield category, row, panels, {
                "source": original,
                "alpha_predicted": alpha,
                "alpha_reference": truth,
                "cutout": foreground,
            }

    def generate(self, selected):
        def key(entry):
            row = entry[1]
            return row.get("method", row.get("detector")), row["image_id"], row.get("condition", "")

        for (_, image_id, _), entries in groupby(sorted(selected, key=key), key=key):
            source, matte = self.sources[image_id]
            original = read_rgb(raw_file(self.dataset_root.resolve(), self.dataset, source))
            if self.experiment == "e1":
                for category, row in entries:
                    yield category, row, self.e1_panels(row, original), {"source": original}
            else:
                reference = read_reference(
                    raw_file(self.dataset_root.resolve(), self.dataset, matte), original.shape[:2]
                )
                yield from self.segmentation_panels(list(entries), original, reference)


def run(args):
    root = (args.run_dir or latest_benchmark(ROOT / "results/benchmark")).resolve(strict=True)
    if args.run_dir is None:
        print(f"Using latest run_all execution: {root}")
    if args.experiment or (root / "config.json").is_file():
        return generate(args, run_directory(root, args.experiment), args.experiment, args.output)

    generated = []
    for experiment in DEFAULT_METRIC:
        try:
            path = run_directory(root, experiment)
            output = args.output / experiment if args.output else None
            generated.append(generate(args, path, experiment, output))
        except (NoSelection, FileNotFoundError) as exc:
            print(f"{experiment.upper()} skipped: {exc}")
    if not generated:
        raise ValueError("No eligible comparison in the selected benchmark run")
    return args.output or root



def analyzed_selection(comparison, rows, selection):
    source = comparison.path / selection["source_file"]
    if (selection["experiment"] != comparison.experiment
            or sha256(source) != selection["source_sha256"]):
        raise ValueError("Analysis does not belong to this experiment result file")
    fields = selection["group_fields"]
    for entry in selection["examples"]:
        groups = [entry["group"]] if "group" in entry else [entry["left"], entry["right"]]
        for group_key in groups:
            matches = [row for row in rows if row["image_id"] == entry["image_id"]
                       and row.get("sample_id") == entry.get("sample_id")
                       and row["status"] in SUCCESS and all(
                           (row["configuration_id"].endswith("_closed_form_matting")
                            if field == "refined" else row[field]) == value
                           for field, value in zip(fields, group_key, strict=True)
                       )]
            if len(matches) != 1:
                raise ValueError(f"Selected example has {len(matches)} matching rows: {entry}")
            row = dict(matches[0], selection_metric=entry["metric"], selection_value=entry["value"],
                       selection_id=fingerprint(entry), selection_side=groups.index(group_key)
                       if len(groups) > 1 else None)
            if len(groups) > 1:
                row["selection_metric"] = f"delta {entry['metric']}"
            yield entry["category"], row

def generate(args, path, experiment, output):
    comparison = Comparisons(path, experiment)
    metric = args.metric or DEFAULT_METRIC[comparison.experiment]
    rows = [row for row in comparison.rows
            if (not args.method or args.method in (model(row), row.get("method")))
            and (not args.condition or args.condition == group(row)[1])]
    analysis = None
    if comparison.experiment == "e3" and not getattr(args, "selection", None) and args.condition != "C0":
        rows = [row for row in rows if row["condition"] != "C0"]
    if getattr(args, "selection", None):
        analysis = json.loads(args.selection.read_text(encoding="utf-8"))
        selected = list(analyzed_selection(comparison, rows, analysis))
    elif args.path is not None:
        image_id = selected_id(comparison.sources, comparison.dataset_root, args.path)
        selected = [("selected", row) for row in rows
                    if row["image_id"] == image_id and row["status"] in SUCCESS]
    else:
        if args.n < 1:
            raise ValueError("--n must be positive")
        lower = metric.startswith(("error", "sad", "mse", "mae"))
        direction = 1 if (args.direction or ("lower" if lower else "higher")) == "lower" else -1
        selected = list(rank(rows, metric, args.n, direction))
    if not selected:
        raise NoSelection(f"No successful rows for this selection (metric: {metric})")
    output = output or Path(mkdtemp(prefix="comparisons-", dir=path))
    output.mkdir(parents=True, exist_ok=True)
    if analysis is not None:
        write_json(output / "selection.json", analysis)
    jobs = write_panels(comparison, selected, output, metric, all_methods=args.all_methods)
    print(f"Generated {jobs} comparison panels: {output}")
    return output


def write_panels(comparison, selected, output, metric, *, all_methods=False, separate=False):
    jobs = 0
    for category, row, panels, assets in comparison.generate(selected):
        key = fingerprint((category, row["image_id"], row.get("sample_id"), group(row), row.get("selection_id")))[:18]
        metric_label = row.get("selection_metric", metric)
        value = row.get("selection_value", row.get(metric) or "n/a")
        comparison_side = (" | left" if row.get("selection_side") == 0 else
                           " | right" if row.get("selection_side") == 1 else "")
        title = (f"{category} | {row['image_id']} | {' / '.join(group(row))} | "
                 f"{metric_label}={value}{comparison_side}")
        directory = output / category
        if all_methods:
            method, condition = group(row)
            if any(not re.fullmatch(r"[A-Za-z0-9_-]+", part)
                   for part in (method, condition) if part):
                raise ValueError("Invalid method or condition identifier in results")
            directory /= method
            if condition:
                directory /= condition
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / f"{key}.png"
        if not cv2.imwrite(str(dest), cv2.cvtColor(panel(panels, title), cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {dest}")
        if separate:
            for name, array in assets.items():
                asset = directory / f"{key}_{name}.png"
                if array.ndim == 2:
                    alpha = np.asarray(array, dtype=np.float32)
                    pixels = np.rint(np.clip(alpha, 0, 1) * 65535).astype(np.uint16)
                else:
                    pixels = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
                if not cv2.imwrite(str(asset), pixels):
                    raise OSError(f"Could not write {asset}")
        jobs += 1
    return jobs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Input run; defaults to the latest run_all execution.")
    parser.add_argument("--experiment", choices=tuple(DEFAULT_METRIC))
    select = parser.add_mutually_exclusive_group()
    select.add_argument("-n", "--n", type=int, help="Best and worst rows per model and condition.")
    select.add_argument("--selection", type=Path, help="Render the examples recorded in an analysis JSON.")
    select.add_argument("--path", help="Original image path, basename or manifest image ID.")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--method", help="Detector, segmenter or configuration ID.")
    methods.add_argument("--all-methods", action="store_true",
                         help="Group panels by method and condition; default to one result per tail.")
    parser.add_argument("--condition", help="Filter by E3 condition or E1 strategy.")
    parser.add_argument("--metric", help="CSV column used for ordering and labeling.")
    parser.add_argument("--direction", choices=("higher", "lower"), help="Override metric ordering.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.selection and (not args.experiment or args.method or args.condition or args.metric):
        parser.error("--selection requires --experiment and uses the analysis groups and metric")
    if args.n is None and args.path is None and args.selection is None:
        if not args.all_methods:
            parser.error("Specify --n, --path or --all-methods.")
        args.n = 1
    return parser, args


def main():
    parser, args = parse_args()
    try:
        run(args)
    except (*PROCESSING_ERRORS, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Comparison generation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
