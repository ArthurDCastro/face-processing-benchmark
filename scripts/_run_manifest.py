"""Capture protocol inputs without loading models or opening images for inference."""

import csv
from pathlib import Path

import yaml

from _e2_results import fingerprint, sha256

METRIC_VERSION = "overlap-empty-one-and-boundary-undefined-v1"


def file_identity(path, expected=None):
    path = Path(path)
    actual = sha256(path) if path.is_file() else None
    if actual is not None and expected is not None and actual != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    return {"path": str(path), "sha256": actual, "expected_sha256": expected}



def input_content_digest(dataset_root, inputs, *, strict=False):
    from create_test_samples import raw_file, read_samples

    content = {}
    for spec in inputs.values():
        manifest, dataset = Path(spec["manifest"]), spec["dataset"]
        selected = set(spec["image_ids"])
        if dataset == "lfw":
            with manifest.open(encoding="utf-8", newline="") as stream:
                sources = {row["image"] for row in csv.DictReader(stream) if row["image_id"] in selected}
        else:
            sources = {path for image, *pair in read_samples(manifest) if image in selected for path in pair}
        files = {}
        for source in sorted(sources):
            try:
                files[source] = sha256(raw_file(dataset_root, dataset, source))
            except (OSError, ValueError):
                if strict:
                    raise
                files[source] = None
        content[dataset] = files
    return fingerprint((inputs, content))


def capture(root, experiments, inputs, runtime, *, detector=None, strict=False):
    from run_e3 import detector_definition

    def read(path):
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    configurations = {}
    roots = [root / "configs/experiments" / f"{name}.yaml" for name in (
        "e1_centering", "e2_background_removal", "e3_preprocessing_effect",
    )]
    for label, path in zip(("e1", "e2", "e3"), roots):
        if label in experiments or (label == "e2" and "e3" in experiments):
            data = read(path)
            configurations[str(path.relative_to(root))] = data
            for entry in data["config_files"].values():
                if entry not in configurations:
                    configurations[entry] = read(root / entry)
    common = configurations["configs/common.yaml"]
    registry = configurations["configs/methods.yaml"]["methods"]
    models = {}
    names = set(inputs.get("e1", {}).get("configurations", ()))
    if "e3" in experiments:
        names.add(detector or configurations["configs/experiments/e3_preprocessing_effect.yaml"]
                  ["preprocessing"]["detector"]["method_id"])
    names.update(item.removesuffix("_closed_form_matting")
                 for item in inputs.get("segmentation", {}).get("configurations", ()))
    if any(item.endswith("_closed_form_matting")
           for item in inputs.get("segmentation", {}).get("configurations", ())):
        names.add("closed_form_matting")
    for name in sorted(names):
        spec = registry[name]
        pinned = spec.get("checkpoint", {})
        model = {"registry": spec, "artifact": None}
        models[name] = model
        if name in ("viola_jones", "hog_svm", "yunet", "scrfd"):
            config, _ = detector_definition(name, root / "configs/methods.yaml")
            path = getattr(config, "model_path", getattr(config, "cascade_path", None))
            if path:
                model["artifact"] = file_identity(path, pinned.get("sha256"))
        if name not in ("modnet", "birefnet_portrait"):
            continue
        entry = spec["config_file"]
        params = read(root / entry)
        configurations[entry] = params
        values = params["parameters"]
        if name == "modnet":
            path = root / values["weights_path"]
            source = root / values["source_path"]
            from run_e2 import modnet_source_identity
            model["external_code_sha256"] = modnet_source_identity(root / entry) if source.is_dir() else None
        else:
            repo = "models--" + values["checkpoint_id"].replace("/", "--")
            source = root / values["cache_dir"] / repo / "snapshots" / values["revision"]
            path = source / pinned["filename"]
            model["external_code_sha256"] = fingerprint({
                file.name: sha256(file) for file in sorted(source.iterdir())
                if file.suffix in (".py", ".json") and file.is_file()
            }) if source.is_dir() else None
        model["artifact"] = file_identity(path, values.get("weights_sha256") or pinned.get("sha256"))
    refinement = configurations.get("configs/experiments/e2_background_removal.yaml", {}).get("classical_refinement")
    return {
        "schema_version": 1, "git_commit": runtime.get("git_commit"), "environment": runtime,
        "yaml": configurations, "inputs": inputs, "seed": common["seed"], "models": models,
        "input_content_sha256": input_content_digest(
            (root / common["paths"]["datasets_root"]).resolve(), inputs, strict=strict,
        ),
        "performance_defaults": common["performance"], "metric_version": METRIC_VERSION,
        "metrics_source_sha256": sha256(root / "src/face_processing_benchmark/evaluation/segmentation_metrics.py"),
        "trimap_radius": refinement["trimap"]["unknown_band_radius_px"] if refinement else None,
        "trimap_status": "development_default" if refinement else "not_applicable",
    }


def record_stage(output, root, paths, identity, *, config_file="config.json", summary_file="summary.json"):
    """Export standalone provenance using effective runtime signatures already collected."""
    import json

    from _e2_results import write_json

    documents = {}
    for path in paths:
        path = Path(path)
        key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        documents[key] = yaml.safe_load(path.read_text(encoding="utf-8"))
    common = next((document for document in documents.values() if document.get("kind") == "common"), {})
    effective = json.loads((output / config_file).read_text(encoding="utf-8"))
    summary = json.loads((output / summary_file).read_text(encoding="utf-8"))
    refinement = effective.get("classical_refinement") or summary.get("classical_refinement") or {}
    trimap = refinement.get("trimap") or {}
    write_json(output / "run_manifest.json", {
        "schema_version": 1, "dataset": identity["dataset"], "manifest": identity.get("manifest"),
        "manifest_sha256": identity["manifest_sha256"], "image_count": len(
            identity.get("image_ids", identity.get("images", ())),
        ),
        "seed": common.get("seed"), "yaml": documents, "environment": identity["environment"],
        "metric_version": identity.get("metric_version", "e1-normalized-centering-v1"),
        "trimap_radius": trimap.get("unknown_band_radius_px"),
        "effective_config": effective, "summary": summary,
    })
