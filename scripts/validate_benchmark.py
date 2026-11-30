#!/usr/bin/env python3
"""Audit integrated benchmark results and record manual protocol approval."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from _e2_results import fingerprint, sha256, write_json
from validate_e2_results import EXPECTED, number, read_json, unique_rows, validate
from face_processing_benchmark.evaluation.e2 import METRICS, SUCCESS

FREEZE = "results/benchmark/protocol_freeze.json"
STAGES = {"e1", "e2-s1", "e2-s2", "e3"}


def audit(run_dir):
    from run_all import DONE, artifact_identity, inspect_results

    state = read_json(run_dir / "manifest.json")
    manifest = read_json(run_dir / "run_manifest.json")
    if (not state.get("protocol") or manifest["inputs"] != state["inputs"]
            or any(manifest.get(key) != value for key, value in state["protocol"].items())
            or any(manifest[key] != state[key] for key in ("mode", "run_id", "status", "options"))):
        raise ValueError("Run manifests disagree")
    if state["mode"] == "ppm500" and (
        manifest["trimap_status"] != "frozen" or set(state["stages"]) != STAGES
    ):
        raise ValueError("Unexpected final protocol or stages")
    reports = {}
    for stage, entry in state["stages"].items():
        if entry["status"] not in DONE:
            raise ValueError(f"Incomplete stage: {stage}")
        output = Path(entry["result_dir"])
        if artifact_identity(output) != entry["artifact_sha256"]:
            raise ValueError(f"Changed numeric artifacts: {stage}")
        inputs = state["inputs"]["e1" if stage == "e1" else "segmentation"]
        config = read_json(output / "config.json")
        summary = read_json(output / "summary.json")
        if manifest["effective_stages"][stage] != {"config.json": config, "summary.json": summary}:
            raise ValueError(f"Effective stage metadata differs: {stage}")
        if Path(inputs["manifest"]).is_file() and sha256(Path(inputs["manifest"])) != inputs["manifest_sha256"]:
            raise ValueError(f"Dataset manifest changed: {stage}")
        rows, failures = inspect_results(stage, output, inputs)
        if (rows, failures) != (entry["rows"], entry["failures"]):
            raise ValueError(f"Recorded counts differ: {stage}")
        report = {"rows": rows, "failures": failures}
        if stage == "e1":
            report.update(audit_e1(output, inputs))
        elif stage == "e3":
            report.update(audit_e3(output, state, inputs, config))
        else:
            validate(output, require_final=state["mode"] == "ppm500")
        reports[stage] = report
    return {"mode": state["mode"], "stages": reports,
            "scientifically_complete": state["mode"] == "ppm500"
            and all(not (report["failures"] or report.get("baseline_unavailable")
                         or report.get("invalid_common_region")) for report in reports.values())}


def audit_e1(output, inputs):
    rows = unique_rows(output / "per_image.csv",
                       lambda row: (row["sample_id"], row["detector"], row["strategy"]))
    source = Path(inputs["manifest"])
    if source.is_file():
        image_ids = set(inputs["image_ids"])
        samples = {key: row["image_id"] for key, row in unique_rows(
            source, lambda row: row["sample_id"],
        ).items() if row["image_id"] in image_ids}
        expected = product(samples, inputs["configurations"], inputs["strategies"])
        if rows.keys() != set(expected):
            raise ValueError("E1 sample/detector/strategy keys differ from the input manifest")
    else:
        samples = {row["sample_id"]: row["image_id"] for row in rows.values()}
        if rows.keys() != set(product(samples, inputs["configurations"], inputs["strategies"])):
            raise ValueError("E1 sample/detector/strategy keys do not form a complete grid")
    failures = Counter()
    for row in rows.values():
        if samples[row["sample_id"]] != row["image_id"]:
            raise ValueError("E1 sample is assigned to a different image")
        if row["status"] == "ok":
            for metric in ("error_normalized", "error_px"):
                number(row[metric], metric)
        elif row["status"] == "error" and row["error_reason"]:
            failures[row["failure_stage"]] += 1
        else:
            raise ValueError("Invalid E1 status or missing failure reason")
    return {"failure_stages": dict(failures)}


def audit_e3(output, state, inputs, config):
    path = output / "per_image_condition.csv"
    rows = unique_rows(path, lambda row: (row["image_id"], row["configuration_id"], row["condition"]))
    if rows.keys() != set(product(inputs["image_ids"], inputs["configurations"], ("C0", "C1", "C2"))):
        raise ValueError("E3 image/configuration/condition keys differ")
    pairs = unique_rows(output / "paired_differences.csv",
                        lambda row: (row["image_id"], row["configuration_id"], row["condition"]))
    if pairs.keys() != set(product(inputs["image_ids"], inputs["configurations"], ("C1", "C2"))):
        raise ValueError("E3 paired results are incomplete")
    transformations = unique_rows(output / "transformations.csv",
                                  lambda row: (row["image_id"], row["condition"]))
    if transformations.keys() != set(product(inputs["image_ids"], ("C0", "C1", "C2"))):
        raise ValueError("E3 transformation manifest is incomplete")
    counts = Counter()
    baseline = config["baseline"]
    if isinstance(baseline, dict):
        from run_all import baseline_ready

        source = Path(baseline["path"])
        if state["mode"] == "ppm500" and source.resolve() != Path(
            state["stages"]["e2-s1"]["result_dir"],
        ).resolve():
            raise ValueError("E3 C0 must come from the integrated E2-S1")
        source_config = read_json(source / "config.json")
        files = source_config["output_files"]
        results = source / files.get("quality", files["results"])
        if any(sha256(path) != baseline[key] for path, key in (
            (source / "config.json", "config_sha256"), (source / "summary.json", "summary_sha256"),
            (results, "results_sha256"),
        )) or not baseline_ready(source, inputs):
            raise ValueError("E3 references an incompatible or incomplete E2 baseline")
        originals = unique_rows(results, lambda row: (row["image_id"], row["configuration_id"]))
        base_summary = read_json(source / "summary.json")
    else:
        originals = {}
        if state["mode"] == "ppm500":
            raise ValueError("Final E3 has no E2 C0 baseline")
    from run_e3 import DEFAULT_DETECTOR

    summary = read_json(output / "summary.json")
    for key, row in rows.items():
        spec = config["configurations"][key[1]]
        expected_detector = config["detector"]["method_id"]
        if (row["method"] != spec["method"] or row["output_semantics"] != spec["semantics"]
                or row["dataset"] != inputs["dataset"] or row["detector_used"] != expected_detector
                or state["mode"] == "ppm500" and expected_detector != DEFAULT_DETECTOR):
            raise ValueError("E3 method, dataset, detector or output semantics differ")
        if row["transform_id"] != transformations[(key[0], key[2])]["transform_id"]:
            raise ValueError("E3 condition does not match its transformation")
        signature = (summary["methods"][spec["method"]] or {}).get("signature")
        if row.get("alpha_sha256") and originals:
            signature = base_summary["method_loads"][spec["method"]]["signature"]
        if not signature or any(row[field] != (signature[field] or "") for field in (
            "device", "checkpoint_id", "checkpoint_sha256",
        )):
            raise ValueError("E3 device or checkpoint provenance differs")
        if row["config_hash"] != fingerprint((
            config["configuration_sha256"], key[1], signature, key[2], row["transform_id"] or None,
        )):
            raise ValueError("E3 configuration fingerprint differs")
        status = row["status"]
        valid = status in SUCCESS
        common = int(row["common_region_pixels"] or "0")
        if common < 0 or row["common_region_status"] != ("ok" if common else "invalid"):
            raise ValueError("E3 common region status differs from the geometry")
        if not common and row["common_region_reason"] != "empty_common_region":
            raise ValueError("Invalid E3 common region requires a reason")
        if status not in (*SUCCESS, "error", "unavailable") or not valid and not row["error_reason"]:
            raise ValueError("Invalid E3 status or missing failure reason")
        counts["baseline_unavailable"] += status == "unavailable"
        counts["invalid_common_region"] += not common
        if valid and common and key[2] != "C0" and rows[(*key[:2], "C0")]["status"] in SUCCESS:
            counts[f"eligible:{key[1]}:{key[2]}"] += 1
        for metric in METRICS:
            for region, required in (("full", valid), ("common", valid and common > 0)):
                value = row[f"{metric}_{region}"]
                if value:
                    if not required:
                        raise ValueError("Unexpected metric in an invalid E3 region")
                    number(value, metric, None if metric == "sad" else 1)
                elif required and metric != "boundary_f1":
                    raise ValueError(f"Missing {metric} in a valid E3 region")
                elif required:
                    counts["undefined_boundary_f1"] += 1
        if key[2] == "C0" and valid:
            original = originals[key[:2]]
            alpha = (Path(baseline["path"]) / original["alpha_path"]).resolve()
            if (not alpha.is_relative_to(Path(baseline["path"]).resolve())
                    or not alpha.is_file() or sha256(alpha) != original["alpha_sha256"]
                    or any(row[field] != original[field] for field in ("alpha_path", "alpha_sha256"))):
                raise ValueError("E3 C0 alpha provenance differs from E2")
            if row["c0_source"] != baseline["path"] or any(
                (float(row[f"{metric}_full"]) if row[f"{metric}_full"] else None)
                != (float(original[metric]) if original[metric] else None) for metric in METRICS
            ):
                raise ValueError("E3 C0 metrics disagree with E2")
        if key[2] != "C0":
            base = rows[(*key[:2], "C0")]
            pair = pairs[key]
            eligible = valid and base["status"] in SUCCESS and common > 0
            if pair["paired_eligible"] != str(eligible) or (pair["baseline_status"], pair["condition_status"]) != (
                base["status"], status,
            ):
                raise ValueError("E3 pairing status disagrees with condition results")
            for metric in METRICS:
                col = f"{metric}_common"
                left, right = base[col], row[col]
                value = pair[f"delta_{col}"]
                expected = float(right) - float(left) if eligible and left and right else None
                if (number(value, col, signed=True) if value else None) != expected:
                    raise ValueError("E3 paired metric differs from condition results")
    return dict(counts)


def freeze_identity(protocol):
    return fingerprint({key: protocol[key] for key in (
        "git_commit", "yaml", "models", "metrics_source_sha256", "trimap_radius",
    )} | {"environment": protocol["environment"]})


def require_freeze(root, protocol):
    path = root / FREEZE
    if not path.is_file():
        raise ValueError("Final evaluation requires manual approval via validate_benchmark.py freeze")
    approval = read_json(path)
    if (not approval.get("tests_manually_approved") or approval["selected_radius"] != protocol["trimap_radius"]
            or approval["protocol_sha256"] != freeze_identity(protocol)
            or approval["final_inputs_sha256"] != protocol["input_content_sha256"]
            or approval["selection_sha256"] != sha256(Path(approval["selection"]))
            or approval["technical_manifest_sha256"] != sha256(
                Path(approval["technical_run"]) / "run_manifest.json")):
        raise ValueError("Frozen protocol or dataset differs; review and record approval again")
    protocol["approval"] = approval


def freeze(selection, technical_run, *, tests_approved):
    from _e2_environment import environment
    from _run_manifest import capture
    from run_all import ORDER, ROOT, resolve_inputs
    from select_trimap_radius import validate_selection

    if not tests_approved:
        raise ValueError("Record manual test approval with --tests-approved")
    selection = selection.resolve(strict=True)
    selected = validate_selection(selection)
    technical_run = technical_run.resolve(strict=True)
    report = audit(technical_run)
    if (report["mode"] != "test" or set(report["stages"]) != {"e1", "e2-s3", "e3"}
            or report["stages"]["e3"]["baseline_unavailable"]):
        raise ValueError("Technical validation needs E1, E2-S3, E3 and verified C0")
    state = read_json(technical_run / "manifest.json")
    if (set(state["inputs"]["segmentation"]["configurations"]) != EXPECTED.keys()
            or any(not report["stages"]["e3"].get(f"eligible:{cfg}:{condition}")
                   for cfg in EXPECTED for condition in ("C1", "C2"))):
        raise ValueError("Technical validation requires valid C0 pairs for every configuration and condition")
    technical = read_json(technical_run / "run_manifest.json")
    if "e2-s3" not in technical["effective_stages"] or technical["environment"].get("git_commit") is None:
        raise ValueError("Technical run has no reproducible software identity")
    inputs = resolve_inputs("ppm500", ORDER)
    if (len(inputs["e1"]["image_ids"]) != 1000
            or set(inputs["e1"]["configurations"]) != {"viola_jones", "hog_svm", "yunet", "scrfd"}
            or set(inputs["segmentation"]["configurations"]) != EXPECTED.keys()):
        raise ValueError("Final input and configuration counts differ from the protocol")
    protocol = capture(ROOT, ORDER, inputs, environment(ROOT), strict=True)
    if protocol["trimap_radius"] != selected:
        raise ValueError("Set the selected radius in configs/experiments/e2_background_removal.yaml")
    if freeze_identity(technical) != freeze_identity(protocol):
        raise ValueError("Technical run parameters, code, checkpoints or environment differ")
    dataset_root = (ROOT / protocol["yaml"]["configs/common.yaml"]["paths"]["datasets_root"]).resolve()
    for dataset in ("lfw", "ppm100", "p3m500np"):
        integrity = read_json(dataset_root / dataset / "processed/validation/summary.json")
        if integrity["dataset"] != dataset or integrity["status"] != "PASS":
            raise ValueError(f"Dataset integrity validation has not passed: {dataset}")
    for name, model in protocol["models"].items():
        if name in ("viola_jones", "yunet", "scrfd", "modnet", "birefnet_portrait") and not (
            model["artifact"] and model["artifact"]["sha256"]
        ):
            raise ValueError(f"Missing checkpoint for {name}")
    destination = ROOT / FREEZE
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, {
        "protocol_sha256": freeze_identity(protocol), "final_inputs_sha256": protocol["input_content_sha256"],
        "selection": str(selection), "selection_sha256": sha256(selection), "selected_radius": selected,
        "technical_run": str(technical_run), "technical_manifest_sha256": sha256(technical_run / "run_manifest.json"),
        "tests_manually_approved": True,
    })
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check")
    check.add_argument("run_dir", type=Path)
    approval = commands.add_parser("freeze")
    approval.add_argument("selection", type=Path)
    approval.add_argument("technical_run", type=Path)
    approval.add_argument("--tests-approved", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "check":
            import json
            print(json.dumps(audit(args.run_dir), indent=2))
        else:
            print(f"Frozen protocol: {freeze(args.selection, args.technical_run, tests_approved=args.tests_approved)}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Benchmark validation failed: {exc}\n")


if __name__ == "__main__":
    main()
