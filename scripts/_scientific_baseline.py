"""Recover E3 full-image results from a verifiably equivalent E2 ledger."""

import json
from collections import Counter

from _e2_results import fingerprint, sha256
from generate_comparisons import read_csv

from face_processing_benchmark.evaluation.e2 import METRICS, SUCCESS
from face_processing_benchmark.evaluation.segmentation_metrics import boundary_identity
from face_processing_benchmark.evaluation.statistics import number


def metadata(path, name="config.json"):
    file = path / name
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}


def quality_file(path, config):
    files = config.get("output_files", {})
    return path / files.get("quality", files.get("results", "per_image.csv"))


def row_signature_matches(row, signature):
    return all(
        (row.get(key) or "") == (signature.get(key) or "")
        for key in ("device", "checkpoint_id", "checkpoint_sha256")
    )


def method_identity(signature):
    identity = {
        key: value
        for key, value in signature.items()
        if key not in {"opencv_threads", "pytorch_threads", "cuda_fallback_reason"}
    }
    parameters = identity.get("parameters")
    if isinstance(parameters, dict):
        requested = parameters.get("device")
        actual = identity.get("device")
        if actual and requested in ("auto", actual):
            identity["parameters"] = dict(parameters, device=actual)
    return identity


def missing_controls(rows):
    """Represent absent C0 rows using only identity observed in E3 treatments."""
    existing = {
        (r["image_id"], r["configuration_id"]) for r in rows if r["condition"] == "C0"
    }
    for row in list(rows):
        key = row["image_id"], row["configuration_id"]
        if (
            row["condition"] not in ("C1", "C2")
            or key in existing
            or not row.get("image_width")
        ):
            continue
        existing.add(key)
        identity = {
            field: row.get(field)
            for field in (
                "image_id",
                "configuration_id",
                "dataset",
                "method",
                "output_semantics",
                "image_width",
                "image_height",
                "device",
                "checkpoint_id",
                "checkpoint_sha256",
                "boundary_tolerance_px",
                "source_sha256",
                "reference_sha256",
                "config_hash",
                "transform_id",
            )
        }
        rows.append(
            dict(
                identity,
                condition="C0",
                status="unavailable",
                report_identity_condition=row["condition"],
                failure_stage="e2_baseline",
                error_reason="Linha de C0 ausente",
            )
        )


def recover(rows, e3, e3_config, e2):
    pending = [
        row
        for row in rows
        if row["condition"] == "C0"
        and (
            row["status"] == "unavailable"
            or (row["status"] in SUCCESS and number(row.get("pipeline_ms")) is None)
        )
    ]
    report = {"candidates": len(pending), "reused": [], "rejected": {}}
    if not pending:
        return report
    if e2 is None:
        report["rejected"] = {"E2 da mesma execução indisponível": len(pending)}
        return report

    saved = metadata(e2)
    source = quality_file(e2, saved)
    report["candidate_csv"] = str(source)
    identity_fields = (
        "dataset",
        "manifest_sha256",
        "input_metadata_sha256",
        "metric_version",
        "threshold",
    )
    mismatches = [
        key
        for key in identity_fields
        if saved.get(key) is None or saved[key] != e3_config.get(key)
    ]
    if "boundary_policy" not in saved or boundary_identity(saved) != boundary_identity(
        e3_config
    ):
        mismatches.append("boundary_policy")
    env2, env3 = saved.get("environment", {}), e3_config.get("environment", {})
    if not env2.get("c0_source_sha256") or env2["c0_source_sha256"] != env3.get(
        "c0_source_sha256"
    ):
        mismatches.append("c0_source_sha256")
    if "packages" not in env2 or env2["packages"] != env3.get("packages"):
        mismatches.append("packages")
    if saved.get("scenario") not in ("E2-S1", "E2-S3") or not source.is_file():
        mismatches.append("E2 quality CSV")
    if mismatches:
        report["rejected"] = {", ".join(mismatches): len(pending)}
        return report

    report["candidate_sha256"] = sha256(source)
    summary2, summary3 = metadata(e2, "summary.json"), metadata(e3, "summary.json")
    configs2, configs3 = (
        config.get("configurations", {}) for config in (saved, e3_config)
    )
    methods2, methods3 = summary2.get("method_loads", {}), summary3.get("methods", {})
    ref2 = saved.get("classical_refinement")
    ref3 = summary3.get("classical_refinement")
    index = {}
    for row in read_csv(source):
        key = row["image_id"], row["configuration_id"]
        index[key] = row if key not in index else None
    images = set(saved.get("image_ids", ())) & set(e3_config.get("image_ids", ()))
    rejected = Counter()
    for row in pending:
        image, config_id, method = (
            row[key] for key in ("image_id", "configuration_id", "method")
        )
        base = index.get((image, config_id))
        spec = configs2.get(config_id)
        if (
            not base
            or base["status"] not in SUCCESS
            or image not in images
            or base.get("condition") != "C0"
        ):
            rejected["imagem/resultado E2 indisponível ou duplicado"] += 1
            continue
        if (
            not spec
            or spec != configs3.get(config_id)
            or spec.get("method") != method
            or not all(
                row.get(key) and base.get(key) == row[key]
                for key in (
                    "dataset",
                    "method",
                    "output_semantics",
                    "image_width",
                    "image_height",
                )
            )
            or row["dataset"] != saved["dataset"]
            or spec.get("semantics") != row["output_semantics"]
            or number(base.get("boundary_tolerance_px")) is None
            or number(base.get("boundary_tolerance_px"))
            != number(row.get("boundary_tolerance_px"))
            or any(
                row.get(key) and row[key] != base.get(key)
                for key in ("source_sha256", "reference_sha256")
            )
        ):
            rejected["dataset/imagem/configuração divergente"] += 1
            continue
        sig2, sig3 = (
            (methods.get(method) or {}).get("signature") or {}
            for methods in (methods2, methods3)
        )
        refinement = ref2 if spec.get("refined") else None
        expected_hash = fingerprint(
            {
                "configuration": spec,
                "method": sig2,
                "threshold": saved["threshold"],
                **boundary_identity(saved),
                "refinement": refinement,
            }
        )
        e3_hash = fingerprint(
            (
                e3_config.get("configuration_sha256"),
                config_id,
                sig3,
                row.get("report_identity_condition", "C0"),
                row.get("transform_id") or None,
            )
        )
        if (
            not isinstance(sig2.get("parameters"), dict)
            or not sig2.get("device")
            or not isinstance(e3_config.get("configuration_sha256"), dict)
            or method_identity(sig2) != method_identity(sig3)
            or (
                method in ("modnet", "birefnet_portrait")
                and not sig2.get("checkpoint_sha256")
            )
            or (
                method == "modnet"
                and (
                    not saved.get("modnet_source_sha256")
                    or saved["modnet_source_sha256"]
                    != e3_config.get("modnet_source_sha256")
                )
            )
            or not row_signature_matches(base, sig2)
            or not row_signature_matches(row, sig3)
            or base.get("config_hash") != expected_hash
            or row.get("config_hash") != e3_hash
            or (spec.get("refined") and (not ref2 or ref2 != ref3))
        ):
            rejected["parâmetros/checkpoint/refinamento divergentes"] += 1
            continue

        full = {f"{metric}_full": number(base.get(metric)) for metric in METRICS}
        full = {
            key: value
            for key, value in full.items()
            if value is not None and 0 <= value and (key == "sad_full" or value <= 1)
        }
        if not full:
            rejected["métricas E2 indefinidas"] += 1
            continue
        timing_context = (
            "cpu",
            "logical_cpus",
            "os",
            "python",
            "packages",
            "thread_environment",
            "nvidia",
            "cuda_visible_devices",
        )
        compatible = (
            all(
                sig2.get(key) == sig3.get(key)
                for key in (
                    "opencv_threads",
                    "pytorch_threads",
                    "cuda_fallback_reason",
                )
            )
            and all(
                key in env2 and env2[key] == env3.get(key) for key in timing_context
            )
            and saved.get("method_workers") is not None
            and saved["method_workers"] == e3_config.get("method_workers")
            and saved.get("photo_workers", {}).get(method) == 1
        )
        recover_metrics = row["status"] == "unavailable"
        if recover_metrics:
            row.update(
                {
                    f"{metric}_{scope}": None
                    for scope in ("common", "full")
                    for metric in METRICS
                }
            )
            row.update(
                total_ms=None, pipeline_ms=None, inference_ms=None, segmentation_ms=None
            )
            row.update(
                full,
                status=base["status"],
                c0_source=str(e2),
                failure_stage="",
                error_reason="",
                report_recovered=True,
                report_alpha_path=base.get("alpha_path"),
            )
        reference_ms = number(base.get("total_ms"))
        if not compatible and reference_ms is not None and reference_ms >= 0:
            row["report_e2_reference_ms"] = reference_ms
        if compatible:
            for key in ("total_ms", "inference_ms"):
                value = number(base.get(key))
                if (
                    value is not None
                    and value >= 0
                    and (key == "total_ms" or number(row.get(key)) is None)
                ):
                    row[key] = value
                    if key == "total_ms":
                        row.update(
                            segmentation_ms=value, pipeline_ms=value, preprocessing_ms=0
                        )
        report["reused"].append(
            {
                "image_id": image,
                "configuration_id": config_id,
                "source_csv": str(source),
                "metrics": sorted(full) if recover_metrics else [],
                "e2_reference_ms": row.get("report_e2_reference_ms"),
                "timing_note": (
                    "Ambiente ou paralelismo diferente"
                    if row.get("report_e2_reference_ms") is not None
                    else None
                ),
                "timing_fields": [
                    key
                    for key in ("pipeline_ms", "inference_ms")
                    if number(row.get(key)) is not None
                ],
            }
        )
    report["rejected"] = dict(rejected)
    return report
