#!/usr/bin/env python3
"""Gere tabelas, figuras e exemplos científicos a partir dos CSVs de E1–E3."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from _e2_results import sha256, write_json
from _scientific_baseline import metadata, missing_controls, quality_file, recover
from _scientific_outputs import (
    QUALITY,
    archive_sources,
    display_groups,
    figures,
    table,
    verify_latex,
)
from analyze_experiment import SPECS, analyze
from generate_comparisons import (
    Comparisons,
    NoSelection,
    analyzed_selection,
    read_csv,
    run_directory,
    write_panels,
)

from face_processing_benchmark.evaluation.e2 import PROCESSING_ERRORS, SUCCESS
from face_processing_benchmark.evaluation.statistics import number

LOGGER = logging.getLogger(__name__)


def row_key(row, experiment):
    if experiment == "e1":
        return row["strategy"], row["detector"]
    return row["condition"] if experiment == "e3" else "", row["configuration_id"]


def base_groups(rows, experiment):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = row_key(row, experiment)
        if experiment == "e1" and key[0] != "cropping":
            continue
        identity = (
            *key,
            row["image_id"],
            row.get("sample_id") if experiment == "e1" else None,
        )
        if identity in seen:
            raise ValueError(
                f"Linha duplicada ou repetição na visão de qualidade: {identity}"
            )
        seen.add(identity)
        groups[key].append(row)
    return groups


def measures(rows, experiment):
    if not rows:
        return {}
    valid = [row for row in rows if row["status"] in SUCCESS]
    field = "pipeline_ms" if experiment == "e3" else "total_ms"

    def values(key):
        return [
            x for row in valid if (x := number(row.get(key))) is not None and x >= 0
        ]

    times = values(field)
    inference = values("inference_ms")
    result = {
        "images": len({r["image_id"] for r in rows}),
        "valid_images": len({r["image_id"] for r in valid}),
        "inputs": len(rows),
        "valid_inputs": len(valid),
        "failures": sum(row["status"] == "error" for row in rows),
        "unavailable": sum(row["status"] == "unavailable" for row in rows),
        "time_field": field,
        "timed_inputs": len(times),
        "timed_images": len(
            {
                r["image_id"]
                for r in valid
                if (x := number(r.get(field))) is not None and x >= 0
            }
        ),
        "total_seconds": sum(times) / 1000 if times else None,
        "time_mean_ms": fmean(times) if times else None,
        "inference_inputs": len(inference),
        "inference_mean_ms": fmean(inference) if inference else None,
        "inference_total_seconds": sum(inference) / 1000 if inference else None,
    }
    if experiment == "e1":
        assessed = [str(row.get("success_normalized")).lower() for row in rows]
        if any(value in ("true", "false") for value in assessed):
            result["success_pct"] = 100 * assessed.count("true") / len(rows)
        metrics = ("error_px", "error_normalized")
    else:
        metrics = QUALITY
    if experiment == "e3":
        references = values("report_e2_reference_ms")
        if references:
            result["time_e2_reference_mean_ms"] = fmean(references)
            result["time_e2_reference_images"] = len(references)
    if experiment == "e2":
        for metric in QUALITY:
            paired_quality_time = [
                (quality, elapsed)
                for row in valid
                if (quality := number(row.get(metric))) is not None
                and 0 <= quality <= 1
                and (elapsed := number(row.get("total_ms"))) is not None
                and elapsed >= 0
            ]
            if paired_quality_time:
                time_key = (
                    "scatter_mean_ms"
                    if metric == "iou"
                    else f"scatter_{metric}_mean_ms"
                )
                count_key = (
                    "scatter_images" if metric == "iou" else f"scatter_{metric}_images"
                )
                result[f"scatter_{metric}"] = fmean(q for q, _ in paired_quality_time)
                result[time_key] = fmean(t for _, t in paired_quality_time)
                result[count_key] = len(paired_quality_time)
    for metric in metrics:
        scores = values(f"{metric}_full" if experiment == "e3" else metric)
        result[metric] = fmean(scores) if scores else None
        result[f"{metric}_inputs"] = len(scores)
    return result


def select_examples(grouped, experiment, count):
    selected = []
    primary = {"e1": "error_normalized", "e2": "iou", "e3": "iou_full"}[experiment]
    for key, rows in sorted(grouped.items()):
        entries = [
            (value, row)
            for row in rows
            if row["status"] in SUCCESS
            and (value := number(row.get(primary))) is not None
        ]
        if not entries:
            continue
        center = median(value for value, _ in entries)
        direction = 1 if experiment == "e1" else -1
        group = (
            key[::-1] if experiment == "e1" else key[1:] if experiment == "e2" else key
        )
        order = {
            "best": lambda x: direction * x,
            "worst": lambda x: -direction * x,
            "median": lambda x: abs(x - center),
        }
        for category, score in order.items():
            ordered = sorted(
                entries,
                key=lambda item: (
                    score(item[0]),
                    item[1]["image_id"],
                    item[1].get("sample_id") or "",
                ),
            )
            images = set()
            for value, row in ordered:
                if len(images) == count:
                    break
                if row["image_id"] in images:
                    continue
                images.add(row["image_id"])
                selected.append(
                    dict(
                        category=category,
                        group=group,
                        metric=primary,
                        value=value,
                        image_id=row["image_id"],
                        sample_id=row.get("sample_id"),
                    )
                )
    return selected


def render_examples(
    output,
    experiment,
    path,
    source,
    grouped,
    selected,
    recovery_path,
    *,
    recorded_only=False,
):
    directory = output / experiment
    directory.mkdir(parents=True, exist_ok=True)
    fields = SPECS[experiment][1]
    selection = {
        "experiment": experiment,
        "source_file": str(source.relative_to(path)),
        "source_sha256": sha256(source),
        "group_fields": fields,
        "examples": selected,
    }
    write_json(directory / "selection.json", selection)

    jobs = defaultdict(list)
    unavailable = []
    row_index = {
        (key, row["image_id"], row.get("sample_id")): row
        for key, rows in grouped.items()
        for row in rows
    }
    for entry in selected:
        group = entry["group"]
        key = (
            group[::-1]
            if experiment == "e1"
            else ("", *group)
            if experiment == "e2"
            else group
        )
        row = row_index[key, entry["image_id"], entry["sample_id"]]
        fallback = recovery_path and row.get("report_recovered")
        job_path, job_experiment, job_source = (
            (recovery_path, "e2", quality_file(recovery_path, metadata(recovery_path)))
            if fallback
            else (path, experiment, source)
        )
        image_field = "output_image" if experiment == "e1" else "alpha_path"
        recorded = row.get("report_alpha_path") if fallback else row.get(image_field)
        if recorded_only and not recorded:
            LOGGER.debug(
                "%s | %s · %s · %s | artefato visual não registrado",
                experiment.upper(),
                entry["category"],
                "/".join(group),
                entry["image_id"],
            )
            unavailable.append(dict(entry, reason="artefato visual não registrado"))
            continue
        job_entry = dict(entry, group=group[1:], metric="iou") if fallback else entry
        jobs[job_path, job_experiment, job_source].append((entry, job_entry))

    rendered = attempted = 0
    total_jobs = sum(map(len, jobs.values()))
    errors = (*PROCESSING_ERRORS, KeyError, csv.Error)
    for (job_path, job_experiment, job_source), entries in jobs.items():
        try:
            comparison = Comparisons(
                job_path, job_experiment, recorded_only=recorded_only
            )
        except errors as exc:
            attempted += len(entries)
            LOGGER.warning(
                "%s | %d painéis indisponíveis em %s (%s)",
                experiment.upper(),
                len(entries),
                job_path,
                exc,
            )
            unavailable.extend(
                dict(original, reason=str(exc)) for original, _ in entries
            )
            continue
        job_selection = {
            "experiment": job_experiment,
            "source_file": str(job_source.relative_to(job_path)),
            "source_sha256": sha256(job_source),
            "group_fields": SPECS[job_experiment][1],
        }
        for original, entry in entries:
            attempted += 1
            if attempted == 1 or attempted % 10 == 0 or attempted == total_jobs:
                LOGGER.info(
                    "%s | Renderizando painel %d/%d",
                    experiment.upper(),
                    attempted,
                    total_jobs,
                )
            LOGGER.debug(
                "%s | %s · %s · %s",
                experiment.upper(),
                entry["category"],
                "/".join(original["group"]),
                entry["image_id"],
            )
            try:
                panels = list(
                    analyzed_selection(
                        comparison,
                        comparison.rows,
                        dict(job_selection, examples=[entry]),
                    )
                )
                target = directory / "c0_e2" if original != entry else directory
                rendered += write_panels(
                    comparison,
                    panels,
                    target,
                    entry["metric"],
                    all_methods=True,
                    separate=True,
                )
            except errors as exc:
                LOGGER.debug("Painel indisponível (%s)", exc)
                unavailable.append(dict(original, reason=str(exc)))
    return {"selected": len(selected), "rendered": rendered, "unavailable": unavailable}


def resolve_stage(root, experiment):
    try:
        return run_directory(root, experiment)
    except (NoSelection, FileNotFoundError):
        names = ("e2-s3", "e2-s1", "e2") if experiment == "e2" else (experiment,)
        for name in names:
            if (root / name / SPECS[experiment][0]).is_file():
                return root / name
        if (root / SPECS[experiment][0]).is_file():
            return root
        return None


def run(
    root,
    experiments,
    count,
    output,
    e2_run=None,
    check_latex=False,
    *,
    recorded_only=False,
):
    root = root.resolve(strict=True)
    output = output.resolve()
    LOGGER.info("Execução %s", root)
    LOGGER.info("Saída %s", output)
    directories = {name: output / name for name in ("tables", "figures", "examples")}
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    (directories["tables"] / "data").mkdir(exist_ok=True)
    parent = root.parent if (root.parent / "manifest.json").is_file() else root
    same_run = resolve_stage(parent, "e2")
    if (
        same_run is not None
        and metadata(same_run).get("experiment_id") == "e3_preprocessing_effect"
    ):
        same_run = None
    explicit = e2_run.resolve(strict=True) if e2_run else None
    if explicit is not None:
        explicit = resolve_stage(explicit, "e2") or explicit
    summary = {"run_dir": str(root), "experiments": {}, "latex_compiled": False}
    selections = []
    for experiment in experiments:
        path = resolve_stage(root, experiment)
        if path is None:
            rows, source, recovery, sources = [], None, None, {}
        else:
            config = metadata(path)
            filename = SPECS[experiment][0]
            source = (
                quality_file(path, config) if experiment == "e2" else path / filename
            )
            wrong_stage = (
                experiment == "e1" and config.get("dataset", "lfw") != "lfw"
            ) or (
                experiment == "e2"
                and (
                    config.get("dataset") == "lfw"
                    or config.get("scenario") == "E2-S2"
                    or config.get("experiment_id") == "e3_preprocessing_effect"
                )
            )
            if wrong_stage or not source.is_file():
                source = None
            sources = {"origem": source} if source else {}
            rows = read_csv(source) if source else []
            recovery = None

        if source:
            LOGGER.info(
                "%s | %d linhas lidas de %s", experiment.upper(), len(rows), source
            )
        else:
            LOGGER.warning("%s | CSV indisponível", experiment.upper())

        if experiment == "e3":
            missing_controls(rows)
        original_failures = [
            {
                k: row.get(k)
                for k in (
                    "image_id",
                    "sample_id",
                    "detector",
                    "strategy",
                    "condition",
                    "configuration_id",
                    "status",
                    "failure_stage",
                    "error_reason",
                )
            }
            for row in rows
            if row["status"] not in SUCCESS
            and (experiment != "e1" or row["strategy"] == "cropping")
        ]
        if experiment == "e3" and source:
            recovery = recover(rows, path, config, explicit or same_run)
            LOGGER.info(
                "E3 | C0 recuperado para %d de %d registros candidatos",
                len(recovery["reused"]),
                recovery["candidates"],
            )
            for reason, rejected in recovery["rejected"].items():
                LOGGER.info(
                    "E3 | %d registros de C0 indisponíveis (%s)", rejected, reason
                )
            baseline = config.get("baseline")
            if isinstance(baseline, dict) and baseline.get("path"):
                baseline_path = Path(baseline["path"])
                recorded_source = quality_file(baseline_path, metadata(baseline_path))
                if recorded_source.is_file() and sha256(
                    recorded_source
                ) == baseline.get("results_sha256"):
                    sources["C0-registrado"] = recorded_source
            if recovery["reused"]:
                sources["C0-E2"] = Path(recovery["candidate_csv"])

        if experiment == "e3":
            for row in rows:
                if row.get("common_region_status") == "invalid":
                    for key in tuple(row):
                        if key.endswith("_common"):
                            row[key] = None
        grouped = base_groups(rows, experiment)
        groups = {
            key: measures(grouped[key], experiment)
            for key, _ in display_groups(experiment)
        }
        analysis = analyze(rows, experiment)
        analysis.pop("examples")
        selected = select_examples(grouped, experiment, count)
        if source:
            selections.append((experiment, path, source, grouped, selected))
        sources = archive_sources(directories["tables"], experiment, sources)
        table(directories["tables"], experiment, groups, sources)
        LOGGER.info(
            "%s | Tabela gravada. Gerando figuras PDF e PNG", experiment.upper()
        )
        figures(directories["figures"], experiment, groups, analysis)
        LOGGER.info("%s | %d exemplos selecionados", experiment.upper(), len(selected))
        summary["experiments"][experiment] = {
            "status": "ok" if source else "indisponível",
            "sources": sources,
            "groups": [dict(group=key, **value) for key, value in groups.items()],
            "statistics": analysis,
            "original_failures_and_unavailable": original_failures,
            "c0_recovery": recovery,
            "examples": {"selected": len(selected), "rendered": 0},
        }
    for experiment, path, source, grouped, selected in selections:
        result = render_examples(
            directories["examples"],
            experiment,
            path,
            source,
            grouped,
            selected,
            explicit or same_run,
            recorded_only=recorded_only,
        )
        summary["experiments"][experiment]["examples"] = result
        LOGGER.info(
            "%s | %d painéis gerados, %d indisponíveis",
            experiment.upper(),
            result["rendered"],
            len(result["unavailable"]),
        )
    write_json(output / "summary.json", summary)
    LOGGER.info("Resumo gravado em %s", output / "summary.json")
    if check_latex:
        LOGGER.info("Verificando compilação LaTeX")
        verify_latex(directories["tables"], experiments)
        LOGGER.info("Compilação LaTeX verificada")
        summary["latex_compiled"] = True
        write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--experiments", choices=tuple(SPECS), nargs="+", default=list(SPECS)
    )
    parser.add_argument("--output", type=Path, help="Padrão: RUN_DIR/analysis")
    parser.add_argument(
        "--e2-run", type=Path, help="Execução E2 alternativa para recuperar C0"
    )
    parser.add_argument("-n", "--examples", "--n", type=int, default=3)
    parser.add_argument(
        "--recorded-only",
        action="store_true",
        help="Renderiza somente exemplos com artefatos gravados, sem inferência.",
    )
    parser.add_argument("--check-latex", action="store_true")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Mostra o identificador de cada exemplo e o motivo de eventuais falhas.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    LOGGER.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if args.examples < 0:
        parser.error("--examples deve ser maior ou igual a zero")
    try:
        run(
            args.run_dir,
            tuple(dict.fromkeys(args.experiments)),
            args.examples,
            args.output or args.run_dir / "analysis",
            args.e2_run,
            args.check_latex,
            recorded_only=args.recorded_only,
        )
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
