#!/usr/bin/env python3
"""Summarize experiment CSVs and select objective examples without inference."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from _e2_results import sha256, write_json
from generate_comparisons import read_csv
from face_processing_benchmark.evaluation.e2 import METRICS
from face_processing_benchmark.evaluation.statistics import BOOTSTRAP, PhotoBootstrap, describe, paired, paired_sources, visual_choices

SPECS = {
    "e1": ("per_image.csv", ("detector", "strategy"), ("error_normalized", "error_px", "total_ms")),
    "e2": ("per_image.csv", ("configuration_id",), (*METRICS, "total_ms")),
    "e3": ("per_image_condition.csv", ("condition", "configuration_id"),
           (*(f"{metric}_{scope}" for scope in ("common", "full") for metric in METRICS), "pipeline_ms")),
}
STRATA = {
    "e1": ("scenario_id", "offset_x", "offset_y", "rotation_deg", "scale"),
    "e2": ("method", "refined"),
    "e3": ("method", "source_pixels_retained_ratio"),
}
PRIMARY = {"e1": "error_normalized", "e2": "iou", "e3": "iou_common"}



def comparison_groups(grouped, experiment, width, strata):
    if experiment != "e3":
        for left, right in combinations(sorted(grouped), 2):
            if experiment != "e1" or left[width:] == right[width:]:
                yield left, right, grouped[left], grouped[right]
        return
    if "source_pixels_retained_ratio" not in strata:
        for right in sorted(grouped):
            if right[0] != "C0":
                left = ("C0", *right[1:])
                if left in grouped:
                    yield left, right, grouped[left], grouped[right]
        return

    # Area strata belong to the transformed condition. Take the matching
    # original photos, even when their recorded C0 area ratio is different.
    baseline = defaultdict(dict)
    for key, rows in grouped.items():
        if key[0] == "C0":
            baseline[key[1]].update((row["image_id"], (key, row)) for row in rows)
    for right, rows in sorted(grouped.items()):
        if right[0] == "C0":
            continue
        controls = defaultdict(list)
        treatments = defaultdict(list)
        default = next(iter(baseline[right[1]].values()), (("C0", *right[1:]), None))[0]
        for row in rows:
            left, original = baseline[right[1]].get(row["image_id"], (default, None))
            treatments[left].append(row)
            if original is not None:
                controls[left].append(original)
        for left, subset in treatments.items():
            yield left, right, controls[left], subset

def analyze(rows, experiment, strata=(), visual_metric=None, *, performance=False):
    _, configurations, metrics = SPECS[experiment]
    primary = PRIMARY[experiment]
    if performance:
        primary = "total_ms"
        metrics = ("total_ms", "base_ms", "preprocess_ms", "initialization_ms", "inference_ms",
                   "postprocess_ms", "trimap_ms", "refinement_ms", "process_peak_rss_mib", "peak_vram_mib")
    grouped = defaultdict(list)
    failures = []
    for row in rows:
        if experiment == "e3" and row["condition"] not in ("C0", "C1", "C2"):
            raise ValueError("E3 analysis received an unknown condition")
        if experiment == "e1" and row["strategy"] != "cropping":
            continue
        if experiment == "e2":
            row = dict(row, refined=row["configuration_id"].endswith("_closed_form_matting"))
        grouped[tuple(row[field] for field in (*configurations, *strata))].append(row)
        if row["status"] == "error":
            failures.append({field: row.get(field) for field in
                             ("image_id", "sample_id", *configurations, "failure_stage", "error_reason")})
    boot = PhotoBootstrap(row["image_id"] for group in grouped.values() for row in group)
    summaries, examples, comparisons = [], [], []
    for key, group in grouped.items():
        summaries.append({"group": key, "metrics": {
            metric: describe(((row["image_id"], row.get(metric), row["status"]) for row in group),
                             bootstrap=boot if metric == primary else False)
            for metric in metrics if metric in group[0]
        }})
        if performance or experiment == "e3":
            continue
        examples.extend({"category": category, "group": key, "metric": visual_metric or primary,
                         "image_id": row["image_id"], "sample_id": row.get("sample_id"),
                         "value": row[visual_metric or primary]}
                        for category, row in visual_choices(group, visual_metric or primary,
                                                            lower=experiment == "e1").items())
    join = ("image_id",)
    if experiment == "e1":
        join += ("sample_id",)
    elif performance:
        join += ("repetition",)
    for left, right, controls, treatments in comparison_groups(grouped, experiment, len(configurations), strata):
        entry = {"left": left, "right": right, "metrics": {}}
        for metric in metrics:
            if metric not in treatments[0] or (controls and metric not in controls[0]):
                continue
            observations = list(paired(controls, treatments, metric, join))
            with_ci = metric == primary or (experiment == "e3" and metric == "iou_full")
            entry["metrics"][metric] = describe(observations, bootstrap=boot if with_ci else False)
            if not performance and metric == (visual_metric or primary):
                if experiment == "e3":
                    deltas = [{"image_id": image, "status": status, "delta": value}
                              for image, value, status in observations]
                    examples.extend(dict(category=category, left=left, right=right, metric=metric,
                                         image_id=row["image_id"], value=row["delta"])
                                    for category, row in visual_choices(deltas, "delta").items())
                for sign, category in ((1, "largest_positive"), (-1, "largest_negative")):
                    eligible = [(value, image, source.get("sample_id"))
                                for (image, value, status), source in zip(
                                    observations, paired_sources(controls, treatments, join), strict=True,
                                ) if status == "ok" and value is not None and value * sign > 0]
                    if eligible:
                        value, image, sample = min(eligible, key=lambda item: (-sign * item[0], item[1:]))
                        examples.append(dict(category=category, left=left, right=right, metric=metric,
                                             image_id=image, sample_id=sample, value=value))
        comparisons.append(entry)
    return {"experiment": experiment, "group_fields": (*configurations, *strata), "bootstrap": BOOTSTRAP,
            "summaries": summaries, "comparisons": comparisons, "examples": examples, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=SPECS)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group-by", nargs="+", default=[])
    parser.add_argument("--metric", choices=("iou", "boundary_f1"))
    parser.add_argument("--performance", action="store_true", help="Analyze E2-S2 timing repetitions.")
    args = parser.parse_args()
    if set(args.group_by) - set(STRATA[args.experiment]) or (args.metric and args.experiment != "e2"):
        parser.error("Unsupported grouping or visual metric for experiment")
    if args.performance and (args.experiment != "e2" or args.metric):
        parser.error("--performance requires E2 timing rows without a visual metric")
    filename = SPECS[args.experiment][0] if not args.performance else "timing_repeats.csv"
    source = args.run_dir / filename
    result = analyze(read_csv(source), args.experiment, args.group_by, args.metric,
                     performance=args.performance)
    result.update(source_file=filename, source_sha256=sha256(source))
    write_json(args.output or args.run_dir / "analysis.json", result)


if __name__ == "__main__":
    main()
