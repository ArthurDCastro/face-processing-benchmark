"""Descriptive statistics and photo-cluster percentile intervals."""

from collections import defaultdict
from math import isfinite
from statistics import median

import numpy as np

BOOTSTRAP = {"seed": 42, "resamples": 2000, "confidence": 0.95}


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


class PhotoBootstrap:
    """Share photo draws across comparable configurations and conditions."""

    def __init__(self, image_ids):
        self.index = {image: index for index, image in enumerate(sorted(set(image_ids)))}
        size = len(self.index)
        rng = np.random.default_rng(BOOTSTRAP["seed"])
        self.weights = np.empty((BOOTSTRAP["resamples"], size), dtype=np.int32)
        for row in self.weights:
            row[:] = np.bincount(rng.integers(size, size=size), minlength=size) if size else []

    def interval(self, clusters):
        images = sorted(clusters)
        columns = [self.index[key] for key in images]
        sums = np.asarray([sum(clusters[key]) for key in images])
        counts = np.asarray([len(clusters[key]) for key in images])
        weights = self.weights[:, columns]
        denominators = weights @ counts
        valid = denominators != 0
        samples = (weights[valid] @ sums) / denominators[valid]
        return (np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) else None,
                len(samples))


def describe(observations, *, bootstrap=True):
    """Summarize (image_id, value, status) records, weighting each valid row equally."""
    clusters = defaultdict(list)
    failures = unavailable = undefined = 0
    for image_id, value, status in observations:
        value = number(value)
        if status == "error":
            failures += 1
        elif status == "unavailable":
            unavailable += 1
        elif value is None:
            undefined += 1
        else:
            clusters[image_id].append(value)
    values = np.asarray([v for key in sorted(clusters) for v in clusters[key]], dtype=float)
    result = dict(valid=len(values), photos=len(clusters), failures=failures,
                  unavailable=unavailable, undefined=undefined, mean=None, median=None,
                  stddev=None, q1=None, q3=None, min=None, max=None, mean_ci95=None, valid_bootstrap_draws=0)
    if not len(values):
        return result
    result.update(mean=float(values.mean()), median=float(np.median(values)),
                  stddev=float(values.std(ddof=1)) if len(values) > 1 else None,
                  q1=float(np.percentile(values, 25)), q3=float(np.percentile(values, 75)),
                  min=float(values.min()), max=float(values.max()))
    if bootstrap:
        draws = PhotoBootstrap(clusters) if bootstrap is True else bootstrap
        result["mean_ci95"], result["valid_bootstrap_draws"] = draws.interval(clusters)
    return result


def paired_rows(left, right, keys):
    def index(rows):
        result = {}
        for row in rows:
            key = tuple(row[field] for field in keys)
            if key in result:
                raise ValueError(f"Duplicate pairing key: {key}")
            result[key] = row
        return result

    a, b = index(left), index(right)
    for key in sorted(a.keys() | b.keys()):
        yield a.get(key), b.get(key)


def paired_sources(left, right, keys):
    return (l or r for l, r in paired_rows(left, right, keys))


def paired(left, right, metric, keys):
    """Join unique experimental rows and report right minus left."""
    for l, r in paired_rows(left, right, keys):
        statuses = {row["status"] for row in (l, r) if row is not None}
        x, y = (number(row.get(metric)) if row else None for row in (l, r))
        status = ("error" if "error" in statuses else "unavailable"
                  if l is None or r is None or "unavailable" in statuses else "ok")
        yield (l or r)["image_id"], y - x if x is not None and y is not None else None, status


def visual_choices(rows, metric, *, lower=False):
    valid = [(score, row) for row in rows if row["status"] in ("ok", "skipped_uniform")
             and (score := number(row.get(metric))) is not None]
    if not valid:
        return {}
    middle = median(score for score, _ in valid)

    def closest(key):
        return min(valid, key=lambda item: (key(item[0]), item[1]["image_id"],
                                            item[1].get("sample_id", "")))[1]

    direction = 1 if lower else -1
    return {"best": closest(lambda score: direction * score),
            "worst": closest(lambda score: -direction * score),
            "median": closest(lambda score: abs(score - middle))}
