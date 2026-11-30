"""Verify deterministic metadata and affine replay with synthetic inputs."""

import csv
import importlib
import random
from pathlib import Path

import numpy as np
import pytest

from face_processing_benchmark.methods.alignment.synthetic import (
    MATRIX_FIELDS,
    SyntheticConfig,
    render_variant,
    source_center,
    transform_point,
    variants,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = SyntheticConfig((96, 96), (0.5, 0.5), (0, -15, 15, -30, 30), (0.7, 1, 1.3), 42)
SOURCE = (24, 20)


@pytest.fixture
def preparation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("prepare_e1_samples")


def test_selection_is_order_independent_and_excludes_invalid_entries(preparation, tmp_path):
    raw = tmp_path / "lfw/raw"
    raw.mkdir(parents=True)
    samples = [(f"{i:02d}", f"lfw/raw/{i}.jpg", "") for i in range(12)]
    report = {}
    for i, (image_id, image, _) in enumerate(samples):
        if i != 3:
            (tmp_path / image).touch()
        report[image_id, image] = {
            "status": "ERROR" if i == 2 else "OK",
            "errors": "decode_failed" if i == 2 else "",
            "image_width": str(SOURCE[0]), "image_height": str(SOURCE[1]),
        }
    duplicate = ("duplicate", samples[-1][1], "")
    samples.append(duplicate)
    # Select every valid path, so missing files are necessarily encountered.
    selected, rejected = preparation.select_sources(samples, report, tmp_path, 9, CONFIG)
    random.Random(99).shuffle(samples)
    repeat, _ = preparation.select_sources(samples, report, tmp_path, 9, CONFIG)
    assert selected == repeat
    assert len({entry[0] for entry in selected}) == 9
    assert {entry["image_id"] for entry in rejected} == {"02", "03", "11", "duplicate"}


def test_geometry_and_reference_match_the_recorded_transform():
    rows = list(variants("source", SOURCE, CONFIG))
    assert rows == list(variants("source", SOURCE, CONFIG))
    assert len(rows) == 11
    assert {row["rotation_deg"] for row in rows if row["scenario_id"] == "E1-S2"} == set(CONFIG.angles)
    assert {row["scale"] for row in rows if row["scenario_id"] == "E1-S3"} == set(CONFIG.scales)
    corners = ((0, 0), (SOURCE[0], 0), (0, SOURCE[1]), SOURCE)
    for row in rows:
        matrix = np.array([row[key] for key in MATRIX_FIELDS]).reshape(2, 3)
        assert np.linalg.det(matrix[:, :2]) == pytest.approx(row["scale"] ** 2)
        expected = tuple(a + b for a, b in zip(
            CONFIG.target_xy, (row["offset_x"], row["offset_y"]), strict=True
        ))
        assert transform_point(matrix, source_center(SOURCE)) == pytest.approx(expected)
        assert (row["reference_x"], row["reference_y"]) == pytest.approx(expected)
        for corner in corners:
            x, y = transform_point(matrix, corner)
            assert -1e-12 <= x <= CONFIG.canvas_wh[0] + 1e-12
            assert -1e-12 <= y <= CONFIG.canvas_wh[1] + 1e-12

    rotated = next(row for row in rows if row["rotation_deg"] == 30)
    assert rotated["m01"] == pytest.approx(0.5)
    assert rotated["m10"] == pytest.approx(-0.5)


def test_manifest_ids_and_replay_are_reproducible(preparation, tmp_path):
    output = tmp_path / "e1.csv"
    sources = [("a", "lfw/raw/a.jpg", SOURCE), ("b", "lfw/raw/b.jpg", SOURCE)]
    assert preparation.write_manifest(output, sources, CONFIG) == {
        "E1-S1": 4, "E1-S2": 10, "E1-S3": 6, "E1-S4": 2,
    }
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    first = output.read_bytes()
    preparation.write_manifest(output, sources, CONFIG)
    assert output.read_bytes() == first
    assert len({row["sample_id"] for row in rows}) == 22
    assert {row["input_id"] for row in rows if row["image_id"] == "a"}.isdisjoint(
        row["input_id"] for row in rows if row["image_id"] == "b"
    )
    identity = [
        row for row in rows if row["image_id"] == "a" and float(row["rotation_deg"]) == 0
        and float(row["scale"]) == 1 and (row["offset_x"], row["offset_y"]) == ("0", "0")
    ]
    assert len(identity) == 3
    assert len({row["input_id"] for row in identity}) == 1
    image = np.zeros((SOURCE[1], SOURCE[0], 3), dtype=np.uint8)
    image[SOURCE[1] // 2, SOURCE[0] // 2] = (255, 0, 0)
    for row in identity:
        rendered = render_variant(image, row, CONFIG.canvas_wh)
        assert rendered.shape == (96, 96, 3)
        assert rendered[48, 48].tolist() == [255, 0, 0]
        np.testing.assert_array_equal(rendered, render_variant(image, identity[0], CONFIG.canvas_wh))
    with pytest.raises(ValueError, match="source dimensions"):
        render_variant(image[:, :-1], identity[0], CONFIG.canvas_wh)
