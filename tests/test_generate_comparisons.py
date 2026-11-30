"""Test qualitative selection and panel composition without datasets."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_comparisons")


def test_ranks_both_tails_per_configuration_without_overlap(script):
    rows = [
        {"image_id": key, "configuration_id": model, "condition": "C2",
         "status": status, "iou": str(value)}
        for key, model, status, value in (
            ("a", "grabcut", "ok", 0.9), ("b", "grabcut", "ok", 0.1),
            ("c", "grabcut", "error", 0), ("d", "mbs", "ok", 0.7),
        )
    ]
    entries = list(script.rank(rows, "iou", 1, -1))
    assert [(category, row["image_id"]) for category, row in entries] == [
        ("best", "a"), ("worst", "b"), ("best", "d"),
    ]


def test_path_selection_and_rgb_panel(script, tmp_path):
    sources = {"image": ("raw/photo.jpg", "raw/alpha.png")}
    assert script.selected_id(sources, tmp_path, "photo.jpg") == "image"
    assert script.selected_id(sources, tmp_path, str(tmp_path / "raw/photo.jpg")) == "image"
    with pytest.raises(ValueError, match="not found"):
        script.selected_id(sources, tmp_path, "other.jpg")
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    alpha = np.full((8, 8), 0.5, dtype=np.float32)
    result = script.panel([("Alpha", script.gray(alpha)), ("Cutout", script.cutout(rgb, alpha))], "test")
    assert result.shape == (262, 600, 3)
    assert result.dtype == np.uint8


def test_all_methods_defaults_to_one_result_per_tail(script, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "generate_comparisons.py", "--run-dir", str(tmp_path), "--all-methods",
    ])
    _, args = script.parse_args()
    assert args.all_methods and args.n == 1 and args.path is None
