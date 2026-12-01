"""Exercise scientific reporting on small CSV ledgers without model inference."""

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_scientific_results")


def save_rows(path, rows):
    from _e2_results import write_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, dict.fromkeys(key for row in rows for key in row), rows)


def save_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture_run(root):
    from _e2_results import fingerprint

    root.mkdir()
    image_ids = ["a", "b", "c"]
    e1 = [
        dict(
            image_id=image,
            sample_id=f"{image}-{variant}",
            detector="yunet",
            strategy="cropping",
            error_px=2,
            error_normalized=0.125,
            success_normalized=True,
            total_ms=8,
            inference_ms=5,
            status="ok",
        )
        for image, variant in (("a", "front"), ("a", "offset"), ("b", "front"))
    ]
    e1 += [
        dict(e1[0], strategy="affine", error_px=900),
        dict(
            e1[0],
            image_id="c",
            sample_id="c-front",
            status="error",
            success_normalized=False,
            failure_stage="detection",
            total_ms=999,
        ),
    ]
    save_rows(root / "e1/per_image.csv", e1)

    spec = dict(
        identifier="grabcut", method="grabcut", semantics="binary_mask", refined=False
    )
    signature = dict(
        parameters={"iterations": 3},
        device="cpu",
        checkpoint_id=None,
        checkpoint_sha256=None,
        opencv_threads=1,
    )
    env = dict.fromkeys(
        (
            "cpu",
            "logical_cpus",
            "os",
            "python",
            "packages",
            "thread_environment",
            "nvidia",
            "cuda_visible_devices",
        ),
        "test",
    )
    env["c0_source_sha256"] = fingerprint("source")
    shared = dict(
        dataset="ppm100",
        image_ids=image_ids,
        threshold=0.5,
        boundary_policy={"fixed": 2},
        method_workers=1,
        manifest_sha256=fingerprint("manifest"),
        environment=env,
        input_metadata_sha256=fingerprint("inputs"),
        metric_version=1,
        configurations={"grabcut": spec},
    )
    hashes = {"e3": "fixture"}
    hash2 = fingerprint(
        dict(
            configuration=spec,
            method=signature,
            threshold=0.5,
            boundary_policy=shared["boundary_policy"],
            refinement=None,
        )
    )
    e2, e3 = [], []
    for index, image in enumerate(image_ids):
        row = dict(
            image_id=image,
            dataset="ppm100",
            method="grabcut",
            condition="C0",
            configuration_id="grabcut",
            output_semantics="binary_mask",
            device="cpu",
            image_width=8,
            image_height=8,
            boundary_tolerance_px=2,
            status="ok",
        )
        e2.append(
            dict(
                row,
                config_hash=hash2,
                iou=(index + 1) / 5,
                dice=0.7,
                boundary_f1=0.8,
                inference_ms=10,
                total_ms=20,
            )
        )
        if image != "c":  # Also exercise a missing C0 row.
            e3.append(
                dict(
                    row,
                    status="unavailable" if image == "a" else "ok",
                    config_hash=fingerprint((hashes, "grabcut", signature, "C0", None)),
                    iou_common="" if image == "a" else 0.5,
                    iou_full="" if image == "a" else 0.8,
                )
            )
        for condition in ("C1", "C2"):
            e3.append(
                dict(
                    row,
                    condition=condition,
                    config_hash=fingerprint(
                        (hashes, "grabcut", signature, condition, None)
                    ),
                    iou_common=0.75,
                    iou_full=0.85,
                    dice_full=0.9,
                    boundary_f1_full=0.9,
                    pipeline_ms=30,
                )
            )
    save_rows(root / "e2-s3/per_image.csv", e2)
    save_rows(
        root / "e2-s3/timing_repeats.csv",
        [dict(e2[0], repetition=repeat, total_ms=999) for repeat in (1, 2)],
    )
    save_rows(root / "e3/per_image_condition.csv", e3)
    save_json(
        root / "e2-s3/config.json",
        dict(
            shared,
            scenario="E2-S3",
            output_files={"quality": "per_image.csv", "results": "timing_repeats.csv"},
            photo_workers={"grabcut": 1},
        ),
    )
    save_json(
        root / "e3/config.json",
        dict(
            shared, experiment_id="e3_preprocessing_effect", configuration_sha256=hashes
        ),
    )
    methods = {"grabcut": {"signature": signature}}
    save_json(root / "e2-s3/summary.json", {"method_loads": methods})
    save_json(root / "e3/summary.json", {"methods": methods})


def test_report_from_csvs(script, tmp_path):
    pytest.importorskip("matplotlib")
    root, output = tmp_path / "run", tmp_path / "relatório com espaços"
    fixture_run(root)
    compile_tex = bool(shutil.which("pdflatex") or shutil.which("tectonic"))
    result = script.run(
        root, ("e1", "e2", "e3"), 2, output, check_latex=compile_tex, recorded_only=True
    )
    e1, e2, e3 = (result["experiments"][key] for key in ("e1", "e2", "e3"))
    yunet = next(g for g in e1["groups"] if g["group"] == ("cropping", "yunet"))
    assert (yunet["valid_images"], yunet["valid_inputs"], yunet["failures"]) == (
        2,
        3,
        1,
    )
    assert yunet["time_mean_ms"] == 8 and yunet["total_seconds"] == 0.024
    assert yunet["success_pct"] == 75
    assert e2["groups"][0]["time_mean_ms"] == 20
    assert len(e3["c0_recovery"]["reused"]) == 3
    assert e3["groups"][0]["time_mean_ms"] == 20
    assert e3["groups"][0]["valid_images"] == 3 and e3["groups"][0]["timed_images"] == 3
    for comparison in e3["statistics"]["comparisons"]:
        stats = comparison["metrics"]["iou_common"]
        assert stats["photos"] == 1 and stats["mean_ci95"] == [0.25, 0.25]
        full = comparison["metrics"]["iou_full"]
        assert full["photos"] == 3 and full["mean_ci95"] is not None
    assert e1["examples"]["selected"] == 6 and e1["examples"]["rendered"] == 0
    assert e1["examples"]["unavailable"]
    assert result["latex_compiled"] == compile_tex
    for experiment, record in result["experiments"].items():
        layout = output / "tables" / f"{experiment}.tex"
        data = output / "tables/data" / f"{experiment}.tex"
        assert layout.is_file() and "--" in data.read_text()
        for source in record["sources"]:
            linked = output / "tables" / source["table_link"]
            assert linked.read_bytes() == Path(source["path"]).read_bytes()
            assert source["table_link"] in data.read_text()
    layout = output / "tables/e2.tex"
    layout.write_text(layout.read_text() + "% edição manual\n", encoding="utf-8")
    script.run(root, ("e2",), 0, output)
    assert layout.read_text().endswith("% edição manual\n")
    for pdf in (output / "figures").glob("*.pdf"):
        assert pdf.read_bytes().startswith(b"%PDF")
        assert pdf.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
    for experiment in ("e1", "e2", "e3"):
        assert (output / "figures" / f"{experiment}_qualidade_desempenho.pdf").is_file()
    assert len(list((output / "figures").glob("*.pdf"))) == 7


def test_c0_rejects_unverified_identity_and_omits_incompatible_times(script, tmp_path):
    root = tmp_path / "run"
    fixture_run(root)
    e3, e2 = root / "e3", root / "e2-s3"
    config = script.metadata(e3)
    rows = script.read_csv(e3 / "per_image_condition.csv")
    config["input_metadata_sha256"] = "changed"
    assert not script.recover(rows, e3, config, e2)["reused"]
    assert rows[0]["status"] == "unavailable"
    config = script.metadata(e3)
    config["method_workers"] = 2
    assert script.recover(rows, e3, config, e2)["reused"][0]["timing_fields"] == []
    assert rows[0]["iou_full"] == 0.2 and rows[0]["iou_common"] is None
    assert rows[0]["report_e2_reference_ms"] == 20


@pytest.mark.parametrize("recorded_only", [True, False])
def test_render_selected_alpha(script, monkeypatch, tmp_path, recorded_only):
    import cv2
    import generate_comparisons as renderer
    from _e2_results import sha256

    root = tmp_path / "run"
    fixture_run(root)
    raw = tmp_path / "ppm100/raw"
    raw.mkdir(parents=True)
    cv2.imwrite(str(raw / "image.png"), np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(raw / "reference.png"), np.full((8, 8), 255, dtype=np.uint8))
    stage = root / "e2-s3"
    manifest = stage / "manifest.csv"
    from create_test_samples import COLUMNS

    save_rows(
        manifest,
        [
            dict(
                zip(
                    COLUMNS,
                    ("a", "ppm100/raw/image.png", "ppm100/raw/reference.png"),
                    strict=True,
                )
            )
        ],
    )
    monkeypatch.setattr(
        renderer, "raw_file", lambda _root, _dataset, value: tmp_path / value
    )
    source = stage / "per_image.csv"
    rows = script.read_csv(source)
    calls = []

    def predict(_comparison, row, image):
        from types import SimpleNamespace

        assert not recorded_only
        assert (tmp_path / "examples/e2/selection.json").is_file()
        calls.append(row["image_id"])
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[:, :4] = 1
        return SimpleNamespace(mask=mask)

    monkeypatch.setattr(renderer.Comparisons, "base_prediction", predict)
    if recorded_only:
        alpha = stage / "a.npy"
        np.save(alpha, np.full((8, 8), 0.25, dtype=np.float32))
        rows[0].update(alpha_path=alpha.name, alpha_sha256=sha256(alpha))
    save_rows(source, rows)
    config = script.metadata(stage)
    save_json(
        stage / "config.json",
        dict(config, manifest=str(manifest), manifest_sha256=sha256(manifest)),
    )
    grouped = script.base_groups(rows, "e2")
    selected = script.select_examples(grouped, "e2", 1)
    result = script.render_examples(
        tmp_path / "examples",
        "e2",
        stage,
        source,
        grouped,
        selected,
        None,
        **({"recorded_only": True} if recorded_only else {}),
    )
    assert calls == ([] if recorded_only else ["a"])
    assert result["rendered"] == 1 and len(result["unavailable"]) == 2
    images = list((tmp_path / "examples").rglob("*.png"))
    assert len(images) == 5
    for name in ("source", "cutout", "alpha_predicted", "alpha_reference"):
        (asset,) = (path for path in images if path.stem.endswith(f"_{name}"))
        pixels = cv2.imread(str(asset), cv2.IMREAD_UNCHANGED)
        assert pixels.shape[:2] == (8, 8)
        if name.startswith("alpha_"):
            assert pixels.shape == (8, 8) and pixels.dtype == np.uint16
            if name == "alpha_reference":
                assert np.all(pixels == 65535)
            elif recorded_only:
                assert np.all(pixels == 16384)
            else:
                assert np.all(pixels[:, :4] == 65535)
                assert np.all(pixels[:, 4:] == 0)
