"""Verify BiRefNet Portrait with synthetic inputs and local mock artifacts."""

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from face_processing_benchmark.core.interfaces import PersonSegmenter
from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.methods.segmentation.deep_learning import birefnet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    published = birefnet.BiRefNetConfig.from_yaml(
        ROOT / "configs/birefnet_portrait.yaml", root=ROOT
    )
    return replace(
        published, cache_dir=tmp_path, output_dir=tmp_path, device="cpu",
        input_size_wh=(128, 64),
    )


@pytest.fixture
def cached_weights(config, monkeypatch):
    mock_weights = b"test weights"
    (config.cache_dir / "model.safetensors").write_bytes(mock_weights)
    snapshot = Mock(return_value=config.cache_dir)
    monkeypatch.setattr(birefnet, "checkpoint_snapshot", snapshot)
    digest = hashlib.sha256(mock_weights).hexdigest()
    return replace(config, weights_sha256=digest), snapshot


@pytest.fixture
def mock_model(monkeypatch):
    torch = pytest.importorskip("torch")

    class ToyBiRefNet(torch.nn.Module):
        def forward(self, inputs):
            assert torch.is_inference_mode_enabled()
            assert not self.training and inputs.device.type == "cpu"
            assert inputs.shape == (1, 3, 64, 128)
            torch.testing.assert_close(
                inputs[0, :, 0, 0],
                torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225]),
            )
            early_output = torch.full((1, 1, 1, 2), -9.0)
            logits = torch.tensor([[[[-1.0, 1.0]]]])
            return [early_output, logits]

    loader = Mock(return_value=ToyBiRefNet())
    monkeypatch.setattr(birefnet, "load_official_model", loader)
    return loader


def test_published_config_uses_portrait_and_official_geometry():
    config = birefnet.BiRefNetConfig.from_yaml(
        ROOT / "configs/birefnet_portrait.yaml", root=ROOT
    )
    assert config.checkpoint_id == "ZhengPeng7/BiRefNet-portrait"
    assert config.input_size_wh == (1024, 1024)
    assert config.cache_dir == ROOT / "models/checkpoints/huggingface"
    with pytest.raises(ValueError, match="official Portrait"):
        replace(config, checkpoint_id="ZhengPeng7/BiRefNet")
    with pytest.raises(ValueError, match="full Hugging Face commit"):
        replace(config, revision="main")
    with pytest.raises(ValueError, match="multiples of 64"):
        replace(config, input_size_wh=(1024, 65))


def test_cpu_final_logits_sigmoid_and_original_geometry(cached_weights, mock_model):
    config, snapshot = cached_weights
    segmenter: PersonSegmenter = birefnet.BiRefNetSegmenter(config)
    image = np.zeros((13, 7, 3), dtype=np.uint8)
    image[..., 0] = 255

    result = segmenter.segment(image)
    repeat = segmenter.segment(image)

    assert isinstance(result, PersonSegmentationResult)
    assert result.status == "ok", result.error_reason
    assert result.internal_size_wh == (128, 64)
    assert result.mask.shape == image.shape[:2]
    assert result.mask.dtype == np.float32
    assert np.isfinite(result.mask).all()
    assert np.all((0 <= result.mask) & (result.mask <= 1))
    expected = np.broadcast_to([1 / (1 + np.exp(1)), 0.5, 1 / (1 + np.exp(-1))], (13, 3))
    np.testing.assert_allclose(
        result.mask[:, [0, 3, -1]], expected, rtol=0, atol=np.finfo(np.float32).eps
    )
    np.testing.assert_array_equal(repeat.mask, result.mask)
    snapshot.assert_called_once_with(config, download=False)
    mock_model.assert_called_once_with(config.cache_dir)


def test_unusable_cuda_falls_back_only_for_auto(cached_weights, mock_model, monkeypatch):
    config, _ = cached_weights
    monkeypatch.setattr(birefnet, "cuda_unavailability_reason", lambda _: "Incompatible GPU")

    segmenter = birefnet.BiRefNetSegmenter(replace(config, device="auto"))
    assert segmenter.device.type == "cpu"
    assert segmenter.cuda_fallback_reason == "Incompatible GPU"

    with pytest.raises(RuntimeError, match="CUDA was requested.*Incompatible GPU"):
        birefnet.BiRefNetSegmenter(replace(config, device="cuda"))
    mock_model.assert_called_once()


def test_nonfinite_logits_are_rejected(cached_weights, mock_model):
    config, _ = cached_weights
    torch = pytest.importorskip("torch")
    segmenter = birefnet.BiRefNetSegmenter(config)
    segmenter.model.forward = lambda _: [torch.full((1, 1, 1, 1), float("nan"))]

    result = segmenter.segment(np.zeros((3, 5, 3), dtype=np.uint8))

    assert result.status == "error"
    assert result.failure_stage == "postprocess"
    assert result.mask is None


def test_missing_snapshot_names_download_command(config, monkeypatch):
    class MissingSnapshot(Exception):
        pass

    fetch = Mock(side_effect=MissingSnapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fetch))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub.errors",
        SimpleNamespace(LocalEntryNotFoundError=MissingSnapshot),
    )
    with pytest.raises(FileNotFoundError, match="--download-only"):
        birefnet.BiRefNetSegmenter(config)
    fetch.assert_called_once_with(
        repo_id=config.checkpoint_id, revision=config.revision, cache_dir=config.cache_dir,
        allow_patterns=list(birefnet.CHECKPOINT_FILES), local_files_only=True, token=False,
    )


def test_invalid_checkpoint_hash_stops_before_model_loading(cached_weights, monkeypatch):
    config, _ = cached_weights
    loader = Mock()
    monkeypatch.setattr(birefnet, "load_official_model", loader)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        birefnet.BiRefNetSegmenter(replace(config, weights_sha256="0" * 64))
    loader.assert_not_called()


def test_official_loader_uses_local_safetensors_and_checks_keys(config, monkeypatch):
    load = Mock(return_value=(object(), {"missing_keys": ["decoder.weight"]}))
    monkeypatch.setitem(
        sys.modules, "transformers",
        SimpleNamespace(AutoModelForImageSegmentation=SimpleNamespace(from_pretrained=load)),
    )
    progress = Mock()
    progress.is_progress_bar_enabled.return_value = True
    monkeypatch.setitem(sys.modules, "transformers.utils", SimpleNamespace(logging=progress))
    with pytest.raises(ValueError, match="missing_keys"):
        birefnet.load_official_model(config.cache_dir)
    progress.disable_progress_bar.assert_called_once()
    progress.enable_progress_bar.assert_called_once()
    load.assert_called_once_with(
        config.cache_dir, trust_remote_code=True, local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
